"""Versioned AES-256-GCM numeric stores with separately managed keys."""

import base64
import binascii
from collections.abc import Mapping
import json
import hmac
import math
import os
from pathlib import Path
import re


_HEADER = b"NumericStore\x00\x02AES-256-GCM\x00"
_KEY_HEADER = b"NumericStore-key-v1:"


def _validate_key(key):
    if not isinstance(key, str) or re.fullmatch(r"[A-Z]+[0-9]+", key) is None:
        raise ValueError("keys must match [A-Z]+[0-9]+")


def _validate_values(values):
    if not isinstance(values, Mapping) or not values:
        raise ValueError("values must be a nonempty mapping")
    entries = dict(values)
    for key, value in entries.items():
        _validate_key(key)
        if type(value) not in (int, float):
            raise TypeError("values must be Python int or float scalars (not bool)")
        if type(value) is float and not math.isfinite(value):
            raise ValueError("float values must be finite")
    return entries


def _aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        raise ImportError("Install signal-processing-utils[secret] to use NumericStore") from None
    return AESGCM


def _derive_keys(master, salt):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    material = HKDF(algorithm=hashes.SHA256(), length=96, salt=salt,
                    info=b"NumericStore-v2").derive(master)
    return material[:32], material[32:64], material[64:]


def _lookup_token(index_key, name):
    return hmac.digest(index_key, name.encode("ascii"), "sha256")


class NumericStore:
    """Authenticate at open, decrypt only the requested scalar on each get().

    Stored state contains derived keys and encrypted records, never a plaintext
    value cache. Python cannot guarantee erasure of temporary plaintext or keys.
    Version 1 data must be regenerated; it is intentionally not eagerly decrypted.
    """

    def __init__(self, data_path: str | Path, key_path: str | Path):
        _aesgcm()

        key_file = Path(key_path).read_bytes()
        if not key_file.startswith(_KEY_HEADER):
            raise ValueError("Invalid or unsupported NumericStore key file")
        encoded = key_file[len(_KEY_HEADER):].removesuffix(b"\n")
        try:
            key = base64.b64decode(encoded, altchars=b"-_", validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("Invalid NumericStore key encoding") from None
        if len(key) != 32 or base64.urlsafe_b64encode(key) != encoded:
            raise ValueError("NumericStore requires a canonical Base64 256-bit key")
        data = Path(data_path).read_bytes()
        if not data.startswith(_HEADER) or len(data) < len(_HEADER) + 16 + 8 + 32:
            raise ValueError("Invalid or unsupported NumericStore data file; v1 must be regenerated")
        salt = data[len(_HEADER):len(_HEADER) + 16]
        encryption_key, index_key, authentication_key = _derive_keys(key, salt)
        body, tag = data[:-32], data[-32:]
        expected = hmac.digest(authentication_key, body, "sha256")
        if not hmac.compare_digest(tag, expected):
            raise ValueError("NumericStore authentication failed: wrong key or damaged data")
        position = len(_HEADER) + 16
        count = int.from_bytes(body[position:position + 8], "big")
        position += 8
        records = {}
        if not count or count > (len(body) - position) // 68:
            raise ValueError("Invalid NumericStore record count")
        for _ in range(count):
            if position + 52 > len(body):
                raise ValueError("Truncated NumericStore record")
            token = body[position:position + 32]
            nonce = body[position + 32:position + 44]
            length = int.from_bytes(body[position + 44:position + 52], "big")
            position += 52
            if length < 16 or position + length > len(body) or token in records:
                raise ValueError("Invalid NumericStore record")
            records[token] = (nonce, body[position:position + length])
            position += length
        if position != len(body):
            raise ValueError("Unexpected NumericStore trailing data")
        self._encryption_key = encryption_key
        self._index_key = index_key
        self._aad_prefix = _HEADER + salt
        self._records = records

    @staticmethod
    def create(
        values: Mapping[str, int | float],
        *,
        data_path: str | Path,
        key_path: str | Path,
    ) -> None:
        """Create ciphertext and a fresh random key; never overwrite either file.

        Parent directories must exist. Files are created with mode 0600 on POSIX.
        On ordinary write failures newly created files are removed. The two-file
        operation is not crash-atomic; keep both files after a successful return.
        """
        entries = _validate_values(values)
        destination, key_destination = Path(data_path), Path(key_path)
        if destination.resolve() == key_destination.resolve():
            raise ValueError("data_path and key_path must be different files")
        aesgcm = _aesgcm()
        key = aesgcm.generate_key(bit_length=256)
        salt = os.urandom(16)
        encryption_key, index_key, authentication_key = _derive_keys(key, salt)
        cipher = aesgcm(encryption_key)
        body = bytearray(_HEADER + salt + len(entries).to_bytes(8, "big"))
        # A fresh master key/salt per create and a counter give unique nonces
        # under each derived encryption key, without probabilistic collisions.
        for counter, (name, value) in enumerate(entries.items()):
            token = _lookup_token(index_key, name)
            nonce = counter.to_bytes(12, "big")
            plaintext = json.dumps(value, allow_nan=False).encode("utf-8")
            ciphertext = cipher.encrypt(nonce, plaintext, _HEADER + salt + token)
            body.extend(token + nonce + len(ciphertext).to_bytes(8, "big") + ciphertext)
        encrypted = bytes(body) + hmac.digest(authentication_key, body, "sha256")
        key_bytes = _KEY_HEADER + base64.urlsafe_b64encode(key) + b"\n"
        created = []
        try:
            for path, contents in ((key_destination, key_bytes), (destination, encrypted)):
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                created.append(path)
                try:
                    stream = os.fdopen(fd, "wb")
                except BaseException:
                    os.close(fd)
                    raise
                with stream:
                    stream.write(contents)
        except BaseException:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise

    def get(self, key: str) -> int | float:
        """Return a numeric scalar; raise KeyError if a valid key is absent."""
        _validate_key(key)
        from cryptography.exceptions import InvalidTag

        token = _lookup_token(self._index_key, key)
        try:
            nonce, ciphertext = self._records[token]
        except KeyError:
            raise KeyError(key) from None
        try:
            plaintext = _aesgcm()(self._encryption_key).decrypt(
                nonce, ciphertext, self._aad_prefix + token,
            )
        except InvalidTag:
            raise ValueError("NumericStore record authentication failed") from None
        try:
            value = json.loads(plaintext.decode("utf-8"))
            _validate_values({key: value})
        except (ValueError, TypeError, UnicodeError):
            raise ValueError("Invalid NumericStore numeric payload") from None
        return value
