"""Versioned AES-256-GCM numeric stores with separately managed keys."""

import base64
import binascii
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import re


_HEADER = b"NumericStore\x00\x01AES-256-GCM\x00"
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


class NumericStore:
    """Read numeric values from authenticated ciphertext using a separate key file.

    The entire mapping is decrypted in memory at construction. No plaintext is
    written to disk. File formats are versioned and independent of platform.
    """

    def __init__(self, data_path: str | Path, key_path: str | Path):
        aesgcm = _aesgcm()
        from cryptography.exceptions import InvalidTag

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
        if not data.startswith(_HEADER) or len(data) < len(_HEADER) + 12 + 16:
            raise ValueError("Invalid or unsupported NumericStore data file")
        nonce = data[len(_HEADER):len(_HEADER) + 12]
        try:
            plaintext = aesgcm(key).decrypt(nonce, data[len(_HEADER) + 12:], _HEADER)
        except InvalidTag:
            raise ValueError("NumericStore authentication failed: wrong key or damaged data") from None
        try:
            self._values = _validate_values(json.loads(plaintext.decode("utf-8")))
        except (ValueError, TypeError, UnicodeError):
            raise ValueError("Invalid NumericStore numeric payload") from None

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
        nonce = os.urandom(12)
        plaintext = json.dumps(entries, ensure_ascii=True, allow_nan=False,
                               separators=(",", ":")).encode("utf-8")
        encrypted = _HEADER + nonce + aesgcm(key).encrypt(nonce, plaintext, _HEADER)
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
        return self._values[key]
