import base64
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from utils.secret import NumericStore


class NumericStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "constants.enc"
        self.key = self.root / "constants.key"
        self.values = {"Y11": 123456789012345678901234567890, "P33": 0.125,
                       "AB01": -0.0, "Z0": -45, "F1": 1.7976931348623157e308}

    def create(self):
        NumericStore.create(self.values, data_path=self.data, key_path=self.key)

    def test_roundtrip_in_other_process(self):
        self.create()
        script = """
import json, sys
from utils.secret import NumericStore
store = NumericStore(data_path=sys.argv[1], key_path=sys.argv[2])
print(json.dumps({key: store.get(key) for key in ('Y11', 'P33', 'AB01', 'Z0', 'F1')}))
"""
        result = subprocess.run([sys.executable, "-c", script, str(self.data), str(self.key)],
                                cwd=self.root, text=True, capture_output=True, check=True)
        actual = json.loads(result.stdout)
        self.assertEqual(actual, self.values)
        self.assertIs(type(actual["Y11"]), int)
        self.assertIs(type(actual["P33"]), float)
        self.assertEqual(math.copysign(1, actual["AB01"]), -1)
        if os.name == "posix":
            self.assertEqual(self.key.stat().st_mode & 0o777, 0o600)
        store = NumericStore(self.data, self.key)
        with self.assertRaises(KeyError):
            store.get("X99")
        for key in (None, "y11", "Y11\n"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                store.get(key)

    def test_missing_key_and_no_plaintext(self):
        self.create()
        encrypted = self.data.read_bytes()
        for marker in (b'Y11', b'P33', b'123456789012345678901234567890'):
            self.assertNotIn(marker, encrypted)
        raw_key = base64.urlsafe_b64decode(self.key.read_bytes().split(b":", 1)[1])
        self.assertNotIn(raw_key, encrypted)
        self.key.unlink()
        with self.assertRaises(FileNotFoundError):
            NumericStore(self.data, self.key)
        with self.assertRaises(TypeError):
            NumericStore(data_path=self.data)

    def test_wrong_keys_fail_authentication(self):
        self.create()
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        for _ in range(16):
            self.key.write_bytes(b"NumericStore-key-v1:" +
                                 base64.urlsafe_b64encode(AESGCM.generate_key(256)) + b"\n")
            with self.assertRaisesRegex(ValueError, "authentication failed"):
                NumericStore(self.data, self.key)

    def test_every_byte_is_protected(self):
        self.create()
        original = self.data.read_bytes()
        for index in range(len(original)):
            changed = bytearray(original)
            changed[index] ^= 1
            self.data.write_bytes(changed)
            with self.subTest(index=index), self.assertRaises(ValueError):
                NumericStore(self.data, self.key)
        for changed in (b"", original[:10], original[:-1], original + b"x"):
            self.data.write_bytes(changed)
            with self.assertRaises(ValueError):
                NumericStore(self.data, self.key)

    def test_fresh_keys_and_ciphertext(self):
        self.create()
        data2, key2 = self.root / "other.enc", self.root / "other.key"
        NumericStore.create(self.values, data_path=data2, key_path=key2)
        self.assertNotEqual(self.key.read_bytes(), key2.read_bytes())
        self.assertNotEqual(self.data.read_bytes(), data2.read_bytes())

    def test_no_overwrite_and_cleanup(self):
        self.create()
        original = self.data.read_bytes(), self.key.read_bytes()
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(original, (self.data.read_bytes(), self.key.read_bytes()))
        self.key.unlink()
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertFalse(self.key.exists())
        self.assertEqual(self.data.read_bytes(), original[0])
        self.data.unlink()
        with patch("utils.secret.numeric_store.os.fdopen", side_effect=OSError("write failure")):
            # Simulate failure before the stream takes ownership of the fd.
            with self.assertRaises(OSError):
                self.create()
        self.assertFalse(self.key.exists())
        self.assertFalse(self.data.exists())

    def test_invalid_input_leaves_no_files(self):
        for values in ({}, {"y11": 1}, {"Y11": True}, {"Y11": "1"},
                       {"Y11": float("nan")}, {"Y11": float("inf")}):
            with self.subTest(values=values), self.assertRaises((ValueError, TypeError)):
                NumericStore.create(values, data_path=self.data, key_path=self.key)
            self.assertFalse(self.data.exists())
            self.assertFalse(self.key.exists())
        with self.assertRaises(ValueError):
            NumericStore.create(self.values, data_path=self.data, key_path=self.data)

    def test_lazy_single_value_decryption_without_cache(self):
        self.create()
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        decrypted = []

        class ObservedCipher:
            def __init__(self, key):
                self.cipher = AESGCM(key)

            def decrypt(self, *args):
                value = self.cipher.decrypt(*args)
                decrypted.append(value)
                return value

        with patch("utils.secret.numeric_store._aesgcm", return_value=ObservedCipher):
            store = NumericStore(self.data, self.key)
            self.assertEqual(decrypted, [])
            before = dict(vars(store))
            with self.assertRaises(KeyError) as error:
                store.get("X999")
            self.assertEqual(error.exception.args, ("X999",))
            self.assertEqual(decrypted, [])
            self.assertEqual(store.get("P33"), 0.125)
            self.assertEqual(decrypted, [b"0.125"])
            self.assertEqual(store.get("P33"), 0.125)
            self.assertEqual(decrypted, [b"0.125", b"0.125"])
            self.assertEqual(vars(store), before)
            self.assertFalse(hasattr(store, "_values"))

    def test_hidden_index_and_unique_nonces(self):
        self.create()
        store = NumericStore(self.data, self.key)
        self.assertTrue(all(isinstance(token, bytes) and len(token) == 32
                            for token in store._records))
        nonces = [record[0] for record in store._records.values()]
        self.assertEqual(len(set(nonces)), len(self.values))
        other_data, other_key = self.root / "other.enc", self.root / "other.key"
        NumericStore.create(self.values, data_path=other_data, key_path=other_key)
        other = NumericStore(other_data, other_key)
        self.assertTrue(set(store._records).isdisjoint(other._records))

    def test_record_binding_rejects_swapping_and_cross_store_copy(self):
        self.create()
        from utils.secret.numeric_store import _lookup_token
        store = NumericStore(self.data, self.key)
        y = _lookup_token(store._index_key, "Y11")
        p = _lookup_token(store._index_key, "P33")
        store._records[y] = store._records[p]
        with self.assertRaisesRegex(ValueError, "record authentication failed"):
            store.get("Y11")
        other_data, other_key = self.root / "other.enc", self.root / "other.key"
        NumericStore.create(self.values, data_path=other_data, key_path=other_key)
        other = NumericStore(other_data, other_key)
        store._records[y] = next(iter(other._records.values()))
        with self.assertRaisesRegex(ValueError, "record authentication failed"):
            store.get("Y11")

    def test_v1_rejected_without_decryption(self):
        self.create()
        data = self.data.read_bytes().replace(b"NumericStore\x00\x02", b"NumericStore\x00\x01", 1)
        self.data.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "v1 must be regenerated"):
            NumericStore(self.data, self.key)

    def test_invalid_key_files(self):
        self.create()
        for content in (b"", b"wrong-version", b"NumericStore-key-v1:!!!!",
                        b"NumericStore-key-v1:" + base64.urlsafe_b64encode(b"short")):
            self.key.write_bytes(content)
            with self.subTest(content=content), self.assertRaises(ValueError):
                NumericStore(self.data, self.key)
