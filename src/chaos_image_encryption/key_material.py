"""Master-key derivation, AES-CTR streams, and ciphertext authentication."""

import hashlib
import hmac
import secrets
import struct

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

MASTER_KEY_BYTES = 32
NONCE_BYTES = 16
FORMAT_VERSION = 2
_HKDF_SALT = b"chaos-image-encryption/hkdf-salt/v2"
SYSTEMS = ("4D_LORENZ", "4D_ROSSLER", "4D_CHEN")


def generate_master_key():
    """Generate a 256-bit key encoded as 64 hexadecimal characters."""
    return secrets.token_hex(MASTER_KEY_BYTES)


def validate_master_key(master_key):
    """Return a validated 32-byte master key from bytes or hexadecimal text."""
    if isinstance(master_key, bytes):
        key = master_key
    elif isinstance(master_key, str) and len(master_key) == MASTER_KEY_BYTES * 2:
        try:
            key = bytes.fromhex(master_key)
        except ValueError as exc:
            raise ValueError("Master key must be 64 hexadecimal characters") from exc
    else:
        raise ValueError("Master key must be 64 hexadecimal characters")
    if len(key) != MASTER_KEY_BYTES:
        raise ValueError("Master key must be exactly 256 bits")
    return key


def derive_key(master_key, purpose, system=None, nonce=None):
    """Derive one 256-bit key with purpose/system domain separation."""
    key = validate_master_key(master_key)
    if system is not None and system not in SYSTEMS:
        raise ValueError(f"Unknown chaotic system: {system}")
    if nonce is not None and (not isinstance(nonce, bytes) or len(nonce) != NONCE_BYTES):
        raise ValueError("Nonce must be exactly 16 bytes")

    label = f"chaos-image-encryption/v{FORMAT_VERSION}/{purpose}"
    if system is not None:
        label += f"/{system}"
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_HKDF_SALT if nonce is None else nonce,
        info=label.encode("ascii"),
    ).derive(key)


class AESCTRStream:
    """Incremental AES-256-CTR stream for fixed or image-sized outputs."""

    def __init__(self, key, initial_counter):
        if len(initial_counter) != 16:
            raise ValueError("AES-CTR initial counter must be 16 bytes")
        self._initial_counter = int.from_bytes(initial_counter, "big")
        self._bytes_read = 0
        self._encryptor = Cipher(
            algorithms.AES(key), modes.CTR(initial_counter)
        ).encryptor()

    def read(self, length):
        if length < 0:
            raise ValueError("Stream length cannot be negative")
        final_blocks = (self._bytes_read + length + 15) // 16
        if final_blocks and self._initial_counter + final_blocks > 1 << 128:
            raise ValueError("AES-CTR counter space exhausted")
        result = bytearray()
        remaining = length
        while remaining:
            chunk_length = min(remaining, 1024 * 1024)
            result.extend(self._encryptor.update(bytes(chunk_length)))
            remaining -= chunk_length
        self._bytes_read += length
        return bytes(result)


def authentication_tag(master_key, metadata, ciphertext):
    """Authenticate canonical image metadata and contiguous RGB ciphertext."""
    nonce = bytes.fromhex(metadata["nonce"])
    width = int(metadata["width"])
    height = int(metadata["height"])
    mode = metadata["mode"]
    if len(nonce) != NONCE_BYTES or mode != "RGB":
        raise ValueError("Invalid encrypted-image metadata")
    header = struct.pack(
        ">B16sII3s",
        FORMAT_VERSION,
        nonce,
        width,
        height,
        mode.encode("ascii"),
    )
    key = derive_key(master_key, "authentication/HMAC-SHA256", nonce=nonce)
    mac = hmac.new(key, digestmod=hashlib.sha256)
    mac.update(header)
    mac.update(memoryview(ciphertext).cast("B"))
    return mac.digest()


def verify_authentication(master_key, metadata, ciphertext):
    """Verify the full HMAC-SHA256 tag using a constant-time comparison."""
    try:
        supplied = bytes.fromhex(metadata["tag"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing or invalid authentication tag") from exc
    if len(supplied) != hashlib.sha256().digest_size:
        raise ValueError("Invalid authentication tag length")
    expected = authentication_tag(master_key, metadata, ciphertext)
    if not hmac.compare_digest(expected, supplied):
        raise ValueError("Authentication failed: wrong key or modified ciphertext")
