"""Three-layer XOR + feedback diffusion + keyed S-box image encryption."""

from pathlib import Path
import secrets

import numpy as np
from PIL import Image, PngImagePlugin

from .key_material import (
    AESCTRStream,
    FORMAT_VERSION,
    NONCE_BYTES,
    SYSTEMS,
    authentication_tag,
    derive_key,
    validate_master_key,
    verify_authentication,
)
from .keys import generate_key, generate_sbox_bitstream
from .sboxes import generate_keyed_sbox, inverse_sbox

LAYER_ORDER = SYSTEMS
PNG_FIELDS = {
    "version": "chaos_format_version",
    "nonce": "chaos_nonce",
    "tag": "chaos_authentication_tag",
    "width": "chaos_width",
    "height": "chaos_height",
    "mode": "chaos_mode",
}


def _create_sboxes(master_key, transient_steps=0):
    """Generate deterministic per-system S-boxes from fixed chaotic streams."""
    boxes = {}
    for system in LAYER_ORDER:
        bits = generate_sbox_bitstream(
            system=system,
            bit_length=2048,
            transient_steps=transient_steps,
        )
        key = derive_key(master_key, "sbox/AES-256-CTR", system=system)
        boxes[system] = generate_keyed_sbox(bits, key)
    return boxes


def _xor_feedback_diffusion(data, iv):
    """Apply the existing reversible forward XOR feedback diffusion."""
    source = np.asarray(data, dtype=np.uint8).reshape(-1)
    if source.size == 0:
        return source.copy()
    output = np.empty_like(source)
    output[0] = np.bitwise_xor(source[0], iv)
    for i in range(1, source.size):
        output[i] = np.bitwise_xor(source[i], output[i - 1])
    return output


def _inverse_xor_feedback_diffusion(data, iv):
    """Reverse the existing forward XOR feedback diffusion."""
    source = np.asarray(data, dtype=np.uint8).reshape(-1)
    if source.size == 0:
        return source.copy()
    output = np.empty_like(source)
    output[0] = np.bitwise_xor(source[0], iv)
    output[1:] = np.bitwise_xor(source[1:], source[:-1])
    return output


def _combined_mask(master_key, nonce, system, chaotic_key):
    stream_key = derive_key(
        master_key,
        "mask/AES-256-CTR",
        system=system,
        nonce=nonce,
    )
    stream = AESCTRStream(stream_key, nonce)
    mask = np.empty_like(chaotic_key)
    for start in range(0, chaotic_key.size, 1024 * 1024):
        end = min(start + 1024 * 1024, chaotic_key.size)
        random_bytes = np.frombuffer(stream.read(end - start), dtype=np.uint8)
        np.bitwise_xor(chaotic_key[start:end], random_bytes, out=mask[start:end])
    return mask


def _apply_layer(pixels, system, sboxes, master_key, nonce,
                 transient_steps=0, scale=1e8):
    data = pixels.reshape(-1)
    chaotic_key = generate_key(
        system=system,
        length=data.size,
        transient_steps=transient_steps,
        scale=scale,
    )
    mask = _combined_mask(master_key, nonce, system, chaotic_key)
    mixed = np.bitwise_xor(data, mask)
    diffused = _xor_feedback_diffusion(mixed, iv=chaotic_key[0])
    return sboxes[system][diffused].reshape(pixels.shape)


def _validate_metadata(cipher, metadata):
    try:
        version = int(metadata["version"])
        nonce = bytes.fromhex(metadata["nonce"])
        width = int(metadata["width"])
        height = int(metadata["height"])
        mode = metadata["mode"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Encrypted image is missing valid key metadata") from exc
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported encrypted-image format version: {version}")
    if len(nonce) != NONCE_BYTES:
        raise ValueError("Encrypted image has an invalid nonce")
    if mode != "RGB" or cipher.shape != (height, width, 3):
        raise ValueError("Encrypted image dimensions or mode do not match metadata")
    return nonce


def _encrypt_array_with_nonce(
    image, master_key, nonce, transient_steps=0, scale=1e8
):
    """Internal controlled-evaluation entry point; nonce reuse is unsafe normally."""
    master_key = validate_master_key(master_key)
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected an RGB image")
    if not isinstance(nonce, bytes) or len(nonce) != NONCE_BYTES:
        raise ValueError("Nonce must be exactly 16 bytes")

    sboxes = _create_sboxes(master_key, transient_steps)
    pixels = arr.copy()
    for system in LAYER_ORDER:
        pixels = _apply_layer(
            pixels, system, sboxes, master_key, nonce, transient_steps, scale
        )

    metadata = {
        "version": FORMAT_VERSION,
        "nonce": nonce.hex(),
        "width": int(pixels.shape[1]),
        "height": int(pixels.shape[0]),
        "mode": "RGB",
    }
    metadata["tag"] = authentication_tag(master_key, metadata, pixels).hex()
    return pixels, metadata


def encrypt_array(image, master_key, transient_steps=0, scale=1e8):
    """Encrypt RGB pixels with a fresh random nonce for every call."""
    return _encrypt_array_with_nonce(
        image,
        master_key,
        secrets.token_bytes(NONCE_BYTES),
        transient_steps=transient_steps,
        scale=scale,
    )


def decrypt_array(cipher, master_key, metadata, transient_steps=0, scale=1e8):
    """Authenticate then decrypt RGB pixels using their PNG metadata."""
    master_key = validate_master_key(master_key)
    arr = np.ascontiguousarray(cipher, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected an RGB image")
    nonce = _validate_metadata(arr, metadata)
    verify_authentication(master_key, metadata, arr)

    sboxes = _create_sboxes(master_key, transient_steps)
    pixels = arr.copy()
    for system in reversed(LAYER_ORDER):
        data = pixels.reshape(-1)
        chaotic_key = generate_key(
            system=system,
            length=data.size,
            transient_steps=transient_steps,
            scale=scale,
        )
        inverse = inverse_sbox(sboxes[system])
        substituted = inverse[data]
        diffused = _inverse_xor_feedback_diffusion(
            substituted, iv=chaotic_key[0]
        )
        mask = _combined_mask(master_key, nonce, system, chaotic_key)
        pixels = np.bitwise_xor(diffused, mask).reshape(pixels.shape)
    return pixels


def encrypt_image(input_path, output_path, master_key, **kwargs):
    if Path(output_path).suffix.lower() != ".png":
        raise ValueError("Encrypted images must be saved as PNG to retain key metadata")
    with Image.open(input_path) as image:
        source = np.asarray(image.convert("RGB"), dtype=np.uint8)
    encrypted, metadata = encrypt_array(source, master_key, **kwargs)
    png_metadata = PngImagePlugin.PngInfo()
    for key, field in PNG_FIELDS.items():
        png_metadata.add_text(field, str(metadata[key]))
    Image.fromarray(encrypted, "RGB").save(
        output_path, format="PNG", pnginfo=png_metadata
    )


def decrypt_image(input_path, output_path, master_key, **kwargs):
    with Image.open(input_path) as image:
        if image.mode != "RGB":
            raise ValueError("Encrypted image must be RGB PNG")
        png_info = image.info
        metadata = {}
        for key, field in PNG_FIELDS.items():
            if field not in png_info:
                raise ValueError(
                    "Image has no keyed-encryption metadata; legacy files "
                    "are not accepted by keyed decryption"
                )
            metadata[key] = png_info[field]
        source = np.asarray(image, dtype=np.uint8)
    decrypted = decrypt_array(source, master_key, metadata, **kwargs)
    Image.fromarray(decrypted, "RGB").save(output_path)
