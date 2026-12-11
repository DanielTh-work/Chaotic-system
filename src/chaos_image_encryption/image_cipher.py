
"""Three-layer XOR + feedback diffusion + dynamically generated S-box encryption."""

import numpy as np
from PIL import Image

from .keys import generate_key, generate_sbox_bitstream
from .sboxes import generate_sboxes, inverse_sbox

LAYER_ORDER = ("4D_LORENZ", "4D_ROSSLER", "4D_CHEN")


def _create_sboxes(transient_steps=0):
    """Generate one S-box from each chaotic system."""

    bitstreams = {}

    for system in LAYER_ORDER:
        print(f"Generating S-box bitstream: {system}")

        bitstreams[system] = generate_sbox_bitstream(
            system=system,
            bit_length=2048,
            transient_steps=transient_steps,
        )

    boxes = generate_sboxes(bitstreams)

    # Save each generated S-box as a 16x16 CSV table.
    for system in LAYER_ORDER:
        table = boxes[system].reshape(16, 16)
        filename = f"sbox_{system}.csv"

        np.savetxt(
            filename,
            table,
            delimiter=",",
            fmt="%d"
        )

        print(f"Saved generated S-box: {filename}")
        print(f"\n{system} S-box:")
        print(table)

    for system in LAYER_ORDER:
        print(
            f"{system} S-box valid:",
            len(np.unique(boxes[system])) == 256
        )

    return boxes


def _xor_feedback_diffusion(data, iv):
    """Apply reversible forward XOR feedback diffusion."""

    source = np.asarray(data, dtype=np.uint8).reshape(-1)

    if source.size == 0:
        return source.copy()

    output = np.empty_like(source)

    output[0] = np.bitwise_xor(source[0], iv)

    for i in range(1, source.size):
        output[i] = np.bitwise_xor(source[i], output[i - 1])

    return output


def _inverse_xor_feedback_diffusion(data, iv):
    """Reverse forward XOR feedback diffusion."""

    source = np.asarray(data, dtype=np.uint8).reshape(-1)

    if source.size == 0:
        return source.copy()

    output = np.empty_like(source)

    output[0] = np.bitwise_xor(source[0], iv)

    output[1:] = np.bitwise_xor(
        source[1:],
        source[:-1]
    )

    return output


def _apply_layer(pixels, system, sboxes,
                 transient_steps=0, scale=1e8):
    """Apply chaotic XOR, feedback diffusion, and S-box substitution."""

    data = pixels.reshape(-1)

    # Generate chaotic key.
    key = generate_key(
        system=system,
        length=data.size,
        transient_steps=transient_steps,
        scale=scale,
    )

    # Stage 1: Chaotic XOR.
    mixed = np.bitwise_xor(data, key)

    # Stage 2: Feedback diffusion.
    # The first chaotic key byte is used as the IV.
    diffused = _xor_feedback_diffusion(
        mixed,
        iv=key[0]
    )

    # Stage 3: Nonlinear S-box substitution.
    substituted = sboxes[system][diffused]

    return substituted.reshape(pixels.shape)


def encrypt_array(image, transient_steps=0, scale=1e8):
    """Encrypt an RGB image through all three systems."""

    arr = np.asarray(image, dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected an RGB image")

    sboxes = _create_sboxes(transient_steps)
    pixels = arr.copy()

    for system in LAYER_ORDER:
        print(f"Applying encryption layer: {system}")

        pixels = _apply_layer(
            pixels,
            system,
            sboxes,
            transient_steps,
            scale,
        )

    return pixels


def decrypt_array(cipher, transient_steps=0, scale=1e8):
    """Decrypt by reversing S-box, feedback diffusion, and XOR."""

    arr = np.asarray(cipher, dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected an RGB image")

    sboxes = _create_sboxes(transient_steps)
    pixels = arr.copy()

    for system in reversed(LAYER_ORDER):
        print(f"Applying decryption layer: {system}")

        data = pixels.reshape(-1)

        # Generate the same chaotic key.
        key = generate_key(
            system=system,
            length=data.size,
            transient_steps=transient_steps,
            scale=scale,
        )

        # Stage 1: Reverse S-box substitution.
        inv = inverse_sbox(sboxes[system])
        substituted = inv[data]

        # Stage 2: Reverse feedback diffusion.
        diffused = _inverse_xor_feedback_diffusion(
            substituted,
            iv=key[0]
        )

        # Stage 3: Reverse chaotic XOR.
        data = np.bitwise_xor(diffused, key)

        pixels = data.reshape(pixels.shape)

    return pixels


def encrypt_image(input_path, output_path, **kwargs):
    with Image.open(input_path) as im:
        source = np.asarray(im.convert("RGB"), dtype=np.uint8)

    encrypted = encrypt_array(source, **kwargs)

    Image.fromarray(encrypted, "RGB").save(output_path)


def decrypt_image(input_path, output_path, **kwargs):
    with Image.open(input_path) as im:
        source = np.asarray(im.convert("RGB"), dtype=np.uint8)

    decrypted = decrypt_array(source, **kwargs)

    Image.fromarray(decrypted, "RGB").save(output_path)
