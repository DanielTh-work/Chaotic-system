
"""Chaotic bitstream-based 8-bit S-box generation."""

import numpy as np

from .key_material import AESCTRStream


def generate_sbox(bitstream):
    """Generate a 256-entry bijective S-box."""

    bits = np.asarray(bitstream, dtype=np.uint8).reshape(-1)

    if bits.size != 2048:
        raise ValueError(
            f"S-box generation requires 2048 bits; got {bits.size}"
        )

    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Bitstream must contain only 0 and 1")

    groups = bits.reshape(256, 8)

    powers = 2 ** np.arange(7, -1, -1)
    selection_values = groups @ powers

    available = list(range(256))
    sbox = np.empty(256, dtype=np.uint8)

    for i in range(256):
        selected_index = int(selection_values[i]) % len(available)
        sbox[i] = available.pop(selected_index)

    return sbox


def generate_keyed_sbox(bitstream, sbox_key):
    """Build a deterministic keyed permutation, mixed with chaotic bits."""
    bits = np.asarray(bitstream, dtype=np.uint8).reshape(-1)
    if bits.size != 2048 or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Keyed S-box generation requires 2048 binary values")
    if len(sbox_key) != 32:
        raise ValueError("S-box key must be 256 bits")

    # AES-CTR supplies the shuffle words; the fixed chaotic bitstream masks
    # each word without changing the system's initial state or trajectory.
    chaotic_bytes = np.packbits(bits)
    random_stream = AESCTRStream(sbox_key, bytes(16))
    available = list(range(256))
    sbox = np.empty(256, dtype=np.uint8)
    draw = 0

    for i in range(255, 0, -1):
        span = i + 1
        limit = (1 << 32) - ((1 << 32) % span)
        while True:
            random_word = int.from_bytes(random_stream.read(4), "big")
            chaos_byte = int(chaotic_bytes[draw % chaotic_bytes.size])
            draw += 1
            chaos_word = int.from_bytes(bytes([chaos_byte]) * 4, "big")
            candidate = random_word ^ chaos_word
            if candidate < limit:
                break

        selected = candidate % span
        sbox[i] = available.pop(selected)

    sbox[0] = available[0]
    return sbox


def inverse_sbox(sbox):
    """Generate the inverse S-box."""

    sbox = np.asarray(sbox, dtype=np.uint8).reshape(-1)

    if not validate_sbox(sbox):
        raise ValueError("Invalid S-box")

    inverse = np.empty(256, dtype=np.uint8)
    inverse[sbox] = np.arange(256, dtype=np.uint8)

    return inverse


def validate_sbox(sbox):
    """Check that the S-box is a permutation of 0..255."""

    sbox = np.asarray(sbox).reshape(-1)

    return (
        sbox.size == 256
        and np.array_equal(np.sort(sbox), np.arange(256))
    )


def generate_sboxes(bitstreams):
    """Generate three S-boxes from three chaotic bitstreams."""

    required = (
        "4D_LORENZ",
        "4D_ROSSLER",
        "4D_CHEN",
    )

    result = {}

    for system in required:
        if system not in bitstreams:
            raise ValueError(f"Missing bitstream for {system}")

        result[system] = generate_sbox(bitstreams[system])

    return result


if __name__ == "__main__":

    rng = np.random.default_rng(42)

    test_bits = rng.integers(
        0, 2, size=2048, dtype=np.uint8
    )

    test_sbox = generate_sbox(test_bits)
    test_inverse = inverse_sbox(test_sbox)

    original = np.arange(256, dtype=np.uint8)
    recovered = test_inverse[test_sbox[original]]

    print("Valid S-box:", validate_sbox(test_sbox))
    print("Unique entries:", len(np.unique(test_sbox)))
    print("Inverse test:", np.array_equal(original, recovered))
