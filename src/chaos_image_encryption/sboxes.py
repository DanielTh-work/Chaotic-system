
"""Chaotic bitstream-based 8-bit S-box generation."""

import numpy as np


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
