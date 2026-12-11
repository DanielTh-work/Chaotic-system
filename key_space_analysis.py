"""Report the theoretical master-key space and its security limits."""

MASTER_KEY_BITS = 256


def analyze_key_space():
    print("KEY SPACE ANALYSIS")
    print("=" * 45)
    print("Theoretical master-key space: 2^256")
    print(f"Master-key size: {MASTER_KEY_BITS} bits")
    print("This is the theoretical input space, not effective cipher security.")
    print("A 256-bit key does not establish that the chaotic cipher is secure.")


if __name__ == "__main__":
    analyze_key_space()
