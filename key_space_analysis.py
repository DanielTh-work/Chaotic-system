"""
Key Space Analysis for the 3-layer chaotic image encryption system.

IMPORTANT:
Only parameters that are genuinely secret and configurable
should be included in SECRET_PARAMETERS.

Fixed public system parameters do NOT count as secret keys.
"""

import math


# ============================================================
# 1. DEFINE SECRET PARAMETERS
# ============================================================

# Currently, the implementation uses fixed initial conditions,
# fixed system parameters, and no external secret key input.
#
# Therefore, leave this dictionary empty until the encryption
# implementation actually accepts secret parameters.

SECRET_PARAMETERS = {
    # Example ONLY, if these become actual secret inputs:
    #
    # "lorenz_x0": {
    #     "minimum": 0.0,
    #     "maximum": 10.0,
    #     "precision": 8,
    # },
}


# ============================================================
# 2. CALCULATE POSSIBLE VALUES
# ============================================================

def calculate_parameter_possibilities(minimum, maximum, precision):
    """
    Calculate the number of representable decimal values.

    Example:
    minimum = 0
    maximum = 10
    precision = 8

    Possible values = 10 * 10^8 + 1
    """

    if maximum < minimum:
        raise ValueError("Maximum must be >= minimum.")

    if precision < 0:
        raise ValueError("Precision cannot be negative.")

    return int(round((maximum - minimum) * (10 ** precision))) + 1


# ============================================================
# 3. CALCULATE TOTAL KEY SPACE
# ============================================================

def analyze_key_space(parameters):

    if not parameters:
        print("\nKEY SPACE ANALYSIS")
        print("=" * 45)
        print("No configurable secret parameters are defined.")
        print("The current implementation uses fixed parameters.")
        print("Therefore, the current declared secret key space is:")
        print("Total configurations: 1")
        print("Key space: 0 bits")
        print("\nThis does NOT mean the encryption has been broken.")
        print("It means a secret-key mechanism has not been defined.")
        return

    total_keys = 1

    print("\nKEY SPACE ANALYSIS")
    print("=" * 45)

    for name, settings in parameters.items():

        possibilities = calculate_parameter_possibilities(
            settings["minimum"],
            settings["maximum"],
            settings["precision"],
        )

        total_keys *= possibilities

        print(f"\nParameter: {name}")
        print(f"Possible values: {possibilities:,}")

    key_space_bits = math.log2(total_keys)

    print("\n" + "=" * 45)
    print(f"Total possible keys: {total_keys:,}")
    print(f"Key space in bits: {key_space_bits:.4f}")
    print("=" * 45)


# ============================================================
# 4. MAIN
# ============================================================

if __name__ == "__main__":
    analyze_key_space(SECRET_PARAMETERS)
