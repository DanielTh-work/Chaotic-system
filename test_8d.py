
import numpy as np

from chaos_image_encryption.systems import (
    chen8_rhs,
    CHEN8_X0,
    CHEN8_ORDER
)

from chaos_image_encryption.fractional import solve_gl

print("Testing 8D Chen system")
print("Initial state:", CHEN8_X0)
print("Fractional orders:", CHEN8_ORDER)


trajectory = solve_gl(
    chen8_rhs,
    CHEN8_X0,
    CHEN8_ORDER,
    h=0.001,
    n_steps=73625,
    progress_every=1000
)


print("\nFinal state:")
print(trajectory[-1])

print("\nMaximum absolute value per variable:")
print(np.max(np.abs(trajectory), axis=0))

print("\nAll values finite:", np.all(np.isfinite(trajectory)))
