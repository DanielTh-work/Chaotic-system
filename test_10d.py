
import numpy as np

from chaos_image_encryption.systems import (
    chen10_rhs,
    CHEN10_X0,
    CHEN10_ORDER
)

from chaos_image_encryption.fractional import solve_gl

print("Testing 10D Chen system")
print("Initial state:", CHEN10_X0)
print("Fractional orders:", CHEN10_ORDER)

h = 0.0001
n_steps = 78644

print("\nStep size:", h)
print("Total steps:", n_steps)
print("Simulation time:", n_steps * h)

trajectory = solve_gl(
    chen10_rhs,
    CHEN10_X0,
    CHEN10_ORDER,
    h=h,
    n_steps=n_steps,
    progress_every=1000
)

print("\nFinal state:")
print(trajectory[-1])

print("\nMaximum absolute value per variable:")
print(np.max(np.abs(trajectory), axis=0))

print("\nAll values finite:", np.all(np.isfinite(trajectory)))
