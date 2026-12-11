
"""Chaotic state generation with independent step sizes per system."""

import numpy as np

from .fractional import solve_gl
from .systems import (
    lorenz4_rhs, LORENZ4_X0, LORENZ4_ORDER,
    rossler4_rhs, ROSSLER4_X0, ROSSLER4_ORDER,
    chen4_rhs, CHEN4_X0, CHEN4_ORDER,
)


# Three candidate 4D systems.
# Step sizes are experimental starting values, NOT validated values.
SYSTEMS = {
    "4D_LORENZ": {
        "rhs": lorenz4_rhs,
        "x0": LORENZ4_X0,
        "orders": LORENZ4_ORDER,
        "h": 0.001,
    },
    "4D_ROSSLER": {
        "rhs": rossler4_rhs,
        "x0": ROSSLER4_X0,
        "orders": ROSSLER4_ORDER,
        "h": 0.0001,
    },
    "4D_CHEN": {
        "rhs": chen4_rhs,
        "x0": CHEN4_X0,
        "orders": CHEN4_ORDER,
        "h": 0.001,
    },
}


def states_to_bytes(states, scale=1e8):
    """Convert chaotic states into uint8 bytes."""

    a = np.asarray(states, dtype=np.float64)

    if not np.all(np.isfinite(a)):
        raise ValueError("Non-finite chaotic state encountered.")

    return np.mod(
        np.floor(np.abs(a) * scale),
        256
    ).astype(np.uint8).reshape(-1)


def generate_key(
    system,
    length,
    h=None,
    transient_steps=0,
    scale=1e8,
    max_steps=2_000_000,
):
    """Generate a chaotic byte stream."""

    if system not in SYSTEMS:
        raise ValueError(
            f"Unknown system: {system}. "
            f"Choose from {list(SYSTEMS.keys())}."
        )

    if length < 1:
        raise ValueError("length must be positive.")

    if transient_steps < 0:
        raise ValueError("transient_steps cannot be negative.")

    config = SYSTEMS[system]

    rhs = config["rhs"]
    x0 = config["x0"]
    orders = config["orders"]

    system_h = config["h"] if h is None else float(h)

    if system_h <= 0:
        raise ValueError("Step size h must be positive.")

    needed_steps = (length + len(x0) - 1) // len(x0)
    n_steps = transient_steps + needed_steps

    if n_steps > max_steps:
        raise ValueError(
            f"Requested {n_steps} GL steps; limit is {max_steps}. "
            "Full-history GL is O(N^2)."
        )

    print(
        f"Generating {system} key: "
        f"h={system_h}, steps={n_steps}, bytes={length}"
    )

    trajectory = solve_gl(
        rhs,
        x0,
        orders,
        h=system_h,
        n_steps=n_steps,
    )

    usable = trajectory[transient_steps + 1:]

    stream = states_to_bytes(usable, scale=scale)

    if stream.size < length:
        raise RuntimeError(
            f"Key stream too short: generated {stream.size} "
            f"bytes, expected {length}."
        )

    return stream[:length]


def generate_sbox_bitstream(
    system,
    bit_length=2048,
    transient_steps=0,
):
    """Generate a binary stream from a fractional chaotic system."""

    if system not in SYSTEMS:
        raise ValueError(f"Unknown system: {system}")

    if bit_length <= 0:
        raise ValueError("bit_length must be positive")

    if transient_steps < 0:
        raise ValueError("transient_steps cannot be negative")

    config = SYSTEMS[system]

    rhs = config["rhs"]
    x0 = np.asarray(config["x0"], dtype=np.float64)
    orders = np.asarray(config["orders"], dtype=np.float64)
    h = config["h"]

    needed_steps = int(np.ceil(bit_length / len(x0)))
    n_steps = transient_steps + needed_steps

    trajectory = solve_gl(
        rhs,
        x0,
        orders,
        h=h,
        n_steps=n_steps,
    )

    usable = trajectory[transient_steps + 1:]
    values = usable.reshape(-1)

    if not np.all(np.isfinite(values)):
        raise ValueError("Chaotic trajectory contains invalid values")

    threshold = np.median(values)
    bits = (values > threshold).astype(np.uint8)

    if bits.size < bit_length:
        raise RuntimeError("Not enough bits generated")

    return bits[:bit_length]
