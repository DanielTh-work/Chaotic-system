
"""Chaotic state generation with independent step sizes per system.

The system equations, initial conditions, and fractional orders are
defined in systems.py.

IMPORTANT:
- The step sizes below are experimental settings, not verified paper values.
- states_to_bytes() uses an assumed conversion because the exact
  byte-mapping procedure must be verified against the paper.
"""

import numpy as np

from .fractional import solve_gl
from .systems import (
    fomhs5_rhs, FOMHS5_X0, FOMHS5_ORDER,
    chen8_rhs, CHEN8_X0, CHEN8_ORDER,
    chen10_rhs, CHEN10_X0, CHEN10_ORDER,
)


# Each system has its own numerical integration step size.
SYSTEMS = {
    "5D": {
        "rhs": fomhs5_rhs,
        "x0": FOMHS5_X0,
        "orders": FOMHS5_ORDER,
        "h": 0.005,
    },
    "8D": {
        "rhs": chen8_rhs,
        "x0": CHEN8_X0,
        "orders": CHEN8_ORDER,
        "h": 0.0005,
    },
    "10D": {
        "rhs": chen10_rhs,
        "x0": CHEN10_X0,
        "orders": CHEN10_ORDER,
        "h": 0.0001,  # Experimental starting value; test stability.
    },
}


def states_to_bytes(states, scale=1e8):
    """
    Convert chaotic states into uint8 bytes.

    ASSUMPTION:
        byte = floor(abs(state) * scale) mod 256

    State values are interleaved by time.
    This conversion still needs verification against the paper.
    """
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
    """
    Generate a chaotic byte stream.

    Parameters
    ----------
    system : str
        "5D", "8D", or "10D".

    length : int
        Required number of output bytes.

    h : float or None
        Optional override for this system's configured step size.
        If None, the system-specific step size is used.

    transient_steps : int
        Number of initial steps discarded.

    scale : float
        Scaling factor used by the assumed byte conversion.

    max_steps : int
        Maximum number of GL integration steps.
    """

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

    # Use the system-specific step size unless explicitly overridden.
    system_h = config["h"] if h is None else float(h)

    if system_h <= 0:
        raise ValueError("Step size h must be positive.")

    # Calculate the number of steps required to generate enough bytes.
    needed_steps = (length + len(x0) - 1) // len(x0)
    n_steps = transient_steps + needed_steps

    if n_steps > max_steps:
        raise ValueError(
            f"Requested {n_steps} GL steps; limit is {max_steps}. "
            "Full-history GL is O(N^2). "
            "Use a smaller image or a validated fast solver."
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

    # Discard the initial transient.
    usable = trajectory[transient_steps + 1:]

    stream = states_to_bytes(
        usable,
        scale=scale,
    )

    if stream.size < length:
        raise RuntimeError(
            f"Key stream too short: generated {stream.size} "
            f"bytes, expected {length}."
        )

    return stream[:length]

def generate_sbox_bitstream(system, bit_length=2048, transient_steps=0):
    """
    Generate a binary stream from a fractional chaotic system.

    The trajectory values are flattened, thresholded using their
    median, and converted into binary values.

    Note: This is our current implementation choice for extracting
    bits. Verify it against reference 51 before claiming exact
    reproduction.
    """
    if system not in SYSTEMS:
        raise ValueError(f"Unknown system: {system}")

    if bit_length <= 0:
        raise ValueError("bit_length must be positive")

    config = SYSTEMS[system]

    rhs = config["rhs"]
    x0 = np.asarray(config["x0"], dtype=np.float64)
    orders = np.asarray(config["orders"], dtype=np.float64)
    h = config["h"]

    # Each trajectory step provides one value per state variable.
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
