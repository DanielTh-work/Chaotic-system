"""Three 4D hyperchaotic vector fields for fractional-order experiments.

Right-hand sides, parameters, initial conditions and order (alpha = 0.98)
match the standalone ABM / Lyapunov / bifurcation scripts.
"""

import numpy as np


# ============================================================
# 1. 4D hyperchaotic Lorenz
# ============================================================

LORENZ4_PARAMS = dict(
    sigma=10.0,
    rho=28.0,
    beta=8.0 / 3.0,
    r=-1.0,
)

LORENZ4_X0 = np.array([1.0, 1.0, 1.0, 1.0])
LORENZ4_ORDER = np.array([0.98, 0.98, 0.98, 0.98])


def lorenz4_rhs(x, p=LORENZ4_PARAMS):
    x1, x2, x3, x4 = x
    return np.array([
        p["sigma"] * (x2 - x1) + x4,
        p["rho"] * x1 - x2 - x1 * x3,
        x1 * x2 - p["beta"] * x3,
        -x2 * x3 + p["r"] * x4,
    ], dtype=float)


def lorenz4_jac(x, p=LORENZ4_PARAMS):
    x1, x2, x3, x4 = x
    return np.array([
        [-p["sigma"], p["sigma"], 0.0, 1.0],
        [p["rho"] - x3, -1.0, -x1, 0.0],
        [x2, x1, -p["beta"], 0.0],
        [0.0, -x3, -x2, p["r"]],
    ], dtype=float)


# ============================================================
# 2. 4D hyperchaotic Rossler
# ============================================================

ROSSLER4_PARAMS = dict(
    a=0.25,
    k=3.0,     # offset in dz
    e=0.5,     # coefficient of -z in dw
    g=0.05,    # coefficient of +w in dw
)

ROSSLER4_X0 = np.array([-10.0, -6.0, 0.0, 10.0])
ROSSLER4_ORDER = np.array([0.98, 0.98, 0.98, 0.98])


def rossler4_rhs(x, p=ROSSLER4_PARAMS):
    x1, x2, x3, x4 = x
    return np.array([
        -(x2 + x3),
        x1 + p["a"] * x2 + x4,
        p["k"] + x1 * x3,
        -p["e"] * x3 + p["g"] * x4,
    ], dtype=float)


def rossler4_jac(x, p=ROSSLER4_PARAMS):
    x1, x2, x3, x4 = x
    return np.array([
        [0.0, -1.0, -1.0, 0.0],
        [1.0, p["a"], 0.0, 1.0],
        [x3, 0.0, x1, 0.0],
        [0.0, 0.0, -p["e"], p["g"]],
    ], dtype=float)


# ============================================================
# 3. 4D hyperchaotic Chen
# ============================================================

CHEN4_PARAMS = dict(
    a=35.0,
    b=7.0,
    c=12.0,
    d=3.0,
    r=0.5,
)

CHEN4_X0 = np.array([1.0, 1.0, 1.0, 1.0])
CHEN4_ORDER = np.array([0.98, 0.98, 0.98, 0.98])


def chen4_rhs(x, p=CHEN4_PARAMS):
    x1, x2, x3, x4 = x
    return np.array([
        p["a"] * (x2 - x1) + x4,
        p["b"] * x1 - x1 * x3 + p["c"] * x2,
        x1 * x2 - p["d"] * x3,
        x2 * x3 + p["r"] * x4,
    ], dtype=float)


def chen4_jac(x, p=CHEN4_PARAMS):
    x1, x2, x3, x4 = x
    return np.array([
        [-p["a"], p["a"], 0.0, 1.0],
        [p["b"] - x3, p["c"], -x1, 0.0],
        [x2, x1, -p["d"], 0.0],
        [0.0, x3, x2, p["r"]],
    ], dtype=float)


# ============================================================
# Unified three-layer configuration
# ============================================================

CHAOTIC_LAYERS = {
    "lorenz4": {
        "params": LORENZ4_PARAMS,
        "x0": LORENZ4_X0,
        "order": LORENZ4_ORDER,
        "rhs": lorenz4_rhs,
        "jac": lorenz4_jac,
    },
    "rossler4": {
        "params": ROSSLER4_PARAMS,
        "x0": ROSSLER4_X0,
        "order": ROSSLER4_ORDER,
        "rhs": rossler4_rhs,
        "jac": rossler4_jac,
    },
    "chen4": {
        "params": CHEN4_PARAMS,
        "x0": CHEN4_X0,
        "order": CHEN4_ORDER,
        "rhs": chen4_rhs,
        "jac": chen4_jac,
    },
}