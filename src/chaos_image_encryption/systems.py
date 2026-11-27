"""Published chaotic-system vector fields and parameter sets."""
import numpy as np

# 5D FOMHS, Scientific Reports (2026), Eq. (1), p. 6.
FOMHS5_PARAMS = dict(a=25.0, b=2.0, c=10.0, d=4.0, k=10.0, m=0.1, n=0.01)
FOMHS5_X0 = np.array([1., 1., 2., 1., 1.])
FOMHS5_ORDER = np.array([0.7]*5)

def fomhs5_rhs(x, p=FOMHS5_PARAMS):
    X, Y, Z, W, U = x
    return np.array([
        p["a"]*(W-X),
        -W,
        X*W-p["b"]*Z,
        -X*Z+p["c"]*W+p["d"]*Y,
        -W+p["k"]*X*(p["m"]+3*p["n"]*U*U),
    ], dtype=float)

# 8D FO Chen system, Scientific Reports (2026), Eq. (3), p. 7.
CHEN8_PARAMS = np.array([9., 0.04, 1.5, 1.4, 38., -15.2, -0.2])
CHEN8_X0 = np.array([0., 1., 0., 1., 1., 1., 1., 1.])
CHEN8_ORDER = np.array([0.99]*8)

def chen8_rhs(x, r=CHEN8_PARAMS):
    x1,x2,x3,x4,x5,x6,x7,x8=x
    r1,r2,r3,r4,r5,r6,r7=r
    return np.array([
        r1*(x2-x1)+x4,
        r2*x1-x1*x3+x4,
        x1*x2-x3-x4+x7,
        -r3*(x1+x2)+x5,
        -x2-r4*x4+x6,
        -r5*(x1+x5)+r4*x7,
        -r6*(x1+x6-x8),
        -r7*x7,
    ], dtype=float)

# 10D FO Chen system, Sarfraz et al. (2025), Eq. (1)/(2);
# same vector field is reproduced as Eq. (5) in Scientific Reports (2026).
CHEN10_PARAMS = np.array([-1.4, 7., -9., 32., 2., 19., 91., 2., 8.])
CHEN10_X0 = np.array([-1., 0., 1., 4., 1., 5., 1., 1., 1., -1.])
CHEN10_ORDER = np.array([0.81, 0.88, 0.98, 0.95, 0.98, 0.99, 0.99, 0.99, 0.99, 0.68])

def chen10_rhs(x, s=CHEN10_PARAMS):
    x1,x2,x3,x4,x5,x6,x7,x8,x9,x10=x
    s1,s2,s3,s4,s5,s6,s7,s8,s9=s
    return np.array([
        s1*(x2-x1)+x4,
        s2*x1-x1*x3+x4,
        x1*x2-x3-x4+x7,
        s3*(x1+x2)+x5,
        -x2-s4*x4+x6,
        -s5*(x1+x5)+s4*x7,
        -s6*(x1+x6-x8),
        -s7*x10,
        s8*(x2-x1)+x4-x5-x6,
        s9*x1-x2-x1*x3,
    ], dtype=float)
