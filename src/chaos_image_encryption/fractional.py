"""Explicit Grünwald–Letnikov recurrence used by Sarfraz et al. (2025).

For component i:
x_i[k+1] = F_i(x[k])*h**beta_i - sum_{nu=1}^{k+1} C_nu(beta_i)*x_i[k+1-nu]
C_0=1; C_nu=(1-(1+beta)/nu)*C_(nu-1).

This direct full-history implementation is transparent but O(N^2).
"""
import numpy as np

class DivergenceError(RuntimeError):
    pass

def gl_coefficients(order, n_steps):
    if not 0.0 < float(order) <= 1.0:
        raise ValueError("Each fractional order must be in (0, 1].")
    c=np.empty(n_steps+1, dtype=np.float64)
    c[0]=1.0
    for nu in range(1,n_steps+1):
        c[nu]=(1.0-(1.0+order)/nu)*c[nu-1]
    return c

def solve_gl(rhs, x0, orders, h=0.001, n_steps=1000, max_abs=1e100,
             check_finite=True, progress_every=0):
    """Return shape (n_steps+1, dimension), including the initial state."""
    x0=np.asarray(x0,dtype=np.float64)
    orders=np.asarray(orders,dtype=np.float64)
    if x0.ndim!=1 or orders.shape!=x0.shape:
        raise ValueError("x0 and orders must be 1D arrays of equal length")
    if h<=0 or n_steps<1: raise ValueError("h and n_steps must be positive")
    dim=x0.size
    coeff=[gl_coefficients(b,n_steps) for b in orders]
    hist=np.empty((n_steps+1,dim),dtype=np.float64)
    hist[0]=x0
    hpow=np.power(float(h),orders)
    for k in range(n_steps):
        f=np.asarray(rhs(hist[k]),dtype=np.float64)
        if f.shape!=(dim,): raise ValueError("rhs returned an unexpected shape")
        # nu=1..k+1 multiplies x[k], x[k-1], ..., x[0].
        for j in range(dim):
            memory=np.dot(coeff[j][1:k+2], hist[k::-1,j])
            hist[k+1,j]=f[j]*hpow[j]-memory
        if check_finite and (not np.all(np.isfinite(hist[k+1])) or
                             np.max(np.abs(hist[k+1]))>max_abs):
            raise DivergenceError(
                f"Numerical blow-up at step {k+1}, t={(k+1)*h:.8g}; "
                f"state={hist[k+1].tolist()}"
            )
        if progress_every and (k+1)%progress_every==0:
            print(f"{k+1}/{n_steps} steps; t={(k+1)*h:.6g}")
    return hist
