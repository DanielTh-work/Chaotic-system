import math
import numpy as np
import matplotlib.pyplot as plt

def hyperchaotic_lorenz(state, a=10.0, b=8.0/3.0, c=28.0, r=-1.0):
    x, y, z, w = state
    dx = a * (y - x) + w
    dy = c * x - y - x * z
    dz = x * y - b * z
    dw = -y * z + r * w
    return np.array([dx, dy, dz, dw], dtype=float)

def hyperchaotic_lorenz_jac(state, a=10.0, b=8.0/3.0, c=28.0, r=-1.0):
    x, y, z, w = state
    return np.array([
        [-a,     a,   0.0, 1.0],
        [c - z, -1.0, -x,  0.0],
        [y,      x,   -b,  0.0],
        [0.0,   -z,   -y,  r  ]
    ], dtype=float)

def solve_fractional_abm(f, y0, alpha, T, h, params=()):
    N = int(round(T / h))
    t = np.linspace(0.0, N * h, N + 1)
    y0 = np.asarray(y0, dtype=float)
    dim = len(y0)
    Y = np.zeros((N + 1, dim), dtype=float)
    F = np.zeros((N + 1, dim), dtype=float)
    Y[0] = y0
    F[0] = f(y0, *params)

    pref_pred = (h ** alpha) / math.gamma(alpha + 1.0)
    pref_corr = (h ** alpha) / math.gamma(alpha + 2.0)

    # Precompute power terms
    k = np.arange(N + 1, dtype=float)
    k_alpha = k ** alpha
    k_alpha1 = k ** (alpha + 1.0)

    for n in range(1, N + 1):
        # Predictor weights b_{j, n} for j = 0 .. n-1
        idx = np.arange(n)
        b_weights = k_alpha[n - idx] - k_alpha[n - idx - 1]
        y_pred = Y[0] + pref_pred * (b_weights @ F[:n])
        f_pred = f(y_pred, *params)

        # Corrector weights a_{j, n}
        a0 = ((n - 1.0) ** (alpha + 1.0)) - (n - 1.0 - alpha) * (n ** alpha)
        if n > 1:
            j = np.arange(1, n)
            aj = k_alpha1[n - j + 1] + k_alpha1[n - j - 1] - 2.0 * k_alpha1[n - j]
            corr_sum = a0 * F[0] + (aj @ F[1:n])
        else:
            corr_sum = a0 * F[0]

        Y[n] = Y[0] + pref_corr * (f_pred + corr_sum)
        F[n] = f(Y[n], *params)

    return t, Y

def compute_lyapunov_spectrum(f, jac, y0, alpha, T, h, params=(), norm_steps=10, transient_frac=0.2):
    """
    Berechnet das gesamte Lyapunov-Spektrum (lambda_1 ... lambda_n)
    mittels Benettin-Wolf-Algorithmus und QR-Zerlegung.
    """
    dim = len(y0)
    N = int(round(T / h))
    n_blocks = N // norm_steps
    h_block = norm_steps * h
    transient_blocks = int(n_blocks * transient_frac)

    x = np.asarray(y0, dtype=float)
    Q = np.eye(dim)
    lyap_sum = np.zeros(dim)
    t_accum = 0.0
    t_hist, le_hist = [], []

    def extended_rhs(ext_state, *p):
        st = ext_state[:dim]
        phi = ext_state[dim:].reshape((dim, dim))
        dx = f(st, *p)
        dphi = jac(st, *p) @ phi
        return np.concatenate([dx, dphi.ravel()])

    for blk in range(n_blocks):
        ext0 = np.concatenate([x, Q.ravel()])
        _, Y_blk = solve_fractional_abm(extended_rhs, ext0, alpha, h_block, h, params)

        ext_end = Y_blk[-1]
        x = ext_end[:dim]
        Phi = ext_end[dim:].reshape((dim, dim))

        # QR-Zerlegung zur Re-Orthonormalisierung der Tangentialvektoren
        Q, R = np.linalg.qr(Phi)
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        Q = Q * signs
        R_diag = np.abs(np.diag(R))

        if blk >= transient_blocks:
            lyap_sum += np.log(R_diag)
            t_accum += h_block
            t_hist.append((blk + 1) * h_block)
            le_hist.append(lyap_sum / t_accum)

    return np.array(t_hist), np.array(le_hist), lyap_sum / t_accum


# --- Berechnung & Plot des Lyapunov-Spektrums ---
t_le, le_hist, final_le = compute_lyapunov_spectrum(
    hyperchaotic_lorenz,
    hyperchaotic_lorenz_jac,
    y0=[1.0, 1.0, 1.0, 1.0],
    alpha=0.98,
    T=100.0,
    h=0.005,
    params=(10.0, 8.0/3.0, 28.0, -1.0),
    norm_steps=10
)

print("Konvergierte Lyapunov-Exponenten:", np.round(final_le, 4))

plt.figure(figsize=(9, 4.5))
for i in range(le_hist.shape[1]):
    plt.plot(t_le, le_hist[:, i], lw=1.4, label=rf"$\lambda_{i+1} = {final_le[i]:.4f}$")
plt.axhline(0.0, color="black", ls="--", lw=0.9)
plt.title(r"Convergence of the Lyapunov Spectrum ($\alpha = 0.98$, $r = -1.0$)")
plt.xlabel("Time t")
plt.ylabel("Lyapunov Exponents")
plt.legend(loc="right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


def plot_bifurcation_r(r_values, alpha=0.98, T=40.0, h=0.01, transient_ratio=0.5):
    """Erstellt ein Bifurkationsdiagramm über dem Parameter r anhand lokaler Maxima von z(t)."""
    r_plot = []
    z_peaks = []
    cut_idx = int((T / h) * transient_ratio)

    for r_val in r_values:
        _, Y_sol = solve_fractional_abm(
            hyperchaotic_lorenz,
            y0=[1.0, 1.0, 1.0, 1.0],
            alpha=alpha,
            T=T,
            h=h,
            params=(10.0, 8.0/3.0, 28.0, r_val)
        )
        z_steady = Y_sol[cut_idx:, 2]

        # Lokale Maxima (Poincaré-Schnitt dz/dt = 0, d2z/dt2 < 0)
        peak_mask = (z_steady[1:-1] > z_steady[:-2]) & (z_steady[1:-1] > z_steady[2:])
        peaks = z_steady[1:-1][peak_mask]

        r_plot.extend([r_val] * len(peaks))
        z_peaks.extend(peaks)

    plt.figure(figsize=(9, 4.5))
    plt.scatter(r_plot, z_peaks, s=0.6, color="navy", alpha=0.6)
    plt.title(rf"Bifurcation Diagram over Parameter $r$ ($\alpha = {alpha}$)")
    plt.xlabel("Parameter r")
    plt.ylabel(r"Local Maxima $z_{\max}$")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# Parameter-Sweep (ca. 150-200 Punkte ergeben ein dichtes Diagramm)
r_grid = np.linspace(-2.5, -0.1, 180)
plot_bifurcation_r(r_grid, alpha=0.98)
