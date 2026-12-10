import math
import numpy as np
import matplotlib.pyplot as plt

def hyperchaotic_rossler(state, a=0.25):
    """Right-hand side of the 4D hyperchaotic Rössler system."""
    x, y, z, w = state
    dx = -(y + z)
    dy = x + a * y + w
    dz = 3.0 + x * z
    dw = -0.5 * z + 0.05 * w
    return np.array([dx, dy, dz, dw], dtype=float)


def hyperchaotic_rossler_jac(state, a=0.25):
    """Jacobian matrix of the 4D hyperchaotic Rössler system."""
    x, y, z, w = state
    return np.array([
        [0.0, -1.0, -1.0, 0.0 ],
        [1.0,  a,    0.0, 1.0 ],
        [z,    0.0,  x,   0.0 ],
        [0.0,  0.0, -0.5, 0.05]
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



# Simulation parameters
alpha = 0.98
T = 400.0          # Total simulation time
h = 0.01         # Step size (N = 10,000 steps)
y0 =[-10.0, -6.0, 0.0, 10.0]
params = (0.25,)

# Compute numerical solution
t, Y = solve_fractional_abm(hyperchaotic_rossler, y0, alpha, T, h, params)
x, y, z, w = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].plot(x, z, lw=0.6)
axes[0, 0].set_title(f"Phase Projection x-z (α = {alpha})")
axes[0, 0].set_xlabel("x")
axes[0, 0].set_ylabel("z")

axes[0, 1].plot(x, w, lw=0.6, color="tab:red")
axes[0, 1].set_title(f"Phase Projection x-w (α = {alpha})")
axes[0, 1].set_xlabel("x")
axes[0, 1].set_ylabel("w")

axes[1, 0].plot(y, w, lw=0.6, color="tab:green")
axes[1, 0].set_title(f"Phase Projection y-w (α = {alpha})")
axes[1, 0].set_xlabel("y")
axes[1, 0].set_ylabel("w")

axes[1, 1].plot(t[:4000], x[:4000], lw=0.8, label="x(t)")
axes[1, 1].plot(t[:4000], w[:4000], lw=0.8, label="w(t)", alpha=0.8)
axes[1, 1].set_title("Time Series x(t) and w(t) (t ∈ [0, 20])")
axes[1, 1].set_xlabel("Time t")
axes[1, 1].legend()

plt.tight_layout()
plt.show()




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
    hyperchaotic_rossler,
    hyperchaotic_rossler_jac,
    y0=[-10.0, -6.0, 0.0, 10.0],
    alpha=0.98,
    T=300.0,
    h=0.01,
    params = (0.25,),
    norm_steps=5
)

print("Konvergierte Lyapunov-Exponenten:", np.round(final_le, 4))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

# Oberer Plot: Zoom auf lambda_1, lambda_2, lambda_3
for i in range(3):
    ax1.plot(t_le, le_hist[:, i], lw=1.4, label=rf"$\lambda_{i+1} = {final_le[i]:.4f}$")
ax1.axhline(0.0, color="black", ls="--", lw=0.9)
ax1.set_ylim(-0.05, 0.25)
ax1.set_ylabel("Lyapunov Exponents")
ax1.set_title(r"Convergence of the Lyapunov Spectrum ($\alpha = 0.98$, $a = 0.25$)")
ax1.legend(loc="upper right")
ax1.grid(alpha=0.3)

# Unterer Plot: Dissipativer Exponent lambda_4
ax2.plot(t_le, le_hist[:, 3], color="tab:red", lw=1.4, label=rf"$\lambda_4 = {final_le[3]:.4f}$")
ax2.set_xlabel("Time t")
ax2.set_ylabel(r"$\lambda_4$")
ax2.legend(loc="lower right")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()


def plot_bifurcation_a(a_values, alpha=0.98, T=150.0, h=0.01, transient_ratio=0.5):
    """Bifurcation diagram over parameter a for the 4D hyperchaotic Rössler system."""
    a_plot = []
    z_peaks = []
    cut_idx = int((T / h) * transient_ratio)

    for a_val in a_values:
        _, Y_sol = solve_fractional_abm(
            hyperchaotic_rossler,
            y0=[-10.0, -6.0, 0.0, 10.0],
            alpha=alpha,
            T=T,
            h=h,
            params=(a_val,)  # <-- Hier die Schleifenvariable a_val übergeben!
        )
        if not np.all(np.isfinite(Y_sol)):
            continue

        z_steady = Y_sol[cut_idx:, 2]
        peak_mask = (z_steady[1:-1] > z_steady[:-2]) & (z_steady[1:-1] > z_steady[2:])
        peaks = z_steady[1:-1][peak_mask]

        a_plot.extend([a_val] * len(peaks))
        z_peaks.extend(peaks)

    plt.figure(figsize=(9, 4.5))
    plt.scatter(a_plot, z_peaks, s=1.2, color="navy", alpha=0.7)
    plt.title(rf"Bifurcation Diagram over Parameter $a$ ($\alpha = {alpha}$)")
    plt.xlabel("Parameter a")
    plt.ylabel(r"Local Maxima $z_{\max}$")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# Parameter-Sweep um den Arbeitspunkt a = 0.25
a_grid = np.linspace(0.215, 0.30, 120)
plot_bifurcation_a(a_grid, alpha=0.98)

