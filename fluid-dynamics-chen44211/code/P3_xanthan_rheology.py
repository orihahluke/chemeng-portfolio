"""
Problem 3: Flow of a Non-Newtonian Fluid Through a Pipe
CHEN44211 Process Fluid Dynamics Coursework

Characterises an aqueous xanthan gum solution (1 g/L xanthan gum, 0 mol/L NaCl)
using experimental data from Mrokowska & Krzton-Maziopa (2022) and solves
steady, incompressible, fully developed laminar pipe flow. Covers:
  (a) Fitting power-law and Carreau viscosity models in log10(mu) space
  (b) Radial profiles of shear stress, shear rate, viscosity, and velocity
  (c) Volumetric flow rate integration and independent verification checks
  (d) Pressure drop sweep (5 to 100 kPa) and quantitative model comparison
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, brentq
from scipy.integrate import cumulative_trapezoid, simpson


# ---------------------------------------------------------------------------
# Paths and experimental rheology dataset
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "xanthan_rheology.csv"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Row 1 of the Mendeley CSV contains placeholder headers (Var1..Var4)
df = pd.read_csv(DATA_PATH, skiprows=1)
gdot_data = df["shear rate [1/s]"].to_numpy(dtype=float)
mu_data = df["viscosity [Pa s]"].to_numpy(dtype=float)

order = np.argsort(gdot_data)
gdot_data, mu_data = gdot_data[order], mu_data[order]
log_mu = np.log10(mu_data)
print(f"Loaded {len(gdot_data)} points: gamma_dot in [{gdot_data.min():.3g}, {gdot_data.max():.3g}] s^-1, "
      f"mu in [{mu_data.min():.3g}, {mu_data.max():.3g}] Pa.s")


# ---------------------------------------------------------------------------
# Part (a): Power-law and Carreau rheological fits
# ---------------------------------------------------------------------------
def mu_power_law(gdot, K, n):
    """Power-law apparent viscosity: mu = K * gamma_dot^(n - 1)."""
    return K * (gdot ** (n - 1.0))


def mu_carreau(gdot, mu_0, mu_inf, lam, n):
    """Carreau apparent viscosity with low- and high-shear limits mu_0, mu_inf."""
    return mu_inf + (mu_0 - mu_inf) * (1.0 + (lam * gdot)**2) ** ((n - 1.0) / 2.0)


# Fit power-law model in log10(mu) space
popt_pl, _ = curve_fit(
    lambda g, K, n: np.log10(mu_power_law(g, K, n)),
    gdot_data, log_mu, p0=[0.5, 0.4], bounds=([0.0, 0.0], [np.inf, 1.0]),
)
K_fit, n_pl = popt_pl

# Reparameterise Carreau with dmu = mu_0 - mu_inf >= 0 to guarantee mu_0 >= mu_inf
def log_carreau_param(g, dmu, mu_inf, lam, n):
    return np.log10(mu_carreau(g, mu_inf + dmu, mu_inf, lam, n))


p0_car = [mu_data.max() - mu_data.min(), min(mu_data.min(), 1e-3), 1.0, n_pl]
popt_car_raw, _ = curve_fit(
    log_carreau_param, gdot_data, log_mu,
    p0=p0_car, bounds=([0.0, 0.0, 0.0, 0.0], [np.inf, np.inf, np.inf, 1.0]),
    maxfev=30000,
)
mu0_fit = popt_car_raw[0] + popt_car_raw[1]
muinf_fit, lam_fit, n_car = popt_car_raw[1], popt_car_raw[2], popt_car_raw[3]
popt_car = (mu0_fit, muinf_fit, lam_fit, n_car)

print(f"Power-law: K = {K_fit:.5g} Pa.s^n, n = {n_pl:.5f}")
print(f"Carreau:   mu_0 = {mu0_fit:.5g} Pa.s, mu_inf = {muinf_fit:.5g} Pa.s, "
      f"lambda = {lam_fit:.5g} s, n = {n_car:.5f}")

# Quantitative accuracy metrics across all 357 data points
print(f"\n{'Model':<12} {'MAPE (%)':>10} {'Max APE (%)':>12} {'log10 RMSE':>12} {'R2 (log)':>10}")
for name, pred in [("Power-law", mu_power_law(gdot_data, *popt_pl)),
                   ("Carreau",   mu_carreau(gdot_data, *popt_car))]:
    rel = 100.0 * (pred - mu_data) / mu_data
    mape = np.mean(np.abs(rel))
    max_ape = np.max(np.abs(rel))
    lrmse = np.sqrt(np.mean((np.log10(pred) - log_mu)**2))
    r2 = 1.0 - np.sum((np.log10(pred) - log_mu)**2) / np.sum((log_mu - np.mean(log_mu))**2)
    print(f"{name:<12} {mape:10.3f} {max_ape:12.3f} {lrmse:12.5f} {r2:10.6f}")

# Rheological fit and relative residual plot
gdot_plot = np.logspace(np.log10(gdot_data.min()) - 0.5, np.log10(gdot_data.max()) + 0.5, 400)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax1.loglog(gdot_data, mu_data, "o", ms=4, label="Mrokowska & Krzto\u0144-Maziopa (2022)")
ax1.loglog(gdot_plot, mu_power_law(gdot_plot, *popt_pl), "--", lw=1.6,
           label="Power-law fit", color="tab:orange")
ax1.loglog(gdot_plot, mu_carreau(gdot_plot, *popt_car), "-", lw=1.8,
           label="Carreau fit", color="tab:green")
ax1.set_xlabel(r"Shear rate, $\dot{\gamma}\ (\mathrm{s^{-1}})$")
ax1.set_ylabel(r"Apparent viscosity, $\mu\ (\mathrm{Pa\,s})$")
ax1.grid(True, which="both", ls=":", alpha=0.4)
ax1.legend(fontsize=8)

for name, pred, sty, col in [("Power-law", mu_power_law(gdot_data, *popt_pl), "--", "tab:orange"),
                             ("Carreau",   mu_carreau(gdot_data, *popt_car),  "-",  "tab:green")]:
    ax2.plot(gdot_data, 100.0 * (pred - mu_data) / mu_data, "o" + sty,
             color=col, ms=3, lw=1.3, label=name)
ax2.axhline(0.0, color="k", ls=":", lw=1.0)
ax2.set_xscale("log")
ax2.set_xlabel(r"Shear rate, $\dot{\gamma}\ (\mathrm{s^{-1}})$")
ax2.set_ylabel(r"Relative error, $100(\mu_{\mathrm{model}}-\mu_{\mathrm{data}})/\mu_{\mathrm{data}}$ (%)")
ax2.grid(True, which="both", ls=":", alpha=0.4)
ax2.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "p3a_rheology_fit.png", dpi=300)
plt.close(fig)


# ---------------------------------------------------------------------------
# Part (b): Base-case radial pipe profiles (R = 5 mm, L = 1 m, dp = 50 kPa)
# ---------------------------------------------------------------------------
R_pipe = 5.0e-3   # Pipe radius (m)
L_pipe = 1.0      # Pipe length (m)
dp_base = 50.0e3  # Base pressure drop (Pa)


def solve_gamma_dot_carreau(tau_val, params=popt_car):
    """Find the unique root of mu_carreau(gdot) * gdot = tau_val for tau_val >= 0."""
    if tau_val <= 0.0:
        return 0.0
    mu0, muinf, lam, n = params

    def residual(g):
        return mu_carreau(g, mu0, muinf, lam, n) * g - tau_val

    # Since mu_carreau(g) >= muinf, tau / muinf is a guaranteed upper search bound
    if muinf > 0.0:
        g_hi = tau_val / muinf
    else:
        g_hi = max(1.0, (tau_val / K_fit) ** (1.0 / n_pl))
        while residual(g_hi) < 0.0:
            g_hi *= 2.0
    return brentq(residual, 0.0, g_hi, xtol=1e-12, rtol=1e-12)


def solve_pipe_flow(dp, R=R_pipe, L=L_pipe, N=1001):
    """Compute radial profiles tau, gamma_dot, mu, V and flow rate Q for both models."""
    r = np.linspace(0.0, R, N)
    tau = (dp / (2.0 * L)) * r  # Momentum balance: linear shear stress magnitude

    # 1. Local shear rate profiles (symmetry gdot(0) = 0 satisfied at r = 0)
    gdot_pl = (tau / K_fit) ** (1.0 / n_pl)
    gdot_car = np.array([solve_gamma_dot_carreau(t) for t in tau])

    # 2. Apparent viscosity profiles (skip r = 0 for power-law where 0^(n-1) diverges)
    mu_pl = np.empty_like(r)
    mu_pl[0] = np.nan
    mu_pl[1:] = mu_power_law(gdot_pl[1:], *popt_pl)
    mu_car = mu_carreau(gdot_car, *popt_car)

    # 3. Velocity profiles integrated inward from wall u = R - r (no-slip V(R) = 0)
    u = R - r[::-1]
    V_pl = cumulative_trapezoid(gdot_pl[::-1], u, initial=0.0)[::-1]
    V_car = cumulative_trapezoid(gdot_car[::-1], u, initial=0.0)[::-1]

    # 4. Volumetric flow rates via Q = 2*pi * int_0^R V(r) * r dr
    Q_pl = simpson(2.0 * np.pi * V_pl * r, x=r)
    Q_car = simpson(2.0 * np.pi * V_car * r, x=r)

    return {
        "r": r, "tau": tau,
        "gdot_pl": gdot_pl, "gdot_car": gdot_car,
        "mu_pl": mu_pl,     "mu_car": mu_car,
        "V_pl": V_pl,       "V_car": V_car,
        "Q_pl": Q_pl,       "Q_car": Q_car,
    }


base = solve_pipe_flow(dp_base, N=1001)
r = base["r"]

# Verification 1: Numerical vs exact analytical power-law velocity profile
V_pl_exact = (n_pl / (n_pl + 1.0)) * (dp_base / (2.0 * K_fit * L_pipe)) ** (1.0 / n_pl) * (
    R_pipe ** ((n_pl + 1.0) / n_pl) - r ** ((n_pl + 1.0) / n_pl)
)
max_V_err = 100.0 * np.max(np.abs(base["V_pl"] - V_pl_exact)) / V_pl_exact[0]
print(f"\nPower-law V(r) numerical vs exact max rel error: {max_V_err:.2e} %")

# Verification 2: Radial grid convergence for Carreau
for N_test in [501, 1001, 2001]:
    res_test = solve_pipe_flow(dp_base, N=N_test)
    print(f"N = {N_test:4d} | Carreau V_max = {res_test['V_car'][0]:.6f} m/s | "
          f"Q = {res_test['Q_car']:.6e} m^3/s")

# Four-panel radial profile comparison figure
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
r_norm = r / R_pipe

axes[0, 0].plot(r_norm, base["tau"], "k-", lw=1.8, label="Both models (momentum balance)")
axes[0, 0].set_ylabel(r"Shear stress, $\tau\ (\mathrm{Pa})$")

axes[0, 1].plot(r_norm, base["gdot_pl"], "--", lw=1.6, label="Power-law")
axes[0, 1].plot(r_norm, base["gdot_car"], "-", lw=1.8, label="Carreau")
axes[0, 1].set_ylabel(r"Shear rate, $\dot{\gamma}\ (\mathrm{s^{-1}})$")

axes[1, 0].semilogy(r_norm[1:], base["mu_pl"][1:], "--", lw=1.6, label="Power-law")
axes[1, 0].semilogy(r_norm, base["mu_car"], "-", lw=1.8, label="Carreau")
axes[1, 0].set_ylabel(r"Apparent viscosity, $\mu\ (\mathrm{Pa\,s})$")
axes[1, 0].set_xlabel(r"Dimensionless radius, $r / R$")

axes[1, 1].plot(r_norm, base["V_pl"], "--", lw=1.6, label="Power-law")
axes[1, 1].plot(r_norm, base["V_car"], "-", lw=1.8, label="Carreau")
axes[1, 1].set_ylabel(r"Axial velocity, $V\ (\mathrm{m\,s^{-1}})$")
axes[1, 1].set_xlabel(r"Dimensionless radius, $r / R$")

for ax in axes.flat:
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "p3b_pipe_profiles.png", dpi=300)
plt.close(fig)


# ---------------------------------------------------------------------------
# Part (c): Volumetric flow rate, independent checks, and laminar check
# ---------------------------------------------------------------------------
Q_pl_num = base["Q_pl"]
Q_car_num = base["Q_car"]

# Analytical power-law Q and integration-by-parts Carreau Q check
Q_pl_exact = (np.pi * n_pl / (3.0 * n_pl + 1.0)) * (dp_base / (2.0 * K_fit * L_pipe)) ** (1.0 / n_pl) * (
    R_pipe ** ((3.0 * n_pl + 1.0) / n_pl)
)
Q_car_ibp = simpson(np.pi * (r**2) * base["gdot_car"], x=r)

rel_Q_diff = 100.0 * (Q_pl_num - Q_car_num) / Q_car_num
print(f"\nPower-law Q = {Q_pl_num:.6e} m^3/s ({Q_pl_num*6e4:.3f} L/min) | "
      f"exact err = {100*abs(Q_pl_num - Q_pl_exact)/Q_pl_exact:.2e}%")
print(f"Carreau   Q = {Q_car_num:.6e} m^3/s ({Q_car_num*6e4:.3f} L/min) | "
      f"IBP check = {100*abs(Q_car_num - Q_car_ibp)/Q_car_ibp:.2e}%")
print(f"Model diff  = {rel_Q_diff:+.2f}% (PL relative to Carreau)")
print(f"Wall shear rates: PL = {base['gdot_pl'][-1]:.1f} s^-1, "
      f"Carreau = {base['gdot_car'][-1]:.1f} s^-1 (data max = {gdot_data.max():.1f} s^-1)")

# Laminar-assumption check using dilute aqueous density (rho ~ 998.2 kg m^-3)
V_avg_car = Q_car_num / (np.pi * R_pipe**2)
Re_wall_car = 998.2 * V_avg_car * (2.0 * R_pipe) / base["mu_car"][-1]
print(f"Carreau mean velocity = {V_avg_car:.3f} m/s | wall-viscosity Re ~ {Re_wall_car:.0f}")


# ---------------------------------------------------------------------------
# Part (d): Pressure-drop sweep (5 kPa <= dp <= 100 kPa)
# ---------------------------------------------------------------------------
dp_sweep = np.linspace(5.0e3, 100.0e3, 40)
Q_pl_sweep, Q_car_sweep, gdot_w_car_sweep = [], [], []

for dp in dp_sweep:
    out = solve_pipe_flow(dp, N=1001)
    Q_pl_sweep.append(out["Q_pl"])
    Q_car_sweep.append(out["Q_car"])
    gdot_w_car_sweep.append(out["gdot_car"][-1])

Q_pl_sweep = np.array(Q_pl_sweep)
Q_car_sweep = np.array(Q_car_sweep)
gdot_w_car_sweep = np.array(gdot_w_car_sweep)
eps_Q_sweep = 100.0 * (Q_pl_sweep - Q_car_sweep) / Q_car_sweep

idx_max = np.argmax(np.abs(eps_Q_sweep))
print(f"\nMax |eps_Q| = {abs(eps_Q_sweep[idx_max]):.2f}% at dp = {dp_sweep[idx_max]/1e3:.1f} kPa "
      f"(Carreau gamma_dot_w = {gdot_w_car_sweep[idx_max]:.1f} s^-1)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax1.plot(dp_sweep / 1e3, Q_pl_sweep * 6e4, "--", lw=1.6, label="Power-law")
ax1.plot(dp_sweep / 1e3, Q_car_sweep * 6e4, "-", lw=1.8, label="Carreau")
ax1.set_xlabel(r"Pressure drop, $\Delta p\ (\mathrm{kPa})$")
ax1.set_ylabel(r"Volumetric flow rate, $Q\ (\mathrm{L\,min^{-1}})$")
ax1.grid(True, ls=":", alpha=0.4)
ax1.legend(fontsize=8.5)

ax2.plot(dp_sweep / 1e3, np.abs(eps_Q_sweep), lw=1.8, color="tab:red")
ax2.set_xlabel(r"Pressure drop, $\Delta p\ (\mathrm{kPa})$")
ax2.set_ylabel(r"$|Q_{\mathrm{PL}} - Q_{\mathrm{Carreau}}| / Q_{\mathrm{Carreau}}$ (%)")
ax2.grid(True, ls=":", alpha=0.4)

ax2_top = ax2.twiny()
ax2_top.set_xlim(ax2.get_xlim())
tick_idx = [0, len(dp_sweep) // 3, 2 * len(dp_sweep) // 3, -1]
ax2_top.set_xticks(dp_sweep[tick_idx] / 1e3)
ax2_top.set_xticklabels([f"{gdot_w_car_sweep[i]:.0f}" for i in tick_idx])
ax2_top.set_xlabel(r"Carreau wall shear rate, $\dot{\gamma}_w\ (\mathrm{s^{-1}})$")

fig.tight_layout()
fig.savefig(FIG_DIR / "p3d_q_vs_dp.png", dpi=300)
plt.close(fig)
