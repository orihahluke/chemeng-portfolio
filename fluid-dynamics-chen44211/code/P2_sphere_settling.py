"""
Problem 2: Motion of a Spherical Particle Through a Fluid
CHEN44211 Process Fluid Dynamics Coursework

Fits smooth sphere-drag models to Morrison reference data and simulates
vertical settling of a spherical particle in stationary water. Covers:
  (a) Fitting four drag models in log10(C_D) space and Stokes-limit verification
  (b) Transient ODE settling simulation for a 2.0 mm glass sphere in water (20.01 C)
  (c) Independent steady-state terminal velocity verification via Brent's method
  (d) Quantitative assessment of Stokes' law validity across particle diameters
  (e) Parametric study of particle diameter and density ratio on V_t and t_99
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, brentq
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Paths and reference drag data
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "sphere_drag_reference_data.csv"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
Re_data = df["Re"].to_numpy(dtype=float)
Cd_data = df["Cd"].to_numpy(dtype=float)
log_Cd = np.log10(Cd_data)
print(f"Loaded {len(Re_data)} points: Re in [{Re_data.min():.2g}, {Re_data.max():.2g}]")


# ---------------------------------------------------------------------------
# Part (a): Candidate drag models and parameter fitting
# ---------------------------------------------------------------------------
def cd_sn_ext(Re, a, b, c):
    """3-parameter extended Schiller-Naumann drag correlation."""
    return (24.0 / Re) * (1.0 + a * Re**b) + c


def cd_hl4(Re, a, b, c, d):
    """4-parameter Haider-Levenspiel-type drag correlation."""
    return (24.0 / Re) * (1.0 + a * Re**b) + c / (1.0 + d / Re)


def cd_hl5(Re, a, b, c, d, e):
    """5-parameter Haider-Levenspiel-type drag correlation."""
    return (24.0 / Re) * (1.0 + a * Re**b) + c / (1.0 + d / (Re**e))


def cd_cbl4(Re, a, b, c, d):
    """4-parameter Cheng / Brown-Lawler-type drag correlation (CBL4)."""
    return (24.0 / Re) * (1.0 + a * Re)**b + c / (1.0 + d / Re)


# Fit all candidates in log10(C_D) space to weight relative errors evenly
popt_sn, _ = curve_fit(
    lambda Re, a, b, c: np.log10(cd_sn_ext(Re, a, b, c)),
    Re_data, log_Cd, p0=[0.15, 0.687, 0.44], bounds=(0.0, np.inf),
)
popt_hl4, _ = curve_fit(
    lambda Re, a, b, c, d: np.log10(cd_hl4(Re, a, b, c, d)),
    Re_data, log_Cd, p0=[0.18, 0.65, 0.43, 6800.0], bounds=(0.0, np.inf),
)
popt_hl5, _ = curve_fit(
    lambda Re, a, b, c, d, e: np.log10(cd_hl5(Re, a, b, c, d, e)),
    Re_data, log_Cd, p0=[0.18, 0.65, 0.43, 6800.0, 1.0], bounds=(0.0, np.inf),
)
popt_cbl4, pcov_cbl4 = curve_fit(
    lambda Re, a, b, c, d: np.log10(cd_cbl4(Re, a, b, c, d)),
    Re_data, log_Cd, p0=[0.18, 0.65, 0.43, 6800.0], bounds=(0.0, np.inf),
    maxfev=20000,
)

# Report CBL4 parameters with 1-sigma standard errors from covariance matrix
perr_cbl4 = np.sqrt(np.diag(pcov_cbl4))
print("CBL4 parameters:")
for sym, val, err in zip(["a", "b", "c", "d"], popt_cbl4, perr_cbl4):
    print(f"  {sym} = {val:.6g} +/- {err:.2g}")


def drag_factor_phi(Re, params=popt_cbl4):
    """Dimensionless Stokes correction factor phi(Re) = Re * C_D / 24.
    Equals 1 exactly at Re = 0 so the ODE has no 0/0 singularity at V = 0."""
    a, b, c, d = params
    return (1.0 + a * Re)**b + (c * Re**2) / (24.0 * (Re + d))


# Quantitative accuracy table across all four models
models = {
    "Extended SN (3p)": cd_sn_ext(Re_data, *popt_sn),
    "HL4 (4p)":         cd_hl4(Re_data, *popt_hl4),
    "HL5 (5p)":         cd_hl5(Re_data, *popt_hl5),
    "CBL4 (4p)":        cd_cbl4(Re_data, *popt_cbl4),
}
print(f"\n{'Model':<18} {'MAPE (%)':>10} {'Max APE (%)':>12} {'at Re':>10} {'log10 RMSE':>12} {'R2 (log)':>10}")
for name, pred in models.items():
    rel_err = 100.0 * (pred - Cd_data) / Cd_data
    mape = np.mean(np.abs(rel_err))
    idx_max = np.argmax(np.abs(rel_err))
    max_ape = np.abs(rel_err[idx_max])
    log_rmse = np.sqrt(np.mean((np.log10(pred) - log_Cd)**2))
    r2_log = 1.0 - np.sum((np.log10(pred) - log_Cd)**2) / np.sum((log_Cd - np.mean(log_Cd))**2)
    print(f"{name:<18} {mape:10.3f} {max_ape:12.3f} {Re_data[idx_max]:10.2g} {log_rmse:12.5f} {r2_log:10.6f}")

# Low-Re Stokes limit verification
print("\nLow-Re Stokes limit check:")
for Re_val in [1e-1, 1e-2, 1e-4, 1e-6]:
    ratio = cd_cbl4(Re_val, *popt_cbl4) * Re_val / 24.0
    print(f"  Re = {Re_val:7.0e} | Re*Cd/24 = {ratio:.6f}")

# Figure 2a (left): C_D(Re) and phi(Re) across drag regimes
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(6.5, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
)
for ax in (ax1, ax2):
    ax.axvspan(1e-2, 1.0,  color="tab:blue",   alpha=0.08)
    ax.axvspan(1.0,  1e3,  color="tab:orange", alpha=0.08)
    ax.axvspan(1e3,  1e5,  color="tab:red",    alpha=0.08)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e5)
    ax.grid(True, which="major", ls="-", alpha=0.35)
    ax.grid(True, which="minor", ls=":", alpha=0.25)

ax1.plot(Re_data, Cd_data, marker="o", ms=4, ls="none", label="Reference data (Morrison)")
ax1.plot(Re_data, 24.0 / Re_data, "k--", lw=1.2, label=r"Stokes' law ($C_D = 24/Re$)")
ax1.plot(Re_data, cd_cbl4(Re_data, *popt_cbl4), color="tab:red", lw=1.8, label="Fitted CBL4 model")
ax1.text(0.1, 0.25, "Stokes /\nCreeping", fontsize=8.5, ha="center", va="bottom")
ax1.text(30, 50, "Intermediate /\nTransitional", fontsize=8.5, ha="center", va="center")
ax1.text(1e4, 15, "Newton /\nInertial", fontsize=8.5, ha="center", va="center")
ax1.set_ylim(0.10, 4000)
ax1.set_ylabel(r"$C_D$")
ax1.legend(loc="upper right", fontsize=8.5)

ax2.plot(Re_data, Re_data * Cd_data / 24.0, marker="o", ms=3.5, ls="none", label="Reference data")
ax2.plot(Re_data, drag_factor_phi(Re_data), color="tab:green", lw=1.8, label=r"Fitted CBL4 $\phi(Re)$")
ax2.axhline(1.0, color="k", ls="--", lw=1.0, label=r"Stokes limit ($\phi = 1$)")
ax2.set_ylim(0.5, 5000)
ax2.set_xlabel(r"$Re$")
ax2.set_ylabel(r"$\phi(Re) = \dfrac{Re\,C_D}{24}$")
ax2.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "p2a_drag_fit.png", dpi=300)
plt.close(fig)

# Figure 2a (right): Relative residuals and parity plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
for name, pred in models.items():
    ax1.plot(Re_data, 100.0 * (pred - Cd_data) / Cd_data, marker="o", ms=3, lw=1.3, label=name)
ax1.axhline(0.0, color="k", ls="--", lw=0.9)
ax1.set_xscale("log")
ax1.set_xlabel(r"$Re$")
ax1.set_ylabel(r"Relative error, $100(C_{D,\mathrm{model}} - C_{D,\mathrm{ref}})/C_{D,\mathrm{ref}}$ (%)")
ax1.set_title("Relative residuals across regimes")
ax1.grid(True, which="both", ls=":", alpha=0.4)
ax1.legend(fontsize=8.5)

ax2.loglog(Cd_data, models["CBL4 (4p)"], "o", ms=4, label="CBL4 (4p)")
lims = [0.3, 3000.0]
ax2.loglog(lims, lims, "k--", lw=1.0, label="Parity ($y = x$)")
ax2.set_xlim(lims)
ax2.set_ylim(lims)
ax2.set_xlabel(r"$C_{D,\mathrm{ref}}$")
ax2.set_ylabel(r"$C_{D,\mathrm{model}}$")
ax2.set_title("Parity plot")
ax2.grid(True, which="both", ls=":", alpha=0.4)
ax2.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "p2a_residuals_parity.png", dpi=300)
plt.close(fig)


# ---------------------------------------------------------------------------
# Part (b): Transient settling ODE for a 2.0 mm glass sphere in water
# ---------------------------------------------------------------------------
# Water properties at 20.01 C (293.16 K, 0.10132 MPa) from NIST WebBook
g = 9.81                      # Gravitational acceleration (m s^-2)
M_w = 18.01528                # Molar mass of water (g mol^-1)
rho_f = M_w * 55.409          # Density of water (kg m^-3)
mu = 1.0014e-3                # Dynamic viscosity of water (Pa s)
rho_p = 2500.0                # Soda-lime glass density (kg m^-3)
d_p = 2.0e-3                  # Sphere diameter (m)


def solve_settling_ode(d_p_val, rho_p_val, rho_f_val=rho_f, mu_val=mu, g_val=g,
                       stokes_only=False, t_end=None, events=None):
    """Integrate dV/dt = g' - (V / tau_p) * phi(Re(V)) from V(0) = 0 using RK45."""
    g_eff = (1.0 - rho_f_val / rho_p_val) * g_val
    tau_p = (rho_p_val * d_p_val**2) / (18.0 * mu_val)
    if t_end is None:
        t_end = 10.0 * tau_p  # Upper bound exceeding t_99 across all Re

    def dV_dt(t, y):
        V = y[0]
        if stokes_only:
            phi = 1.0
        else:
            Re = rho_f_val * abs(V) * d_p_val / mu_val
            phi = drag_factor_phi(Re)
        return [g_eff - (V / tau_p) * phi]

    return solve_ivp(
        dV_dt, (0.0, t_end), [0.0], method="RK45",
        rtol=1e-9, atol=1e-12, dense_output=True, events=events,
    )


sol_base = solve_settling_ode(d_p, rho_p, t_end=0.5)
t_grid = np.linspace(0.0, 0.25, 500)
V_grid = sol_base.sol(t_grid)[0]
Re_grid = rho_f * V_grid * d_p / mu

Vt_ode = sol_base.y[0, -1]
Re_t_ode = rho_f * Vt_ode * d_p / mu
print(f"\nTransient ODE: Vt = {Vt_ode:.6f} m/s, Re_t = {Re_t_ode:.2f}, "
      f"Cd(Re_t) = {24.0 * drag_factor_phi(Re_t_ode) / Re_t_ode:.4f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True)
ax1.plot(t_grid, V_grid, lw=1.8, label="Fitted drag model (CBL4)")
ax1.axhline(Vt_ode, color="k", ls="--", lw=1.0, label=rf"$V_t = {Vt_ode:.4f}\ \mathrm{{m\,s^{{-1}}}}$")
ax1.set_ylabel(r"Velocity, $V\ (\mathrm{m\,s^{-1}})$")
ax1.grid(True, ls=":", alpha=0.4)
ax1.legend(fontsize=8.5)

ax2.plot(t_grid, Re_grid, lw=1.8, color="tab:orange")
ax2.axhline(Re_t_ode, color="k", ls="--", lw=1.0, label=rf"$Re_t = {Re_t_ode:.1f}$")
ax2.set_xlabel(r"Time, $t\ (\mathrm{s})$")
ax2.set_ylabel(r"Reynolds number, $Re$")
ax2.grid(True, ls=":", alpha=0.4)
ax2.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "p2b_transient.png", dpi=300)
plt.close(fig)


# ---------------------------------------------------------------------------
# Part (c): Independent steady-state force-balance verification
# ---------------------------------------------------------------------------
def vt_stokes(d_p_val, rho_p_val, rho_f_val=rho_f, mu_val=mu, g_val=g):
    """Analytical Stokes terminal velocity (phi = 1)."""
    return (rho_p_val - rho_f_val) * g_val * d_p_val**2 / (18.0 * mu_val)


def vt_steady_state(d_p_val, rho_p_val, rho_f_val=rho_f, mu_val=mu, g_val=g):
    """Solve g' - (V / tau_p) * phi(Re(V)) = 0 using Brent's method on [0, Vt_Stokes]."""
    g_eff = (1.0 - rho_f_val / rho_p_val) * g_val
    tau_p = (rho_p_val * d_p_val**2) / (18.0 * mu_val)
    V_hi = vt_stokes(d_p_val, rho_p_val, rho_f_val, mu_val, g_val)

    def residual(V):
        Re = rho_f_val * V * d_p_val / mu_val
        return g_eff - (V / tau_p) * drag_factor_phi(Re)

    return brentq(residual, 0.0, V_hi, xtol=1e-12, rtol=1e-12)


Vt_ss = vt_steady_state(d_p, rho_p)
abs_diff = abs(Vt_ode - Vt_ss)
rel_diff_pct = 100.0 * abs_diff / Vt_ss
print(f"Steady-state Vt  = {Vt_ss:.8f} m/s")
print(f"Transient ODE Vt = {Vt_ode:.8f} m/s")
print(f"Abs diff = {abs_diff:.2e} m/s | Rel diff = {rel_diff_pct:.2e} %")


# ---------------------------------------------------------------------------
# Part (d): Validity of Stokes' law across particle diameter and Re_t
# ---------------------------------------------------------------------------
Vt_st_base = vt_stokes(d_p, rho_p)
eps_base = 100.0 * abs(Vt_st_base - Vt_ss) / Vt_ss
print(f"\nBase case (d_p = {d_p*1e3:.1f} mm): Vt_Stokes = {Vt_st_base:.4f} m/s, eps_Vt = {eps_base:.1f}%")

dp_sweep = np.logspace(-5, -1.5, 250)
Vt_mod_arr = np.array([vt_steady_state(d, rho_p) for d in dp_sweep])
Vt_st_arr = vt_stokes(dp_sweep, rho_p)
Re_t_arr = rho_f * Vt_mod_arr * dp_sweep / mu
mask = Re_t_arr <= 1e5  # Keep strictly inside drag correlation validity range
dp_sweep, Vt_mod_arr, Vt_st_arr, Re_t_arr = (
    dp_sweep[mask], Vt_mod_arr[mask], Vt_st_arr[mask], Re_t_arr[mask]
)
eps_arr = 100.0 * np.abs(Vt_st_arr - Vt_mod_arr) / Vt_mod_arr

# Exact critical Re_t and glass-in-water diameters for 1%, 5%, and 10% error
for tol in [1.0, 5.0, 10.0]:
    Re_crit = brentq(lambda Re: 100.0 * (drag_factor_phi(Re) - 1.0) - tol, 1e-6, 1e3)
    dp_crit = brentq(
        lambda d: 100.0 * abs(vt_stokes(d, rho_p) - vt_steady_state(d, rho_p)) / vt_steady_state(d, rho_p) - tol,
        1e-6, 1e-2,
    )
    print(f"  eps_Vt = {tol:4.1f}% -> Re_t = {Re_crit:.3f}, d_p = {dp_crit*1e6:.1f} um")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax1.loglog(dp_sweep * 1e3, Vt_mod_arr, lw=1.8, label="Fitted drag model (CBL4)")
ax1.loglog(dp_sweep * 1e3, Vt_st_arr, "k--", lw=1.3, label="Stokes' law")
ax1.set_xlabel(r"Particle diameter, $d_p\ (\mathrm{mm})$")
ax1.set_ylabel(r"Terminal velocity, $V_t\ (\mathrm{m\,s^{-1}})$")
ax1.grid(True, which="both", ls=":", alpha=0.4)
ax1.legend(fontsize=8.5)

ax2.loglog(Re_t_arr, eps_arr, lw=1.8, color="tab:red")
for tol, col in [(1.0, "tab:green"), (5.0, "tab:blue")]:
    ax2.axhline(tol, color=col, ls="--", lw=1.0, label=rf"$\epsilon_{{V_t}} = {tol:.0f}\%$")
ax2.set_xlabel(r"Terminal Reynolds number, $Re_t$")
ax2.set_ylabel(r"Stokes relative error, $\epsilon_{V_t}$ (%)")
ax2.set_ylim(1e-2, 1e4)
ax2.grid(True, which="both", ls=":", alpha=0.4)
ax2.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "p2d_stokes_validity.png", dpi=300)
plt.close(fig)


# ---------------------------------------------------------------------------
# Part (e): Parametric study of diameter and density ratio on V_t and t_99
# ---------------------------------------------------------------------------
def compute_vt_and_t99(d_p_val, s_ratio, rho_f_val=rho_f, mu_val=mu, g_val=g):
    """Compute terminal velocity V_t, Re_t, and 99% approach time t_99."""
    rho_p_val = s_ratio * rho_f_val
    Vt = vt_steady_state(d_p_val, rho_p_val, rho_f_val, mu_val, g_val)
    Re_t = rho_f_val * Vt * d_p_val / mu_val

    def reach_99(t, y):
        return y[0] - 0.99 * Vt
    reach_99.terminal = True
    reach_99.direction = 1

    sol = solve_settling_ode(d_p_val, rho_p_val, rho_f_val, mu_val, g_val, events=reach_99)
    t_99 = sol.t_events[0][0] if len(sol.t_events[0]) > 0 else np.nan
    return Vt, Re_t, t_99


dp_vals = np.logspace(-4.3, -2.0, 50)
s_curves = [1.2, 2.5, 5.0, 8.0]

s_vals = 1.0 + np.geomspace(0.05, 11.0, 80)
dp_curves = [0.1e-3, 0.5e-3, 2.0e-3, 5.0e-3]

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
for s in s_curves:
    res = np.array([compute_vt_and_t99(d, s) for d in dp_vals])
    valid = res[:, 1] <= 1e5
    axes[0, 0].loglog(dp_vals[valid] * 1e3, res[valid, 0], lw=1.6, label=rf"$\rho_p/\rho_f = {s}$")
    axes[1, 0].loglog(dp_vals[valid] * 1e3, res[valid, 2], lw=1.6, label=rf"$\rho_p/\rho_f = {s}$")

for d in dp_curves:
    res = np.array([compute_vt_and_t99(d, s) for s in s_vals])
    valid = res[:, 1] <= 1e5
    axes[0, 1].plot(s_vals[valid], res[valid, 0], lw=1.6, label=rf"$d_p = {d*1e3:.1f}\ \mathrm{{mm}}$")
    axes[1, 1].plot(s_vals[valid], res[valid, 2], lw=1.6, label=rf"$d_p = {d*1e3:.1f}\ \mathrm{{mm}}$")

axes[0, 0].set_ylabel(r"Terminal velocity, $V_t\ (\mathrm{m\,s^{-1}})$")
axes[1, 0].set_ylabel(r"Approach time, $t_{99}\ (\mathrm{s})$")
axes[1, 0].set_xlabel(r"Particle diameter, $d_p\ (\mathrm{mm})$")
axes[1, 1].set_xlabel(r"Density ratio, $\rho_p / \rho_f$")
for ax in axes.flat:
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "p2e_parametric.png", dpi=300)
plt.close(fig)
