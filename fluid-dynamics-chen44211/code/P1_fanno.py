"""
Problem 1: Compressible Flow with Friction (Fanno Flow)
CHEN44211 Process Fluid Dynamics Coursework

Solves steady, 1D, adiabatic flow of an ideal gas through a constant-area
horizontal pipe with Darcy friction. Covers:
  (a) ODE formulation for M^2 and RK45 numerical integration
  (b) Axial property profiles and maximum choking length L_max
  (c) Independent verification against analytical Fanno theory and tolerance checks
  (d) Parametric sweep of mass flow rate m_dot and choking behaviour
  (e) Evaluation of the constant-density approximation and 5% error threshold
"""

from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Paths and base-case physical parameters
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

p1 = 500.0e3      # Inlet static pressure (Pa)
T1 = 300.0        # Inlet static temperature (K)
D = 0.050         # Pipe internal diameter (m)
m_dot_val = 0.20  # Base mass flow rate (kg s^-1)
f_D = 0.020       # Constant Darcy-Weisbach friction factor (-)
R = 287.0         # Specific gas constant for air (J kg^-1 K^-1)
k = 1.4           # Ratio of specific heats (-)

A = np.pi * D**2 / 4.0       # Pipe cross-sectional area (m^2)
cp = k * R / (k - 1.0)       # Isobaric specific heat capacity (J kg^-1 K^-1)


# ---------------------------------------------------------------------------
# Part (a): Mathematical model and helper functions
# ---------------------------------------------------------------------------
def get_inlet_variables(m_dot, T_in, p_in):
    """Return inlet density, velocity, Mach number, and speed of sound."""
    rho_in = p_in / (R * T_in)
    V_in = m_dot / (rho_in * A)
    c_in = np.sqrt(k * R * T_in)
    M_in = V_in / c_in
    return rho_in, V_in, M_in, c_in


def fanno_ode(x, y, f_D_val, D_val, k_val):
    """Fanno-flow ODE for M^2(x): d(M^2)/dx as a function of M^2."""
    M2 = y[0]
    if M2 >= 1.0:
        return [0.0]
    dM2_dx = (k_val * M2**2 * (1.0 + 0.5 * (k_val - 1.0) * M2)) / (1.0 - M2) * (f_D_val / D_val)
    return [dM2_dx]


def make_choking_event(M2_stop=0.9999):
    """Create a terminal root-finding event to halt RK45 just before M = 1."""
    def event(x, y, *args):
        return y[0] - M2_stop
    event.terminal = True
    event.direction = 1
    return event


def fanno_ratios(M, k_val=1.4):
    """Analytical Fanno property ratios relative to the sonic (*) reference state."""
    common = 1.0 + 0.5 * (k_val - 1.0) * M**2
    T_Tstar = (0.5 * (k_val + 1.0)) / common
    V_Vstar = np.sqrt(T_Tstar * M**2)
    rho_rhostar = 1.0 / V_Vstar
    p_pstar = (1.0 / M) * np.sqrt(T_Tstar)
    return T_Tstar, V_Vstar, rho_rhostar, p_pstar


def solve_fanno(m_dot, x_max=50000.0, rtol=1e-9, atol=1e-12, M2_stop=0.9999):
    """Integrate the Fanno ODE from the inlet until the choking event triggers."""
    _, _, M_in_val, _ = get_inlet_variables(m_dot, T1, p1)
    return solve_ivp(
        fun=fanno_ode,
        t_span=(0.0, x_max),
        y0=[M_in_val**2],
        args=(f_D, D, k),
        events=make_choking_event(M2_stop),
        dense_output=True,
        rtol=rtol,
        atol=atol,
        method="RK45",
    )


# ---------------------------------------------------------------------------
# Part (b): Base-case property profiles and maximum pipe length
# ---------------------------------------------------------------------------
rho_in, V_in, M_in, c_in = get_inlet_variables(m_dot_val, T1, p1)
sol = solve_fanno(m_dot_val, x_max=1000.0)
L_max_num = sol.t_events[0][0]

# Reconstruct T, p, rho, V, and entropy rise from M(x) and Fanno invariants
x_grid = np.linspace(0.0, L_max_num, 500)
M2_grid = sol.sol(x_grid)[0]
M_grid = np.sqrt(M2_grid)

T_Tstar_in, V_Vstar_in, rho_rhostar_in, p_pstar_in = fanno_ratios(M_in, k)
T_star = T1 / T_Tstar_in
p_star = p1 / p_pstar_in
rho_star = rho_in / rho_rhostar_in
V_star = V_in / V_Vstar_in

T_Tstar, V_Vstar, rho_rhostar, p_pstar = fanno_ratios(M_grid, k)
T_grid = T_star * T_Tstar
p_grid = p_star * p_pstar
rho_grid = rho_star * rho_rhostar
V_grid = V_star * V_Vstar
ds_grid = cp * np.log(T_grid / T1) - R * np.log(p_grid / p1)

print(f"Inlet (x = 0 m):          p = {p_grid[0]/1e3:.2f} kPa, T = {T_grid[0]:.2f} K, "
      f"rho = {rho_grid[0]:.4f} kg/m^3, V = {V_grid[0]:.2f} m/s, M = {M_grid[0]:.4f}")
print(f"Exit  (x = {L_max_num:.2f} m):  p = {p_grid[-1]/1e3:.2f} kPa, T = {T_grid[-1]:.2f} K, "
      f"rho = {rho_grid[-1]:.4f} kg/m^3, V = {V_grid[-1]:.2f} m/s, M = {M_grid[-1]:.4f}")
print(f"Total entropy rise s* - s1 = {ds_grid[-1]:.2f} J/(kg K)")

# Six-panel axial property profile figure
fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.0), sharex=True)
panels = [
    (p_grid / 1e3, r"$p$ (kPa)", "(a) Pressure"),
    (T_grid,       r"$T$ (K)", "(b) Temperature"),
    (rho_grid,     r"$\rho$ (kg m$^{-3}$)", "(c) Density"),
    (V_grid,       r"$V$ (m s$^{-1}$)", "(d) Velocity"),
    (M_grid,       r"$M$ (-)", "(e) Mach number"),
    (ds_grid,      r"$s - s_1$ (J kg$^{-1}$ K$^{-1}$)", "(f) Entropy change"),
]
for ax, (y_vals, ylabel, title) in zip(axes.flat, panels):
    ax.plot(x_grid, y_vals, lw=1.8)
    ax.axvline(L_max_num, color="tab:red", ls="--", lw=1.0,
               label=rf"$L_{{\max}} = {L_max_num:.2f}$ m")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.3)

axes[0, 0].legend(fontsize=8)
for ax in axes[1, :]:
    ax.set_xlabel(r"$x$ (m)")
fig.tight_layout()
fig.savefig(FIG_DIR / "p1b_profiles.png", dpi=200)
plt.close(fig)


# ---------------------------------------------------------------------------
# Part (c): Verification against analytical Fanno theory and solver sensitivity
# ---------------------------------------------------------------------------
L_max_exact = (D / f_D) * (
    (1.0 - M_in**2) / (k * M_in**2)
    + ((k + 1.0) / (2.0 * k)) * np.log(((k + 1.0) * M_in**2) / (2.0 * (1.0 + 0.5 * (k - 1.0) * M_in**2)))
)
rel_err_pct = 100.0 * abs(L_max_num - L_max_exact) / L_max_exact
print(f"\nAnalytical Fanno L_max = {L_max_exact:.6f} m | Relative error = {rel_err_pct:.2e}%")

# Sensitivity to ODE tolerance (rtol) and stopping threshold (M2_stop)
cases = [
    (1e-6, 1e-12, 0.9999),
    (1e-9, 1e-12, 0.9999),
    (1e-9, 1e-12, 0.99999),
]
sens_results = []
print(f"\n{'rtol':>8} {'atol':>8} {'M2_stop':>10} {'L_max (m)':>14} {'nfev':>8}")
for rtol, atol, M2_stop in cases:
    s = solve_fanno(m_dot_val, x_max=1000.0, rtol=rtol, atol=atol, M2_stop=M2_stop)
    L_val = s.t_events[0][0]
    sens_results.append(L_val)
    print(f"{rtol:8.0e} {atol:8.0e} {M2_stop:10.5f} {L_val:14.6f} {s.nfev:8d}")

print(f"Rel. diff (rtol 1e-6 vs 1e-9):        {abs(sens_results[0] - sens_results[1]) / sens_results[1]:.2e}")
print(f"Rel. diff (M2_stop 0.9999 vs 0.99999): {abs(sens_results[1] - sens_results[2]) / sens_results[2]:.2e}")


# ---------------------------------------------------------------------------
# Part (d): Effect of mass flow rate on maximum allowable pipe length
# ---------------------------------------------------------------------------
m_dot_sonic = rho_in * A * c_in
print(f"\nSonic inlet mass flow rate: m_dot_sonic = {m_dot_sonic:.3f} kg/s")

m_dot_array = np.unique(np.concatenate([
    np.geomspace(0.08, 0.50, 40),
    np.linspace(0.50, 0.95 * m_dot_sonic, 80),
]))
L_max_array = []
for m_dot in m_dot_array:
    s_sweep = solve_fanno(m_dot, x_max=50000.0)
    L_max_array.append(s_sweep.t_events[0][0] if len(s_sweep.t_events[0]) > 0 else np.nan)
L_max_array = np.array(L_max_array)

fig, ax = plt.subplots(figsize=(6.5, 4.0))
ax.plot(m_dot_array, L_max_array, color="C0", lw=1.8, label=r"$L_{\max}(\dot{m})$")
ax.scatter([m_dot_val], [L_max_num], color="C3", zorder=5,
           label=rf"Base case ($\dot{{m}} = {m_dot_val:.2f}\,\mathrm{{kg\,s^{{-1}}}}$, "
                 rf"$L_{{\max}} = {L_max_num:.1f}\,\mathrm{{m}}$)")
ax.axvline(m_dot_sonic, color="0.4", ls="--", lw=1.2,
           label=rf"Sonic inlet ($\dot{{m}}_{{\mathrm{{sonic}}}} = {m_dot_sonic:.2f}\,\mathrm{{kg\,s^{{-1}}}}$)")
ax.set_yscale("log")
ax.set_xlabel(r"Mass flow rate, $\dot{m}$ (kg s$^{-1}$)")
ax.set_ylabel(r"Maximum pipe length, $L_{\max}$ (m)")
ax.set_xlim(0.0, m_dot_sonic * 1.04)
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8.5)
secax = ax.secondary_xaxis("top", functions=(lambda m: m / m_dot_sonic, lambda M: M * m_dot_sonic))
secax.set_xlabel(r"Inlet Mach number, $M_1$ (-)")
fig.tight_layout()
fig.savefig(FIG_DIR / "p1d_lmax.png", dpi=200)
plt.close(fig)


# ---------------------------------------------------------------------------
# Part (e): Evaluation of the constant-density approximation
# ---------------------------------------------------------------------------
threshold_pct = 5.0  # Significance criterion matching Moody/Colebrook uncertainty

dp_fanno = p1 - p_grid
dp_inc = f_D * (x_grid / D) * (0.5 * rho_in * V_in**2)
p_inc_grid = p1 - dp_inc

# Analytical inlet limit avoids 0/0 at x = 0
eps_grid = np.empty_like(x_grid)
eps_grid[0] = 100.0 * (k * M_in**2) / (1.0 + (k - 1.0) * M_in**2)
eps_grid[1:] = 100.0 * np.abs(dp_inc[1:] - dp_fanno[1:]) / dp_fanno[1:]


def p_fanno_from_sol(x, sol_obj, p_star_val):
    """Evaluate compressible static pressure at axial coordinate x."""
    M_val = np.sqrt(sol_obj.sol(x)[0])
    _, _, _, p_ps = fanno_ratios(M_val, k)
    return p_star_val * p_ps


def eps_from_sol(x, sol_obj, p_star_val, rho_i, V_i):
    """Percentage relative pressure-drop error of constant-density assumption."""
    dp_f = p1 - p_fanno_from_sol(x, sol_obj, p_star_val)
    dp_i = f_D * (x / D) * (0.5 * rho_i * V_i**2)
    return 100.0 * abs(dp_i - dp_f) / dp_f


# Exact distance x_5 where error crosses 5% for the base case
x5_base = brentq(
    lambda x: eps_from_sol(x, sol, p_star, rho_in, V_in) - threshold_pct,
    1e-4 * L_max_num, L_max_num,
)
M5_base = np.sqrt(sol.sol(x5_base)[0])
dp_frac5_base = (p1 - p_fanno_from_sol(x5_base, sol, p_star)) / p1

print(f"\nBase case 5% crossing: x5 = {x5_base:.2f} m ({100*x5_base/L_max_num:.1f}% of L_max), "
      f"M = {M5_base:.4f}, dp/p1 = {100*dp_frac5_base:.2f}%")
print(f"At L_max: p_Fanno = {p_grid[-1]/1e3:.2f} kPa, p_inc = {p_inc_grid[-1]/1e3:.2f} kPa, "
      f"eps = {eps_grid[-1]:.2f}%")

# Inlet Mach number and mass flow rate causing immediate >= 5% error at x -> 0+
M1_crit = np.sqrt((threshold_pct / 100.0) / (k - (threshold_pct / 100.0) * (k - 1.0)))
mdot_crit = rho_in * A * c_in * M1_crit
print(f"Immediate 5% failure at inlet: M1 = {M1_crit:.4f} (m_dot = {mdot_crit:.3f} kg/s)\n")

# Summary sweep table across representative mass flow rates
print(f"{'m_dot (kg/s)':>12} {'M1':>8} {'L_max (m)':>10} {'eps_1 (%)':>10} {'x5 (m)':>10} {'dp/p1 (%)':>10}")
for m_dot_i in [0.10, 0.20, 0.50, 1.00, 2.00, 3.00]:
    rho_i, V_i, M_i, _ = get_inlet_variables(m_dot_i, T1, p1)
    sol_i = solve_fanno(m_dot_i, x_max=50000.0)
    L_i = sol_i.t_events[0][0]
    _, _, _, p_ps_i = fanno_ratios(M_i, k)
    p_star_i = p1 / p_ps_i
    eps0_i = 100.0 * (k * M_i**2) / (1.0 + (k - 1.0) * M_i**2)

    if eps0_i >= threshold_pct:
        x5_i, dp_frac5_i = 0.0, 0.0
    else:
        x5_i = brentq(
            lambda x: eps_from_sol(x, sol_i, p_star_i, rho_i, V_i) - threshold_pct,
            1e-4 * L_i, L_i,
        )
        dp_frac5_i = (p1 - p_fanno_from_sol(x5_i, sol_i, p_star_i)) / p1

    print(f"{m_dot_i:12.2f} {M_i:8.4f} {L_i:10.2f} {eps0_i:10.2f} {x5_i:10.2f} {100*dp_frac5_i:10.2f}")

# Two-panel constant-density comparison figure
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 5.2), sharex=True)
ax1.plot(x_grid, p_grid / 1e3, lw=1.8, label="Fanno (compressible)")
ax1.plot(x_grid, p_inc_grid / 1e3, lw=1.8, ls="--", label="Constant density")
ax1.axvline(x5_base, color="0.4", ls=":", lw=1.2)
ax1.set_ylabel(r"$p$ (kPa)")
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

ax2.plot(x_grid, eps_grid, lw=1.8, color="tab:blue")
ax2.axhline(threshold_pct, color="tab:red", ls="--", lw=1.2, label=f"{threshold_pct:.0f}% threshold")
ax2.axvline(x5_base, color="0.4", ls=":", lw=1.2, label=rf"$x_5 = {x5_base:.1f}$ m")
ax2.set_xlabel(r"$x$ (m)")
ax2.set_ylabel(r"$\varepsilon$ (%)")
ax2.set_ylim(bottom=0.0)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(FIG_DIR / "p1e_constant_density.png", dpi=200)
plt.close(fig)
