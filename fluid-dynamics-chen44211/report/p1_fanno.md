# Problem 1 — Compressible flow with friction (Fanno flow)

## (a) Model for the flow along the pipe

The flow is steady and one-dimensional in a straight horizontal pipe of constant diameter. It is adiabatic, and there is no shaft work. Air is treated as a calorically perfect gas with the properties given for this problem,

$$
R = 287\,\mathrm{J\,kg^{-1}\,K^{-1}},\qquad k = 1.4,
$$

so

$$
c_p = \frac{k R}{k-1} = 1004.5\,\mathrm{J\,kg^{-1}\,K^{-1}}.
$$

The friction factor in the momentum balance (1.2) is the Darcy factor, and it is the constant $f_D = 0.020$ from the question. The ratio $k$ is constant too. Equations (1.1)–(1.5) describe the cross-section average, so they do not resolve an entrance profile. The pipe is horizontal, and (1.2) has no body force.

### Inlet state

The inlet data are $p_1 = 500\,\mathrm{kPa}$, $T_1 = 300\,\mathrm{K}$, $D = 0.050\,\mathrm{m}$ and $\dot{m} = 0.20\,\mathrm{kg\,s^{-1}}$. The area, the equation of state and mass conservation fix the density and the velocity, and (1.5) fixes the Mach number:

$$
A = \frac{\pi D^2}{4},\qquad
\rho_1 = \frac{p_1}{R T_1},\qquad
V_1 = \frac{\dot{m}}{\rho_1 A},\qquad
M_1 = \frac{V_1}{\sqrt{k R T_1}}.
$$

Evaluated in `notebooks/P1_fanno.ipynb`,

$$
\rho_1 = 5.8072\,\mathrm{kg\,m^{-3}},\qquad
V_1 = 17.540\,\mathrm{m\,s^{-1}},\qquad
M_1 = 0.050521.
$$

The inlet sound speed is $c_1 = 347.19\,\mathrm{m\,s^{-1}}$. $M_1 < 1$, so the inlet is subsonic.

### One equation for the Mach number

Two of the balances integrate straight away. Constant area turns (1.1) into a constant mass flux,

$$
G = \rho V = \dot{m}/A = 101.86\,\mathrm{kg\,m^{-2}\,s^{-1}}.
$$

With $h = c_p T$, the adiabatic balance (1.3) keeps the stagnation temperature constant,

$$
T_0 = T + \frac{V^2}{2 c_p} = T\left(1 + \frac{k-1}{2}M^2\right).
$$

At the inlet, $T_0 = 300.15\,\mathrm{K}$. The $0.15\,\mathrm{K}$ above $T_1$ is the kinetic part, $V_1^2/(2 c_p)$. Pressure follows from $p = \rho R T$ once $\rho$ and $T$ are known. Momentum, (1.2), is what still has to be integrated.

Mass gives $d\rho/\rho = -dV/V$. Energy gives $dT/T = -(k-1)M^2\, dV/V$. The equation of state then gives

$$
\frac{dp}{p} = -\left(1+(k-1)M^2\right)\frac{dV}{V}.
$$

From (1.2), with $\rho V^2/p = k M^2$,

$$
\frac{dp}{p} = -k M^2 \frac{dV}{V} - \frac{f_D}{2D} k M^2\, dx.
$$

Equating these and using $dM/M = \left(1+\frac{k-1}{2}M^2\right) dV/V$ gives

$$
\frac{\mathrm{d}M}{\mathrm{d}x}
= \frac{f_D}{2D}\,
\frac{k M^3 \left(1 + \dfrac{k-1}{2}M^2\right)}{1-M^2}.
\qquad (1.6)
$$

For $0 < M < 1$ every factor on the right is positive, so $M$ increases in the flow direction. That is what a subsonic inlet means for Fanno flow: friction accelerates the gas. At this inlet,

$$
\left.\frac{\mathrm{d}M}{\mathrm{d}x}\right|_{1} = 3.622\times 10^{-5}\,\mathrm{m^{-1}}.
$$

Once $M(x)$ is known, $p$, $T$, $\rho$ and $V$ follow from $G$ and $T_0$, without another integration:

$$
T = \frac{T_0}{1 + \dfrac{k-1}{2}M^2},\qquad
V = M\sqrt{kRT},\qquad
\rho = \frac{G}{V},\qquad
p = \rho R T.
\qquad (1.7)
$$

Only $M$ is integrated. Marching $p$, $\rho$, $V$ and $T$ together would also integrate mass and energy, which are already exact. The truncation error could then let $\dot{m}$ and $T_0$ drift. Equation (1.6) puts the numerical error in the momentum balance, which is where the friction is. Equation (1.7) keeps mass, energy and $p = \rho RT$ satisfied. Substituting $M_1$ back into (1.7) returns the inlet state.

### Solver

Equation (1.6) is integrated with `scipy.integrate.solve_ivp`, using RK45:

```python
solve_ivp(dM_dx, (0.0, 10.0), [M1], method="RK45", rtol=1e-6, atol=1e-10, args=(G, T0, D, f_D, k))
```

The same 10 m was repeated at `rtol = 1e-8`. The two values of $M(10\,\mathrm{m})$ differ by $5.6\times 10^{-17}$, so this march is not limited by the tolerance. The 10 m length only shows the direction of the change. It is not $L_\max$.

Over that $10\,\mathrm{m}$, $M$ rises from $0.050521$ to $0.050887$, and the pressure falls from $500\,\mathrm{kPa}$ to $496.4\,\mathrm{kPa}$. The temperature falls by about $0.002\,\mathrm{K}$. The factor $(k-1)M^2$ is small at this Mach number, so friction changes the density much more than the temperature. The velocity has to rise to keep $\rho V = G$, and $M$ rises with it.

## (b) Variation along the pipe, and $L_\max$

$dM/dx$ in (1.6) goes to infinity as $M \to 1$, so an RK45 march in $x$ takes tiny steps and has to be stopped by a terminal event before sonic conditions. I integrated the inverse instead,

$$
\frac{dx}{dM}
= \frac{2D}{f_D}
\frac{1-M^2}{k M^3\left(1+\dfrac{k-1}{2}M^2\right)},
$$

from $M_1$ to $1$ with `solve_ivp` (`rtol = 1e-8`, `atol = 1e-10`). At $M = 1$ the right-hand side is zero, so the step stays finite. The result is

$$
L_\max = 685.45\,\mathrm{m}.
$$

A terminal event at $M = 0.999$ on $dM/dx$, at the same tolerances, stopped at $685.453\,\mathrm{m}$ after 914 function calls. The $x(M)$ integral reached $M = 1$ in 230 calls, and the two lengths differ by $0.005\,\mathrm{mm}$. Almost all of the pipe is used up before $M$ is close to 1; the last step to sonic conditions adds essentially no length. $x(M)$ is the integration I kept.

At $x = L_\max$ the state is $p = 23.07\,\mathrm{kPa}$, $T = 250.13\,\mathrm{K}$, $\rho = 0.3213\,\mathrm{kg\,m^{-3}}$ and $V = 317.02\,\mathrm{m\,s^{-1}}$. Pressure, density and temperature stay close to the inlet values for most of the pipe, then fall sharply, while $V$ and $M$ rise sharply, in the last few tens of metres (`figures/p1b_profiles.png`).

$T_0$ is fixed, so the states lie on a Fanno line. The entropy change

$$
s - s_1 = c_p \ln\frac{T}{T_1} - R \ln\frac{p}{p_1}
$$

is $700.26\,\mathrm{J\,kg^{-1}\,K^{-1}}$ at $L_\max$. On that line the entropy is highest at $M = 1$: $ds/dM$ falls from about $5.0\times 10^{3}\,\mathrm{J\,kg^{-1}\,K^{-1}}$ near the inlet to $3.3\,\mathrm{J\,kg^{-1}\,K^{-1}}$ at $M = 1$. Friction cannot decrease entropy, so the flow can approach $M = 1$ but cannot pass it. For this inlet state and $\dot{m} = 0.20\,\mathrm{kg\,s^{-1}}$, a longer pipe cannot carry the flow. That is choking.

## (c) Comparison with equation (13.34a)

Equation (13.34a) is the integral of textbook (13.32), and (13.32) is (1.6). The comparison checks the stepper and the stopping point. It is not an independent test of the model.

The textbook sets $\tau_w = f \rho V^2/8$ (13.27) and puts $(f/D)(\rho V^2/2)$ into the momentum balance (13.28). That is the same term as (1.2), so the $f$ in (13.34a) is the Darcy factor $f_D = 0.020$, not $f_D/4$.

A Fanning factor defined by $\tau_w = f_F \rho V^2/2$ does satisfy $f_D = 4 f_F$, so $f_F = 0.005$. Written that way, (13.34a) has $4 f_F L/D$ on the left and $4 f_F = f_D$, which gives the same length. Inserting $f_F$ into (13.34a) without the 4 gives $2741.81\,\mathrm{m}$, four times too long. That is not the comparison used here.

With $f = f_D$,

$$
\frac{f_D L_\max}{D} = 274.181,\qquad L_\max = 685.452672\,\mathrm{m}.
$$

`solve_ivp` at `rtol = 1e-6` gives $685.453151\,\mathrm{m}$ (relative difference $7.0\times 10^{-7}$ from (13.34a)). At `rtol = 1e-8` it gives $685.452680\,\mathrm{m}$ (relative difference $1.1\times 10^{-8}$). The relative change between those two tolerances is $6.9\times 10^{-7}$. I accept the length if that change, and the difference from (13.34a), are both below $10^{-5}$. They are. The percent difference between the $L_\max$ reported in (b) and (13.34a) is $1.1\times 10^{-6}\,\%$.

## (d) Effect of mass flow rate

$\rho_1$ and the inlet sound speed are fixed by $p_1$ and $T_1$, so $\dot{m}$ changes $M_1$ in proportion. The inlet would be sonic at $\dot{m} = 3.959\,\mathrm{kg\,s^{-1}}$. Each point rebuilds $G$, $T_0$ and $M_1$ and passes them into `solve_ivp`, so the sweep does not keep the part (a) mass flux.

| $\dot{m}$ / (kg s$^{-1}$) | $M_1$ | $L_\max$ / m |
| ---: | ---: | ---: |
| 0.10 | 0.0253 | 2781.41 |
| 0.20 | 0.0505 | 685.45 |
| 0.50 | 0.1263 | 101.67 |
| 1.00 | 0.2526 | 20.67 |
| 2.00 | 0.5052 | 2.57 |
| 3.00 | 0.7578 | 0.29 |

$L_\max$ falls by orders of magnitude as $\dot{m}$ rises (`figures/p1d_lmax.png`). A higher inlet Mach number starts closer to the entropy maximum on the Fanno line, and the wall shear is larger because $V$ is larger, so the pipe runs out of subsonic length sooner.

## (e) Constant-density approximation

With $\rho$ fixed at $\rho_1$, mass conservation keeps $V = V_1$, and (1.2) integrates to

$$
\Delta p_\mathrm{inc} = f_D \frac{x}{D} \frac{\rho_1 V_1^2}{2}.
$$

The Fanno drop over the same length is $\Delta p = p_1 - p(x)$. The error is

$$
\varepsilon(x) = 100\,\frac{|\Delta p_\mathrm{inc}-\Delta p|}{|\Delta p|}.
$$

$f_D$ is given as $0.020$. The last stated digit is $0.001$, which is 5% of $0.020$. An approximation that moves $\Delta p$ by less than 5% is still inside the uncertainty already accepted for the friction factor. Above 5% it is a larger error than $f_D$ itself, so I treat 5% as significant.

That threshold is crossed at $x = 122.72\,\mathrm{m}$, where $M = 0.0557$ and $\Delta p/p_1 = 0.092$. The Mach number has barely moved and the pressure has fallen by only about 9%, and the constant-density model is already out by 5%. At $L_\max$ the Fanno pressure is $23.07\,\mathrm{kPa}$ while the constant-density estimate is still $255.07\,\mathrm{kPa}$, so $\varepsilon = 48.65\%$. The density there is $0.055$ of $\rho_1$. The curves are in `figures/p1e_density.png`. The approximation fails once $\Delta p$ is an appreciable fraction of $p_1$, because the gas has to expand and speed up to keep $G = \rho V$.
