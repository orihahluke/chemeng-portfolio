# CHEN40451 Numerical Methods: 2D solute transport

Joint coursework with Patrick O'Rourke. Transient advection–diffusion of a solute cloud in a 2D plane channel: backward Euler in time, central differences in space, ghost-node walls and outlet, Gauss–Seidel.

MATLAB is the coursework language. `solver.py` is a Python version of the same scheme and of the grid-convergence study.

## Files

| File | What it does |
|---|---|
| `Patrick_ORourke_Orihah_Marshall.m` | The submitted MATLAB script: T2 grid convergence, T3 time-step study, T4 Peclet numbers 1, 5 and 10 plus a mass check, and the `SoluteModel` solver (local function at the end of the file). |
| `solver.py` | Python version of the solver and a four-grid convergence study. `N` and `M` are interval counts (`N=50` is 51 nodes). |
| `main.tex` | Typeset T1 derivation. Later sections are headings only. |
| `docs/notebook/` | Handwritten derivation notes. |
| `figures/` | Figures from the Python grid-convergence run. |

In the MATLAB solver, `nx` and `ny` are node counts. In `solver.py`, `N` and `M` are interval counts: `SoluteModel(51, 11, …)` matches `solve(N=50, M=10, …)`.

The MATLAB script writes local `.mat` files and PDF figures when it runs (`T2_Results.mat`, `T3_Results.mat`, `T4_Results.mat`, and `T2_*.pdf` / `T3_*.pdf` / `T4_*.pdf`). Those outputs are gitignored.

## How to run

MATLAB, from this folder (the four-grid run to `t*=1` is slow on the finest mesh):

```matlab
Patrick_ORourke_Orihah_Marshall
```

Set `Load_new = false` after a completed run to replot from the saved `.mat` files. The script uses MATLAB-only plotting (`exportgraphics`, `clim`, `Rotation=0` name-value syntax), so GNU Octave can run the solver but not the full figure export.

Python:

```bash
python3 solver.py
```
