# CHEN44211 Process Fluid Dynamics: Computational Coursework

Individual report. Due **Fri 11 Dec 2026, 12:00 UK**.
Report rules: cover page, at most 2 pages per problem, 11 pt, single spacing, margins of at least 2 cm, commented code in an appendix.

| Problem | Notebook | Topic |
|---|---|---|
| P1 | notebooks/P1_fanno.ipynb | Fanno flow of air in a pipe |
| P2 | notebooks/P2_sphere_settling.ipynb | Sphere drag fit and settling ODE |
| P3 | notebooks/P3_xanthan_rheology.ipynb | Power-law and Carreau fits, pipe flow |

Data goes in `data/`, exported plots in `figures/`, and the report in `report/`.

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    jupyter lab
