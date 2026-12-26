import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import pickle
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# Parameters
N = 50
M = 10
x_units_long = 5
Delta_t_star = 0.005
t_star_end = 1.0
tol = 1e-6
Pe = 1
omega = 1

def solve(N, M, Pe, Delta_t_star, omega=omega):
    t0 = time.perf_counter()
    iters = []

    h_star = x_units_long/N                # x units long / N to split into N equal intervals
    x_star_grid = np.linspace(0, x_units_long, N+1)
    y_star_grid = np.linspace(-0.5, 0.5, M+1)
    X, Y = np.meshgrid(x_star_grid, y_star_grid, indexing='ij')

    def u_profile(Pe, y_star_j):
        return 3/2 * Pe * (1 - 4 * y_star_j **2)

    u_star_j = u_profile(Pe = Pe, y_star_j=y_star_grid)
    A = 1 + 4 * Delta_t_star / (h_star ** 2)
    B_j = (u_star_j/(2 * h_star) - 1 / (h_star ** 2)) * Delta_t_star
    C_j = - (u_star_j/(2 * h_star) + 1 / (h_star ** 2)) * Delta_t_star
    D = - Delta_t_star / (h_star ** 2)

    #print(f"Check that u_star is zero at both walls:", u_star_j[0], u_star_j[M], " and 1.5 on the centreline: ", u_star_j[M//2])

    xy_star_center_cloud = (0.9,0)
    R_star = 0.2
    r_star = np.sqrt((X - xy_star_center_cloud[0])**2 + (Y - xy_star_center_cloud[1])**2)
    #print(r_star)
    #print(r_star.shape)
    #print(r_star.min())

    C = np.where(r_star <= R_star, 0.5 * (1 + np.cos(np.pi * r_star/R_star)), 0.0)

    t = 0.0
    count = 0
    while t < t_star_end - 1e-12:
        C_n = C.copy()
        k = 0
        while True:
            C_old=C.copy()
            for i in range(1, N+1):
                for j in range(0, M+1):
                    if i < N and 0 < j < M:     # interior
                        Ct = (C_n[i,j] - B_j[j]*C[i+1,j] - C_j[j]*C[i-1,j]- D*C[i,j+1] - D*C[i,j-1]) / A
                    elif i == N and 0 < j < M:  # outlet
                        Ct = (C_n[i,j] - C_j[j]*C[i-1,j]- D*C[i,j+1] - D*C[i,j-1]) / (A + B_j[j])
                    elif i < N and j == M:      # upper wall
                        Ct = (C_n[i,j] - B_j[j]*C[i+1,j] - C_j[j]*C[i-1,j] - D*C[i,j-1]) / (A + D)
                    elif i < N and j == 0:      # lower wall
                        Ct = (C_n[i,j] - B_j[j]*C[i+1,j] - C_j[j]*C[i-1,j] - D*C[i,j+1]) / (A + D)
                    elif j == M:
                        Ct = (C_n[i,j] - C_j[j]*C[i-1,j] - D*C[i,j-1]) / (A + B_j[j] + D)
                    else: 
                        Ct = (C_n[i,j] - C_j[j]*C[i-1,j] - D*C[i,j+1]) / (A + B_j[j] + D)
                    C[i,j] = (1-omega)*C_old[i,j] + omega*Ct
            k += 1
            eps = np.max(np.abs(C - C_old)) / np.max(np.abs(C)) 
            if eps < tol: 
                break
        t += Delta_t_star
        iters.append(k)
        if abs(t - 0.25) < 1e-9:
            C_025 = C.copy()
        count += 1
    runtime = time.perf_counter() - t0
    return C_025, C, runtime, iters, X, Y 

results = []
for Nx, My in [(50,10), (100,20), (200,40), (400,80)]:
    
    C_025, C_end, runtime, iters, X, Y = solve(Nx, My, Pe=1, Delta_t_star=0.005)
    results.append((Nx, My, C_025, runtime, X))
    print(Nx, My, runtime)

# Save results so the plots can be redone without re-running the solver
with open(os.path.join(FIG_DIR, "T2_results.pkl"), "wb") as f:
    pickle.dump(results, f)
# To reload later: results = pickle.load(open(os.path.join(FIG_DIR, "T2_results.pkl"), "rb"))

h = [5/Nx for Nx, My, C, rt, X in results]
runtimes = [rt for Nx, My, C, rt, X in results]

# 1. Contour plot for each grid at t* = 0.25
fig, axes = plt.subplots(len(results), 1, figsize=(8, 2.2*len(results)))
for ax, (Nx, My, C, rt, X) in zip(axes, results):
    Yg = np.meshgrid(np.linspace(0, 5, Nx+1), np.linspace(-0.5, 0.5, My+1), indexing='ij')[1]
    cs = ax.contourf(X, Yg, C, levels=20)
    fig.colorbar(cs, ax=ax)
    ax.set_title(f"{Nx} x {My}, t* = 0.25"); ax.set_aspect('equal')
    ax.set_ylabel("y*")
axes[-1].set_xlabel("x*")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "T2_contours.png"), dpi=200, bbox_inches="tight"); plt.show()

plt.figure()
for Nx, My, C, rt, X in results:
    plt.plot(X[:, My//2], C[:, My//2], label=f"{Nx} x {My}")
plt.xlabel("x*"); plt.ylabel("C*(x*, 0, 0.25)"); plt.legend(); plt.grid(True)
plt.savefig(os.path.join(FIG_DIR, "T2_centreline.png"), dpi=200, bbox_inches="tight"); plt.show()

# 3. Relative difference E for each successive pair (eq. 14)
E_vals, h_fine = [], []
for (Nc, Mc, Cc, _, _), (Nf, Mf, Cf, _, _) in zip(results[:-1], results[1:]):
    cc = Cc[:, Mc//2]          # coarse centreline
    cf = Cf[::2, Mf//2]        # fine centreline at the coarse nodes
    E = np.sum(np.abs(cf - cc)) / np.sum(np.abs(cf)) * 100
    E_vals.append(E); h_fine.append(5/Nf)
    print(f"{Nc}x{Mc} vs {Nf}x{Mf}: E = {E:.3f} %")

# 4a. E against fine-grid spacing
plt.figure()
plt.loglog(h_fine, E_vals, 'o-')
plt.xlabel("h* (finer grid)"); plt.ylabel("E (%)"); plt.grid(True, which='both')
plt.savefig(os.path.join(FIG_DIR, "T2_E_vs_h.png"), dpi=200, bbox_inches="tight"); plt.show()

# 4b. Run time against h*
plt.figure()
plt.loglog(h, runtimes, 's-')
plt.xlabel("h*"); plt.ylabel("Computational time to t* = 1 (s)"); plt.grid(True, which='both')
plt.savefig(os.path.join(FIG_DIR, "T2_time_vs_h.png"), dpi=200, bbox_inches="tight"); plt.show()

# Summary table for the report
print(pd.DataFrame({"grid": [f"{n}x{m}" for n, m, *_ in results], "h*": h, "time (s)": runtimes}))