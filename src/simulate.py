"""Run the original thesis experiments and the additional maze benchmarks."""
import argparse
import csv
import os
import time
import json
from pathlib import Path
from functools import partial
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fem import Mesh, Mesh1D, build_stencil, feyn_bwd
from solver import solve_mfrsb
from utils import (
    PLOT_STYLE, DENSITY_CMAP,
    build_maze_mesh, compute_empirical_sw2,
    compute_diagnostics,
    path_sim,
    save_convergence_plot,
    save_density_animation2d,
    save_density_snapshot2d,
    save_particle_animation2d,
    save_particle_snapshot2d,
)



# def run_circle_obs_fig(config: Config, save_result=False, num_particle=30, n_snapshot=6):
    
#     logger = Experiment(config.name_path)

#     bound=(0, 2, 0, 1)
#     circles= [((.9, .5), .4)]
#     rounded_rects=[]
#     nodes0, eles0 = build_dom_example(
#         bound, circles, rounded_rects,
#         h_min=config.h_min, h_max=config.h_max
#     )

#     dom = DOMobs1(3, bound, circles, rounded_rects)
#     mesh = Mesh(nodes0, eles0, dom)
#     E0 = Ekern(nodes0, gamma=config.gamma, sigma=config.sigma)

#     def _make_marg(nodes, mass):
#         x, y = nodes.T
        
#         g1 = np.exp(-((x - 0.35) ** 2 + (y - 0.30) ** 2) / (2.0 * 0.08 ** 2))
#         g2 = np.exp(-((x - 0.35) ** 2 + (y - 0.70) ** 2) / (2.0 * 0.08 ** 2))
#         mu0= 0.5 * (g1 + g2) + 1e-12
        
#         dx = np.maximum(0., np.maximum(1.5-x, x-1.8))
#         dy = np.maximum(0., np.maximum(.35-y, y-.85))
#         muT = np.exp(-(dx**2 + dy**2) / (2.*.05**2)) + 1e-12
        
#         return mu0 / np.sum(mass*mu0), muT / np.sum(mass*muT)
    
    
#     solution = solve_mfrsb(mesh, E0, SLStenc0, config, _make_marg, logger) 
    
#     if save_result:
#         box = [(1.5, 1.8, 0.35, 0.85)]
#         trajs, max_penetration = path_sim(mesh, solution, num_particle, 3, config.seed)
#         save_snapshot2d(mesh, solution, 
#                         os.path.join(config.name_path, "snapshot.png"),
#                         trajs, box, n_snapshot, "MFRSB with Circular Obs")
#         logger.save_sol("solution_circle", mesh, solution, trajs, box)
        
#     return solution, logger

### 1-dim illusttrative case, with disconnected domain and blockage between two marginals (no solution)

# def run_mz_obs_fig(config: Config, save_result=True, num_particle=200, n_snapshot=20):
    
#     logger = Experiment(config.name_path)

#     bound = (0.0, 3.0, 0.0, 1.2)
    
#     circles = [
#         ((0.60, 0.32), 0.10),
#         ((0.60, 0.88), 0.10)
#     ]

#     rounded_rects = [
#         (0.98, 1.24, -0.20, 0.82, 0.08),
#         (1.52, 1.78,  0.38, 1.40, 0.08),
#         (2.06, 2.32,  0.35, 0.85, 0.08)
#     ]
#     nodes0, eles0 = build_dom_example(
#         bound, circles, rounded_rects,
#         h_min=config.h_min, h_max=config.h_max
#     )

#     dom = DOMobs1(3, bound, circles, rounded_rects)
#     mesh = Mesh(nodes0, eles0, dom)
#     E0 = Ekern(nodes0, gamma=config.gamma, sigma=config.sigma)

#     def _make_marg(nodes, mass):
#         x, y = nodes[:, 0], nodes[:, 1]
            
#         # Source marginal mu_0: Tri-modal Gaussian cluster near the entrance
#         s0 = 0.075
#         g1 = np.exp(-((x - 0.28)**2 + (y - 0.28)**2) / (2.0 * s0**2))
#         g2 = np.exp(-((x - 0.28)**2 + (y - 0.60)**2) / (2.0 * s0**2))
#         g3 = np.exp(-((x - 0.28)**2 + (y - 0.92)**2) / (2.0 * s0**2))
#         mu0 = (g1 + g2 + g3) / 3.0 + 1e-12
#         mu0 /= np.sum(mass * mu0)
        
#         # Target marginal mu_T: Bi-modal split target past the final baffle
#         sT = 0.055
#         dx = np.maximum(0.0, np.maximum(2.55 - x, x - 2.85))
#         dy_bot = np.maximum(0.0, np.maximum(0.12 - y, y - 0.42))
#         dy_top = np.maximum(0.0, np.maximum(0.78 - y, y - 1.08))
        
#         muT = 0.5 * (
#             np.exp(-(dx**2 + dy_bot**2) / (2.0 * sT**2)) +
#             np.exp(-(dx**2 + dy_top**2) / (2.0 * sT**2))
#         ) + 1e-12
#         muT /= np.sum(mass * muT)
            
#         return mu0, muT

    
#     solution = solve_mfrsb(mesh, E0, SLStenc0, config, _make_marg, logger) 
    
#     if save_result:
#         box = None
#         trajs, max_penetration = path_sim(mesh, solution, num_particle, 3, config.seed)
#         save_snapshot2d(mesh, solution, 
#                         os.path.join(config.name_path, "snapshot.png"),
#                         trajs, box, n_snapshot, "MFRSB with Mz Obs")
#         logger.save_sol("solution_mz", mesh, solution, trajs, box)
        
#     return solution, logger


########## fig 1 (3by2): snapshot and table 1 (3by2)
def run_trial_0():
    
    def _make_marginal(nodes, mass):
        pass
    
    
    
########## graph 1 (2-subplots). fixed-point, x-axis (n) against |Delta rho^n| y-axis for difference 
# (a) ops split/linear solve (b) stencils

def run_trial_1():
    
    pass 
    



########## table 2: for inc t / inc x / (inc t, inc x) ->0 








########## 1dim case (2by2)



########## fig 3 (2d-plot, 3by2) illustrate 1 dimensional transport plan for 
# kappa= 0, 0.5, 1., gamma=0, 0,5, 1. (density+particle)
# graph: x-axis n teration  (for each params) against (a) FB res (b) log Z, (c) pair L^1, (d) term res etc




# --- 2D Non-Convex Maze Geometry & Marginals ---

MAZE_BOUNDS = (0.0, 3.0, 0.0, 1.2)
MAZE_CIRCLES = [((0.60, 0.32), 0.10), ((0.60, 0.88), 0.10)]
MAZE_RECTS = [
    (0.98, 1.24, -0.20, 0.82, 0.08),
    (1.52, 1.78,  0.38, 1.40, 0.08),
    (2.06, 2.32,  0.35, 0.85, 0.08),
]


def make_maze_mesh(h_max=0.06):
    # Reuse the exact Gmsh triangulations behind the figures; other sizes are meshed on demand.
    archive = Path(__file__).with_name("maze_meshes.npz")
    if not np.isfinite(h_max) or h_max <= 0:
        raise ValueError("The requested mesh size must be positive and finite.")
    key = f"h{h_max!s}"
    geometry = json.dumps([MAZE_BOUNDS, MAZE_CIRCLES, MAZE_RECTS])
    nodes = None
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as data:
            if data["geometry"].item() == geometry and key + "_nodes" in data:
                nodes, elements = data[key + "_nodes"], data[key + "_elements"]
    if nodes is None:
        nodes, elements = build_maze_mesh(MAZE_BOUNDS, MAZE_CIRCLES, MAZE_RECTS,
                                          h_min=0.7 * h_max, h_max=h_max)
    mesh = Mesh(nodes, elements, bounds=MAZE_BOUNDS)
    mesh.circles, mesh.rounded_rects = MAZE_CIRCLES, MAZE_RECTS
    return mesh


def make_maze_marginals(nodes, mass):
    x, y = nodes[:, 0], nodes[:, 1]
    mu0 = sum(
        np.exp(-((x - 0.28) ** 2 + (y - yc) ** 2) / (2.0 * 0.075 ** 2))
        for yc in (0.28, 0.60, 0.92)
    ) / 3.0 + 1e-12

    dx = np.maximum(0.0, np.maximum(2.55 - x, x - 2.85))
    dy1 = np.maximum(0.0, np.maximum(0.12 - y, y - 0.42))
    dy2 = np.maximum(0.0, np.maximum(0.78 - y, y - 1.08))
    muT = 0.5 * (
        np.exp(-(dx ** 2 + dy1 ** 2) / (2.0 * 0.055 ** 2))
        + np.exp(-(dx ** 2 + dy2 ** 2) / (2.0 * 0.055 ** 2))
    ) + 1e-12
    return mu0 / np.sum(mass * mu0), muT / np.sum(mass * muT)


# --- Drift & Running Density-Penalization Models ---

def gaussian_gradient(mesh, gamma, sigma):
    # Store one contiguous kernel per coordinate for dense BLAS contractions.
    x = mesh.nodes
    dist2 = sum((x[:, d, None] - x[None, :, d])**2 for d in range(x.shape[1]))
    scale = (gamma / sigma**2) * np.exp(-0.5 * dist2 / sigma**2)
    return [scale * (x[:, d, None] - x[None, :, d]) for d in range(x.shape[1])]


def model_i(mesh, gamma=0.02, sigma=0.35, background=0.08):
    """Gaussian interaction with optional background forcing, in 1D or 2D."""
    grad_E = background * np.cos(mesh.nodes)
    kernels = gaussian_gradient(mesh, gamma, sigma) if gamma else []

    def field_fn(mesh, rho, f, t_grid, kappa):
        shape = (*rho.shape, mesh.nodes.shape[1])
        if not kernels:
            return np.broadcast_to(grad_E, shape), np.zeros_like(rho)
        rho_m = rho * mesh.mass
        q_m = rho_m[:, :, None] * mesh.grad(f)
        b = grad_E + np.stack([rho_m @ K.T for K in kernels], axis=-1)
        V = -sum(q_m[:, :, d] @ K for d, K in enumerate(kernels))
        return b, V

    return field_fn


def model_ii(mesh, lam_c=0.01):
    """Model (ii): Nonlinear circulation + quadratic congestion."""
    sin_x1 = np.sin(mesh.nodes[:, 0])
    v = np.column_stack([0.6 - mesh.nodes[:, 1], mesh.nodes[:, 0] - 1.5])

    def field_fn(mesh, rho, f, t_grid, kappa):
        rho_m = rho * mesh.mass[None, :]
        thA = np.tanh(rho_m @ sin_x1)
        q_m = rho_m[:, :, None] * mesh.grad(f)
        b = (0.15 * thA)[:, None, None] * v[None, :, :]
        N_term = (0.15 * (1.0 - thA ** 2) * np.einsum("tjd,jd->t", q_m, v))[:, None] * sin_x1[None, :]
        V = lam_c * rho - N_term
        return b, V

    return field_fn


def model_iii(mesh):
    """Model (iii): Time-varying density-independent drift."""
    spatial = np.column_stack([np.cos(mesh.nodes[:, 1]), np.sin(mesh.nodes[:, 0])])

    def field_fn(mesh, rho, f, t_grid, kappa):
        b = (0.12 * np.cos(t_grid))[:, None, None] * spatial[None, :, :]
        V = np.zeros_like(rho)
        return b, V

    return field_fn


def model_wall(mesh, gamma=0.02, sigma=0.35, lam_c=0.03, beta_wall=15.0, lam_w=65.0, delta_wall=0.09):
    """Model (iv): Swirl + repulsion + boundary-weighted congestion and wall halo."""
    kernels = gaussian_gradient(mesh, gamma, sigma)
    sin_x1 = np.sin(mesh.nodes[:, 0])
    v = np.column_stack([0.6 - mesh.nodes[:, 1], mesh.nodes[:, 0] - 1.5])
    w_wall = np.exp(-mesh.d_wall / delta_wall)

    def field_fn(mesh, rho, f, t_grid, kappa):
        rho_m = rho * mesh.mass[None, :]
        cos_t = np.cos(np.pi * t_grid)
        thA = np.tanh(rho_m @ sin_x1)
        q_m = rho_m[:, :, None] * mesh.grad(f)
        b = (0.15 * cos_t * thA)[:, None, None] * v[None, :, :] + np.stack([rho_m @ K.T for K in kernels], axis=-1)
        N_swirl = (0.15 * cos_t * (1.0 - thA ** 2) * np.einsum("tjd,jd->t", q_m, v))[:, None] * sin_x1[None, :]
        V = (
            lam_c * (1.0 + beta_wall * w_wall[None, :]) * (rho ** 2)
            + lam_w * w_wall[None, :]
            - (N_swirl + sum(q_m[:, :, d] @ K for d, K in enumerate(kernels)))
        )
        return b, V

    return field_fn


def save_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows, title):
    print(f"\n=== {title} ===")
    cols = list(rows[0].keys())
    header = " | ".join(f"{c:>12s}" for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append(f"{v:12.3e}" if (abs(v) < 1e-2 or abs(v) >= 1e3) and v != 0 else f"{v:12.4f}")
            else:
                vals.append(f"{str(v):>12s}")
        print(" | ".join(vals))


# --- Experiment 1: 2D Maze Benchmark Models ---

def run_benchmark_models(out_dir="results", export_gif=False):
    mesh = make_maze_mesh(h_max=0.06)
    configs = [
        ("Model (i)",    model_i(mesh),    0.12, 0.65),
        ("Model (ii)",   model_ii(mesh),   0.12, 0.65),
        ("Model (iii)",  model_iii(mesh),  0.12, 0.65),
        ("Model (wall)", model_wall(mesh), 0.06, 0.45),
    ]

    rows, histories = [], {}
    for label, fn, kappa, theta in configs:
        print(f"\n>>> Running {label} (N={mesh.N}, M={mesh.M}, kappa={kappa}, theta={theta})")
        sol = solve_mfrsb(
            mesh, fn, make_maze_marginals,
            T=1.0, Nt=50, kappa=kappa, theta=theta, tol=1e-5, N_iter=80, verbose=False,
        )
        trajs, trace_paths, hits = path_sim(mesh, sol, Np=450, substeps=8, n_trace=15, seed=42)
        diag = compute_diagnostics(mesh, sol, trajs=trajs, total_hits=hits)
        rows.append({"Model": label, **diag})
        histories[label] = sol["history"]

        slug = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
        if label == "Model (wall)":
            save_density_snapshot2d(mesh, sol, save_path=f"{out_dir}/density_2x2_{slug}.png", title=label)
            save_particle_snapshot2d(
                mesh, sol, trajs, trace_paths=trace_paths,
                save_path=f"{out_dir}/particles_2x2_{slug}.png", title=label,
            )
        if export_gif:
            save_density_animation2d(mesh, sol, save_path=f"{out_dir}/density_{slug}.gif", fps=12, title=label)
            save_particle_animation2d(
                mesh, sol, trajs, trace_paths=trace_paths,
                save_path=f"{out_dir}/particles_{slug}.gif", fps=12, title=label,
            )

    save_convergence_plot(histories, f"{out_dir}/convergence_models_bw.png")
    save_csv(rows, f"{out_dir}/table1_models.csv")
    print_table(rows, "Experiment 1: 2D Maze Benchmark Models")


# --- Experiment 2: Operator Splitting & Quadrature Stencil Comparison ---

def run_splitting_quadrature(out_dir="results"):
    mesh = make_maze_mesh(h_max=0.06)
    fn = model_ii(mesh)
    # Reference solution: fine Nt=160 with Strang + gh9
    ref = solve_mfrsb(
        mesh, fn, make_maze_marginals,
        T=1.0, Nt=160, kappa=0.12, theta=0.65, tol=1e-6, N_iter=80,
        splitting="strang", stencil="gh9", verbose=False,
    )

    cases = [
        ("strang", "gh9"),
        ("lie",    "gh9"),
        ("strang", "axial5"),
        ("strang", "axial4"),
        ("strang", "mc_adpt"),
    ]
    rows = []
    for split, quad in cases:
        sol = solve_mfrsb(
            mesh, fn, make_maze_marginals,
            T=1.0, Nt=40, kappa=0.12, theta=0.65, tol=1e-5, N_iter=80,
            splitting=split, stencil=quad, mc_samples=32, verbose=False,
        )
        # Compare against reference at t = 0.25, 0.50, 0.75, 1.00
        err_l1 = max(
            float(mesh.mass @ np.abs(sol["rho"][int(f * 40)] - ref["rho"][int(f * 160)]))
            for f in (0.25, 0.50, 0.75, 1.00)
        )
        diag = compute_diagnostics(mesh, sol)
        tag = f"{split}+{quad}"
        rows.append({"Scheme": tag, "ref_L1_err": err_l1, **diag})

    save_csv(rows, f"{out_dir}/table_splitting_quad.csv")
    print_table(rows, "Experiment 2: Splitting & Quadrature Comparison (Model ii, Nt=40)")


# --- Relaxation Parameter (theta) Sensitivity ---

def run_theta_sweep(out_dir="results"):
    mesh = make_maze_mesh(h_max=0.06)
    fn = model_ii(mesh)
    thetas = [0.35, 0.50, 0.65, 0.80, 1.00]
    rows, histories = [], {}

    for th in thetas:
        sol = solve_mfrsb(
            mesh, fn, make_maze_marginals,
            T=1.0, Nt=50, kappa=0.12, theta=th, tol=1e-5, N_iter=80, verbose=False,
        )
        diag = compute_diagnostics(mesh, sol)
        rows.append({"theta": th, **diag})
        histories[rf"$\theta={th:.2f}$"] = sol["history"]

    save_convergence_plot(histories, f"{out_dir}/ablation_theta_bw.png")
    save_csv(rows, f"{out_dir}/table_theta_sweep.csv")
    print_table(rows, "Relaxation Damping Sweep (Model ii)")



# Thesis maze, frozen-field studies and reflecting-interval experiments.
ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
OUT = ROOT / "results"


def history_rows(history):
    return [dict(zip(history.keys(), values)) for values in zip(*history.values())]


def run_maze(model="all", mesh_size=None, nt=None, iterations=None):
    size = 0.06 if mesh_size is None else mesh_size
    nt = 50 if nt is None else nt
    iterations = 40 if iterations is None else iterations
    mesh = make_maze_mesh(size)
    names = {"convolution": model_i, "nonlinear": model_ii, "independent": model_iii}
    selected = list(names) if model == "all" else [model]
    summaries, iters = [], []
    for name in selected:
        sol = solve_mfrsb(mesh, names[name](mesh), make_maze_marginals,
                          Nt=nt, N_iter=iterations, initialize_endpoints=True, scaling_tol=1e-5,
                          verbose=False)
        hist = history_rows(sol["history"])
        trajs, _, hits = path_sim(mesh, sol, Np=1600, substeps=8, seed=991, n_trace=0, antithetic=False)
        if name == "convolution":
            save_density_snapshot2d(mesh, {**sol, "rho": sol["p"]},
                                    save_path=FIG / "fig1_density.png")
            save_particle_snapshot2d(mesh, sol, trajs[:, ::4], trace_paths=trajs[:, :8],
                                     save_path=FIG / "fig1_particles.png", tail_frac=1.0)
        energy = 0.5 * (sol["p"] * np.sum(sol["opt_alpha"]**2, axis=-1)) @ mesh.mass
        if name == "nonlinear":
            energy += 0.005 * (sol["p"]**2 @ mesh.mass)
        action = sol["dt"] * (0.5 * (energy[0] + energy[-1]) + energy[1:-1].sum())
        last = hist[-1]
        summary = dict(model=name, status=sol["status"], n=last["n"], h_req=size, h_max=mesh.h_max,
                       nodes=mesh.N, triangles=mesh.M, Nt=nt, action=action, solve_s=last["cpu_time"],
                       particle_sw2=compute_empirical_sw2(trajs[-1], mesh.nodes, mesh.mass, sol["muT"]),
                       outside=int(np.sum(mesh.finder(*trajs[-1].T) < 0)), hits=hits,
                       raw_l1=last["drho_raw_l1"], damped_l1=last["drho_l1"],
                       damped_inf=last["drho_inf"], terminal_l1=last["muT_l1"])
        summaries.append(summary)
        columns = ("n", "drho_l1", "q_n", "muT_l1", "sw2_T")
        iters.extend({"model": name, **{key: row[key] for key in columns}} for row in hist)
        print_table([summary], f"Thesis maze / {name}")
        print_table([{k: row[k] for k in columns}
                     for row in hist if row["n"] in (1, 2, 3, 5, 10, 15, 20, 25, last["n"])],
                    "Fixed-point iterates")
    suffix = "" if model == "all" else "_" + model
    save_csv(summaries, OUT / f"thesis_maze{suffix}.csv")
    save_csv(iters, OUT / f"thesis_iterates{suffix}.csv")


def solve_frozen(mesh, nt, kappa=0.12, splitting="strang", stencil="gh9", seed=555):
    dt = 1.0 / nt
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    b = np.column_stack([np.cos(y), np.sin(x)])
    # Time-modulated reaction for comparing endpoint weights.
    t_grid = np.linspace(0.0, 1.0, nt + 1)
    r_spatial = np.sin(x) * np.cos(y)
    phi_T = 1.0 + np.cos(y) * np.cos(x)
    f = np.log(phi_T).copy()

    op = build_stencil(mesh, b, dt, kappa, stencil, 32, seed)
    for k in range(nt - 1, -1, -1):
        rk = (1.0 + 0.5 * np.cos(np.pi * t_grid[k])) * r_spatial
        rk1 = (1.0 + 0.5 * np.cos(np.pi * t_grid[k + 1])) * r_spatial
        if splitting == "strang":
            f = 0.5 * dt * rk + feyn_bwd(op, f + 0.5 * dt * rk1)
        else:
            f = feyn_bwd(op, f + dt * rk1)

    phi_0 = np.exp(f)
    grad_phi_0 = mesh.grad(phi_0)
    return phi_0, grad_phi_0


def eval_errors_on_ref(mesh_c, phi_c, grad_c, mesh_ref, phi_ref, grad_ref):
    ids = mesh_c.finder(*mesh_ref.nodes.T)
    mask = ids >= 0
    idx, w = mesh_c.interp(mesh_ref.nodes[mask])

    phi_interp = np.sum(phi_c[idx] * w, axis=1)
    grad_interp = np.sum(grad_c[idx] * w[:, :, None], axis=1)

    m_ref = mesh_ref.mass[mask]
    m_scale = mesh_ref.mass.sum() / m_ref.sum()

    diff_phi = np.abs(phi_interp - phi_ref[mask])
    err_inf = float(np.max(diff_phi))
    err_2 = float(np.sqrt(m_scale * np.sum(m_ref * diff_phi ** 2)))

    diff_grad_sq = np.sum((grad_interp - grad_ref[mask]) ** 2, axis=1)
    err_grad_2 = float(np.sqrt(m_scale * np.sum(m_ref * diff_grad_sq)))
    return err_inf, err_2, err_grad_2

def run_frozen():
    fine = make_maze_mesh(0.035)
    ref = {nt: solve_frozen(fine, nt) for nt in (160, 320, 640)}
    mesh_045 = make_maze_mesh(0.045)
    temporal = np.sqrt(fine.mass @ (ref[320][0] - ref[640][0])**2)
    _, spatial, _ = eval_errors_on_ref(mesh_045, *solve_frozen(mesh_045, 320), fine, *ref[320])
    save_csv([dict(h_req=0.035, h_max=fine.h_max, nodes=fine.N, ref_time_l2=temporal,
                   ref_space_l2=spatial)], OUT / "frozen_reference.csv")
    cases = {
        "temporal": [(0.035, nt) for nt in (5, 10, 20, 40, 80, 120, 160, 240, 360)],
        "spatial": [(h, 160) for h in (0.18, 0.13, 0.09, 0.06, 0.045)],
        "coupled": [(0.18, 12), (0.13, 20), (0.09, 32), (0.06, 55)],
    }
    reference_steps = {"temporal": 640, "spatial": 160, "coupled": 320}
    rows = []
    for kind, levels in cases.items():
        prev_err = prev_scale = None
        p_ref, g_ref = ref[reference_steps[kind]]
        for h, nt in levels:
            m = fine if kind == "temporal" else make_maze_mesh(h)
            tic = time.perf_counter()
            p, g = solve_frozen(m, nt)
            elapsed = time.perf_counter() - tic
            if m is fine:
                err_inf = np.abs(p - p_ref).max()
                err = np.sqrt(m.mass @ (p - p_ref)**2)
                err_grad = np.sqrt(m.mass @ np.sum((g - g_ref)**2, axis=1))
                overlap = m.N
            else:
                err_inf, err, err_grad = eval_errors_on_ref(m, p, g, fine, p_ref, g_ref)
                overlap = np.count_nonzero(m.finder(*fine.nodes.T) >= 0)
            scale = 1/nt if kind == "temporal" else m.h_max
            eoc = np.log(err / prev_err) / np.log(scale / prev_scale) if prev_err is not None else np.nan
            rows.append(dict(sweep=kind, Nt=nt, dt=1/nt, h_req=h, h_max=m.h_max, nodes=m.N,
                             overlap_nodes=overlap, err_inf=err_inf, err_l2=err, grad_l2=err_grad,
                             EOC=eoc, solve_s=elapsed))
            prev_scale, prev_err = scale, err
    save_csv(rows, OUT / "frozen_refinement.csv")
    print_table(rows, "Frozen-field refinement")


def run_stencils():
    rows = []
    print("Frozen splitting and quadrature comparison")
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")

    # (a) Temporal Splitting (Lie vs Strang) + O(h^2/dt) secular dissipation on coarse vs fine mesh
    mesh_coarse = make_maze_mesh(0.11)
    mesh_fine = make_maze_mesh(0.04)
    p_ref_f, g_ref_f = solve_frozen(mesh_fine, 320, splitting="strang")

    nts = [5, 10, 20, 40, 80, 160]
    dts = [1.0 / n for n in nts]

    for method, ls, mk in [("strang", "-", "o"), ("lie", "--", "s")]:
        errs_fine = []
        for nt in nts:
            p, _ = solve_frozen(mesh_fine, nt, splitting=method)
            errs_fine.append(float(np.sqrt(mesh_fine.mass @ ((p - p_ref_f) ** 2))))
        rows.extend(dict(panel="splitting", method=method, h_req=0.04, Nt=n, err_l2=e)
                    for n, e in zip(nts, errs_fine))
        axs[0].loglog(dts, errs_fine, ls=ls, marker=mk, ms=4, lw=1.1, label=f"{method.capitalize()} ($h=0.04$)")

    # Compare coarse-grid fields with the fine reference over common nodes.
    errs_coarse = []
    for nt in nts:
        p_c, g_c = solve_frozen(mesh_coarse, nt, splitting="strang")
        _, e2, _ = eval_errors_on_ref(mesh_coarse, p_c, g_c, mesh_fine, p_ref_f, g_ref_f)
        errs_coarse.append(e2)
    rows.extend(dict(panel="splitting", method="strang", h_req=0.11, Nt=n, err_l2=e)
                for n, e in zip(nts, errs_coarse))
    axs[0].loglog(dts, errs_coarse, ls="-.", marker="^", ms=4, lw=1.1, color="#222222", label=r"Strang ($h=0.11$)")

    axs[0].set(
        xlabel=r"Time step $\Delta t$",
        ylabel=r"$\mathrm{err}_2(\varphi)$",
        title="(a) Lie and symmetric splitting",
    )
    axs[0].legend(frameon=False, fontsize=7.5)
    axs[0].grid(True, which="both", ls=":", alpha=0.5)

    # (b) Quadrature Stencils: L2 discrepancy vs GH9 across dt
    mesh_s = make_maze_mesh(0.07)
    nts_s = [10, 20, 40, 80, 160]
    dts_s = [1.0 / n for n in nts_s]
    for stencil, ls, mk in [("axial4", ":", "^"), ("axial5", "-.", "d"), ("mc", "--", "x")]:
        errs_st = []
        for nt in nts_s:
            p_gh9, _ = solve_frozen(mesh_s, nt, stencil="gh9")
            p_st, _ = solve_frozen(mesh_s, nt, stencil=stencil)
            errs_st.append(float(np.sqrt(mesh_s.mass @ ((p_st - p_gh9) ** 2))))
        rows.extend(dict(panel="stencil", method=stencil, h_req=0.07, Nt=n, err_l2=e)
                    for n, e in zip(nts_s, errs_st))
        axs[1].loglog(dts_s, errs_st, ls=ls, marker=mk, ms=4, lw=1.1, label=f"{stencil.upper()} vs GH9")

    axs[1].set(
        xlabel=r"Time step $\Delta t$",
        ylabel=r"$\|\varphi_{\mathrm{stencil}} - \varphi_{\mathrm{GH9}}\|_{L^2}$",
        title="(b) Quadrature Stencil Discrepancy",
    )
    axs[1].legend(frameon=False, fontsize=7.5)
    axs[1].grid(True, which="both", ls=":", alpha=0.5)

    fig.savefig(FIG / "fig2_splitting_stencils.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG / 'fig2_splitting_stencils.png'}")
    save_csv(rows, OUT / "frozen_splitting_stencils.csv")


def sample_interval(x, density, count, rng):
    widths = np.diff(x)
    element_mass = 0.5 * (density[1:] + density[:-1]) * widths
    ids = rng.choice(len(widths), count, p=element_mass / element_mass.sum())
    right_probability = density[ids+1] / (density[ids] + density[ids+1])
    right = rng.random(count) < right_probability
    root = np.sqrt(rng.random(count))
    fraction = np.where(right, root, 1.0 - root)
    return x[ids] + widths[ids] * fraction


def sim_1d_paths(xx, sol, kap, n_paths=12, seed=765):
    rng = np.random.default_rng(seed)
    nt = len(sol["rho"]) - 1
    paths = np.empty((nt + 1, n_paths))
    paths[0] = sample_interval(xx, sol["mu0"], n_paths, rng)
    vel = sol["b"][:, :, 0] + np.sqrt(2.0 * kap) * sol["opt_alpha"][:, :, 0]
    sub = 20
    dt_sub = sol["dt"] / sub
    for k in range(nt):
        p = paths[k].copy()
        for q in range(sub):
            v = (1.0 - q / sub) * vel[k] + (q / sub) * vel[k + 1]
            p += np.interp(p, xx, v) * dt_sub + np.sqrt(2.0 * kap * dt_sub) * rng.normal(size=n_paths)
            p = 1.0 - np.abs((p + 1.0) % 4.0 - 2.0)
        paths[k + 1] = p
    return paths


def interval_bridge(mesh, marginals, nt, kappa, gamma, sigma, theta, budget, tol=1e-5):
    # Keep the original interval summation order for diagnostics at roundoff scale.
    diff = mesh.nodes[:, None] - mesh.nodes[None]
    kernel = gamma * np.exp(-0.5 * np.sum(diff**2, axis=-1) / sigma**2)
    derivative = -(diff / sigma**2) * kernel[:, :, None]

    def fields(mesh, rho, f, times, diffusion):
        grad = mesh.grad(f)
        b = -np.einsum("ijd,tj->tid", derivative, rho * mesh.mass)
        V = np.einsum("jid,tjd,j->ti", derivative, rho[:, :, None] * grad, mesh.mass)
        return b, V

    return solve_mfrsb(mesh, fields, marginals,
                       Nt=nt, kappa=kappa, theta=theta, tol=tol, scaling_tol=1e-5,
                       N_iter=budget, initialize_endpoints=True, verbose=False)


def run_intervals():
    print("One-dimensional bridges and convergence diagnostics")
    rows = []
    m1d = Mesh1D(181)
    xx = m1d.nodes[:, 0]
    nt = 80
    tt = np.linspace(0.0, 1.0, nt + 1)

    # Multimodal crossing marginals: bimodal asymmetric source -> trimodal target
    def marg_1d_crossing(nodes, mass):
        x = nodes[:, 0]
        a = (
            0.65 * np.exp(-((x + 0.65) ** 2) / (2.0 * 0.06 ** 2))
            + 0.35 * np.exp(-((x - 0.45) ** 2) / (2.0 * 0.07 ** 2))
            + 1e-12
        )
        b = (
            0.40 * np.exp(-((x - 0.72) ** 2) / (2.0 * 0.05 ** 2))
            + 0.35 * np.exp(-((x + 0.10) ** 2) / (2.0 * 0.06 ** 2))
            + 0.25 * np.exp(-((x + 0.75) ** 2) / (2.0 * 0.05 ** 2))
            + 1e-12
        )
        return a / (mass @ a), b / (mass @ b)

    fig_diag, axs_diag = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained")

    regimes_4 = [
        (0.12, 0.0, 0.85, "-", "o", r"$\kappa=0.12, \gamma=0.0$ (Pure SB)"),
        (0.012, 0.0, 0.85, "--", "s", r"$\kappa=0.012, \gamma=0.0$ (Low Diffusion)"),
        (0.04, 0.60, 0.75, "-.", "^", r"$\kappa=0.04, \gamma=+0.60$ (Strong Repulsion)"),
        (0.015, -0.35, 0.85, ":", "d", r"$\kappa=0.015, \gamma=-0.35$ (Attractive)"),
    ]

    for kap, gam, th, ls, mk, label in regimes_4:
        sol = interval_bridge(m1d, marg_1d_crossing, nt, kap, gam, 0.22, th, 55, 1e-7)
        hist = sol["history"]
        rows.append(dict(set="representative", kappa=kap, gamma=gam, sigma=0.22, theta=th,
                         status=sol["status"], n=hist["n"][-1], terminal_l1=hist["muT_l1"][-1],
                         log_scale=hist["dfT_inf"][-1]))
        ns = hist["n"]
        axs_diag[0].semilogy(ns, hist["drho_raw_l1"], ls=ls, marker=mk, markevery=6, ms=4, lw=1.0, label=label)
        axs_diag[1].semilogy(ns, np.maximum(hist["dfT_inf"], 1e-16), ls=ls, marker=mk, markevery=6, ms=4, lw=1.0, label=label)

    titles = [
        ("(a) Successive pair increment", r"$\|p^n-p^{n-1}\|_{*,1}$"),
        ("(b) Terminal log-scaling increment", r"$\|\Delta\log s^n\|_{\infty}$"),
    ]
    for ax, (t_str, y_str) in zip(axs_diag.flat, titles):
        ax.set(title=t_str, xlabel="Iteration $n$", ylabel=y_str)
        ax.grid(True, ls=":", alpha=0.5)
    handles, labels = axs_diag[0].get_legend_handles_labels()
    fig_diag.legend(handles, labels, loc="outside lower center", ncols=2)
    fig_diag.savefig(FIG / "interval_convergence.png", dpi=240, bbox_inches="tight")
    plt.close(fig_diag)

    # Compare six settings on a common density scale.
    fig_5, axs_5 = plt.subplots(3, 2, figsize=(8.6, 7.2), layout="constrained", sharex=True, sharey=True)
    extreme_6 = [
        (0.004, 0.0, r"(a) Vanishing Noise ($\kappa=0.004, \gamma=0$)"),
        (0.25, 0.0, r"(b) High Noise ($\kappa=0.25, \gamma=0$)"),
        (0.015, 0.80, r"(c) Strong Repulsion ($\kappa=0.015, \gamma=+0.80$)"),
        (0.015, -0.30, r"(d) Cohesive Attraction ($\kappa=0.015, \gamma=-0.30$)"),
        (0.005, 0.65, r"(e) Low Noise + Repulsion ($\kappa=0.005, \gamma=+0.65$)"),
        (0.08, -0.45, r"(f) Diffusive Aggregation ($\kappa=0.08, \gamma=-0.45$)"),
    ]

    density_artists = []
    for idx, (kap, gam, title_str) in enumerate(extreme_6):
        sol = interval_bridge(m1d, marg_1d_crossing, nt, kap, gam, 0.20, 0.65, 45)
        hist = sol["history"]
        rows.append(dict(set="extreme", kappa=kap, gamma=gam, sigma=0.20, theta=0.65,
                         status=sol["status"], n=hist["n"][-1], terminal_l1=hist["muT_l1"][-1],
                         log_scale=hist["dfT_inf"][-1]))
        paths = sim_1d_paths(xx, sol, kap, n_paths=14, seed=900 + idx)

        ax = axs_5.flat[idx]
        vmax = float(np.percentile(sol["p"], 99.0))
        pcm = ax.pcolormesh(xx, tt, sol["p"], shading="gouraud", cmap=DENSITY_CMAP, vmin=0.0, vmax=vmax)
        density_artists.append(pcm)
        for j in range(14):
            ax.plot(paths[:, j], tt, color="black", lw=0.65, alpha=0.75)
            ax.scatter(paths[0, j], 0.0, facecolors="white", edgecolors="black", linewidths=0.45, marker="o", s=8, zorder=5)
            ax.scatter(paths[-1, j], 1.0, color="#222222", marker="^", s=8, zorder=5)
        ax.set_title(title_str + "\n" + sol["status"], fontsize=8.5)
        if idx in (4, 5):
            ax.set_xlabel(r"Space $x \in [-1, 1]$")
        if idx % 2 == 0:
            ax.set_ylabel(r"Time $t \in [0, 1]$")

    vmax = max(artist.get_clim()[1] for artist in density_artists)
    for artist in density_artists:
        artist.set_clim(0, vmax)
    fig_5.colorbar(pcm, ax=axs_5, label=r"Density $\rho(t, x)$", shrink=0.75, pad=0.02)
    fig_5.savefig(FIG / "interval_transport.png", dpi=240, bbox_inches="tight")
    plt.close(fig_5)
    save_csv(rows, OUT / "interval_regimes.csv")
    print_table(rows, "Reflected interval regimes")


def write_manuscript_tables(directory):
    """Write the rows used by main.tex from the completed default CSVs."""
    def read(name):
        with (directory / (name + ".csv")).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def number(x, places=2):
        value = float(x)
        return f"{value:.{places}f}" if np.isfinite(value) else "---"

    def sci(x):
        mantissa, exponent = f"{float(x):.2e}".split("e")
        return rf"${mantissa}\times 10^{{{int(exponent)}}}$"

    def line(*cells):
        return " & ".join(map(str, cells)) + r" \\"

    def heading(n, label):
        return rf"\multicolumn{{{n}}}{{l}}{{\emph{{{label}}}}} \\"

    tables = {}
    rows = []
    iters = read("thesis_iterates")
    for label, model in zip(("(i) Convolution and forcing", "(ii) Circulation and congestion",
                             "(iii) Prescribed drift"), read("thesis_maze")):
        name = model["model"]
        rows += [heading(5, label + rf"\quad $J_h={number(model['action'], 3)}$, "
                         + rf"particle $\mathrm{{SW}}_2={number(model['particle_sw2'], 4)}$, "
                         + f"solve {number(model['solve_s'])} s"), r"\midrule"]
        selected = {1, 2, 3, 5, 10, int(model["n"])}
        for r in iters:
            if r["model"] == name and int(r["n"]) in selected:
                rows.append(line(r["n"], sci(r["drho_l1"]), number(r["q_n"], 3),
                                 sci(r["muT_l1"]), sci(r["sw2_T"])))
        rows.append(r"\midrule")
    tables["MazeRows"] = rows[:-1]

    rows = []
    frozen = read("frozen_refinement")
    for kind, title in (("temporal", "Temporal refinement"), ("spatial", "Spatial refinement"),
                        ("coupled", "Coupled refinement")):
        rows.append(heading(8, title))
        for r in frozen:
            if r["sweep"] == kind:
                rows.append(line(number(r["dt"], 4), number(r["h_max"], 4), r["nodes"],
                                 sci(r["err_inf"]), sci(r["err_l2"]), sci(r["grad_l2"]),
                                 number(r["EOC"]), number(r["solve_s"])))
        rows.append(r"\midrule")
    tables["FrozenRows"] = rows[:-1]

    rows = []
    for r in read("table1_models"):
        name = r["Model"].removeprefix("Model ")
        rows.append(line(name, r["iters"], sci(r["muT_l1"]), number(r["q_asymp"], 3),
                         number(r["j_kin"]), number(r["bl_mass"], 3), number(r["bounces_per_part"], 2),
                         number(r["part_sw2_T"], 4)))
    tables["WallRows"] = rows

    rows = []
    for r in read("table_splitting_quad"):
        split, quad = r["Scheme"].split("+")
        quad = "MC32" if quad == "mc_adpt" else quad.upper()
        rows.append(line(split.capitalize(), quad, r["iters"], number(r["ref_L1_err"], 6),
                         sci(r["muT_l1"]), number(r["j_kin"]), number(r["cpu_time"])))
    tables["SchemeRows"] = rows

    tables["ThetaRows"] = [
        line(number(r["theta"]), r["iters"], number(r["q_asymp"], 3), sci(r["drho_l1"]),
             sci(r["muT_l1"]), number(r["cpu_time"])) for r in read("table_theta_sweep")
    ]
    content = ["% Generated from the simulation CSVs by simulate.py."]
    for name, body in tables.items():
        content.extend([rf"\newcommand{{\MFR{name}}}{{%", *body, "}"])
    (directory / "manuscript_tables.tex").write_text("\n".join(content) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Reproduce the thesis figures and additional MF-RSB runs.")
    parser.add_argument("--exp", "--trial", dest="experiment", default="all",
                        choices=["all", "maze", "frozen", "stencils", "1d",
                                 "models", "ablation", "theta", "tables"])
    parser.add_argument("--model", default="all", choices=["all", "convolution", "nonlinear", "independent"])
    parser.add_argument("--mesh-size", type=float, help="Override the thesis maze mesh size.")
    parser.add_argument("--nt", type=int, help="Override the thesis maze time steps.")
    parser.add_argument("--iterations", type=int, help="Override the thesis maze iteration budget.")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Directory for CSVs and added plots.")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures", help="Directory used by the thesis figures.")
    parser.add_argument("--gif", action="store_true", help="Also generate animations for the four benchmark models.")
    args = parser.parse_args()
    global OUT, FIG
    OUT, FIG = args.out.resolve(), args.figures.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    runs = [
        ("maze", partial(run_maze, args.model, args.mesh_size, args.nt, args.iterations)),
        ("frozen", run_frozen), ("stencils", run_stencils), ("1d", run_intervals),
        ("models", partial(run_benchmark_models, OUT, args.gif)),
        ("ablation", partial(run_splitting_quadrature, OUT)),
        ("theta", partial(run_theta_sweep, OUT))
    ]
    for name, run in runs:
        if args.experiment in ("all", name):
            print(f"Running {name}", flush=True)
            with threadpool_limits(limits=1, user_api="blas"), plt.rc_context(PLOT_STYLE):
                run()
    if args.experiment in ("all", "tables") and args.model == "all":
        write_manuscript_tables(OUT)


if __name__ == "__main__":
    main()

