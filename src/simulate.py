import time
from pathlib import Path
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fem import Mesh, Mesh1D, build_stencil, feyn_bwd
from solver import solve_mfrsb
from utils import (PLOT_STYLE, DENSITY_CMAP, build_maze_mesh, compute_empirical_sw2,
                   contraction, kinetic, path_sim, snapshots, save_convergence_plot)

OUT = Path(__file__).resolve().parent / "results"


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


MAZE_BOUNDS = (0.0, 3.0, 0.0, 1.2)
MAZE_CIRCLES = [((0.60, 0.32), 0.10), ((0.60, 0.88), 0.10)]
MAZE_RECTS = [
    (0.98, 1.24, -0.20, 0.82, 0.08),
    (1.52, 1.78,  0.38, 1.40, 0.08),
    (2.06, 2.32,  0.35, 0.85, 0.08),
]


def make_maze_mesh(h_max=0.06):
    if not np.isfinite(h_max) or h_max <= 0:
        raise ValueError("The requested mesh size must be positive and finite.")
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
    x = mesh.nodes
    dist2 = sum((x[:, d, None] - x[None, :, d])**2 for d in range(x.shape[1]))
    scale = (gamma / sigma**2) * np.exp(-0.5 * dist2 / sigma**2)
    return [scale * (x[:, d, None] - x[None, :, d]) for d in range(x.shape[1])]


def model_i(mesh, gamma=0.02, sigma=0.35, background=0.08):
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
    spatial = np.column_stack([np.cos(mesh.nodes[:, 1]), np.sin(mesh.nodes[:, 0])])

    def field_fn(mesh, rho, f, t_grid, kappa):
        b = (0.12 * np.cos(t_grid))[:, None, None] * spatial[None, :, :]
        V = np.zeros_like(rho)
        return b, V

    return field_fn


def model_wall(mesh, gamma=0.02, sigma=0.35, lam_c=0.03, beta_wall=15.0, lam_w=65.0, delta_wall=0.09):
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


def number(x, places=2):
    return f"{x:.{places}f}" if np.isfinite(x) else "---"


def sci(x):
    mantissa, exponent = f"{x:.2e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def line(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def heading(n, label):
    return rf"\multicolumn{{{n}}}{{l}}{{\emph{{{label}}}}} \\"


def maze_solve(mesh, model, **options):
    return solve_mfrsb(mesh, model, make_maze_marginals, verbose=False, **options)


def maze_rows(mesh):
    rows = []
    for model, label in [(model_i, "(i) Convolution and forcing"),
                         (model_ii, "(ii) Circulation and congestion"),
                         (model_iii, "(iii) Prescribed drift")]:
        sol = maze_solve(mesh, model(mesh), N_iter=40, initialize_endpoints=True, scaling_tol=1e-5)
        h, p = sol["history"], sol["p"]
        traj, _, _ = path_sim(mesh, sol, Np=1600, seed=991, n_trace=0, antithetic=False)
        if model is model_i:
            snapshots(mesh, sol, p, traj[:, ::4], traj[:, :8], OUT / "fig1_{}.png", tail=1.0)
        energy = 0.5 * (p * np.sum(sol["opt_alpha"]**2, axis=-1)) @ mesh.mass
        if model is model_ii:
            energy += 0.005 * (p**2 @ mesh.mass)
        action = sol["dt"] * (0.5 * (energy[0] + energy[-1]) + energy[1:-1].sum())
        sw = compute_empirical_sw2(traj[-1], mesh.nodes, mesh.mass, sol["muT"])
        group = [heading(5, label + rf"\quad $J_h={action:.3f}$, particle $\mathrm{{SW}}_2={sw:.4f}$, "
                         + f"solve {h['cpu_time'][-1]:.2f} s"), r"\midrule"]
        for i, n in enumerate(h["n"]):
            if n in (1, 2, 3, 5, 10, h["n"][-1]):
                group.append(line(n, sci(h["drho_l1"][i]), number(h["q_n"][i], 3),
                                  sci(h["muT_l1"][i]), sci(h["sw2_T"][i])))
        if model is model_ii:
            slide = group
        rows.extend(group + [r"\midrule"])
    return rows[:-1], slide


# --- Experiment 1: 2D Maze Benchmark Models ---

def wall_rows(mesh):
    rows, histories = [], {}
    mask = mesh.d_wall <= 0.06
    for name, model in [("(i)", model_i), ("(ii)", model_ii), ("(iii)", model_iii), ("(wall)", model_wall)]:
        wall = model is model_wall
        sol = maze_solve(mesh, model(mesh), N_iter=80, kappa=0.06 if wall else 0.12,
                         theta=0.45 if wall else 0.65)
        h = histories["Model " + name] = sol["history"]
        traj, paths, hits = path_sim(mesh, sol)
        if wall:
            snapshots(mesh, sol, sol["rho"], traj, paths, OUT / "{}_2x2_model_wall.png", "Model (wall)")
        layer = np.mean(sol["rho"][:, mask] @ mesh.mass[mask])
        sw = compute_empirical_sw2(traj[-1], mesh.nodes, mesh.mass, sol["muT"])
        rows.append(line(name, h["n"][-1], sci(h["muT_l1"][-1]), number(contraction(h), 3),
                         number(kinetic(mesh, sol)), number(layer, 3), number(hits/traj.shape[1]), number(sw, 4)))
    save_convergence_plot(histories, OUT / "convergence_models_bw.png")
    return rows


# --- Experiment 2: Operator Splitting & Quadrature Stencil Comparison ---

def scheme_rows(mesh):
    model = model_ii(mesh)
    ref = maze_solve(mesh, model, Nt=160, tol=1e-6, N_iter=80)["rho"]
    rows = []
    for split, quad in [("strang", "gh9"), ("lie", "gh9"), ("strang", "axial5"),
                        ("strang", "axial4"), ("strang", "mc_adpt")]:
        sol = maze_solve(mesh, model, Nt=40, N_iter=80, splitting=split, stencil=quad)
        err = max(mesh.mass @ np.abs(sol["rho"][k] - ref[4*k]) for k in (10, 20, 30, 40))
        h = sol["history"]
        rows.append(line(split.capitalize(), "MC32" if quad == "mc_adpt" else quad.upper(),
                         h["n"][-1], number(err, 6), sci(h["muT_l1"][-1]), number(kinetic(mesh, sol)),
                         number(h["cpu_time"][-1])))
    return rows


# --- Relaxation Parameter (theta) Sensitivity ---

def theta_rows(mesh):
    model = model_ii(mesh)
    rows, histories = [], {}
    for theta in (0.35, 0.50, 0.65, 0.80, 1.00):
        h = histories[rf"$\theta={theta:.2f}$"] = maze_solve(mesh, model, theta=theta, N_iter=80)["history"]
        rows.append(line(number(theta), h["n"][-1], number(contraction(h), 3), sci(h["drho_l1"][-1]),
                         sci(h["muT_l1"][-1]), number(h["cpu_time"][-1])))
    save_convergence_plot(histories, OUT / "ablation_theta_bw.png")
    return rows


# Thesis maze, frozen-field studies and reflecting-interval experiments.


def solve_frozen(mesh, nt, kappa=0.12, splitting="strang", stencil="gh9", seed=555):
    dt = 1.0 / nt
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    b = np.column_stack([np.cos(y), np.sin(x)])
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
    cases = {
        "temporal": [(0.035, nt) for nt in (5, 10, 20, 40, 80, 120, 160, 240, 360)],
        "spatial": [(h, 160) for h in (0.18, 0.13, 0.09, 0.06, 0.045)],
        "coupled": [(0.18, 12), (0.13, 20), (0.09, 32), (0.06, 55)],
    }
    reference_steps = {"temporal": 640, "spatial": 160, "coupled": 320}
    rows = []
    for kind, levels in cases.items():
        rows.append(heading(8, kind.capitalize() + " refinement"))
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
            else:
                err_inf, err, err_grad = eval_errors_on_ref(m, p, g, fine, p_ref, g_ref)
            scale = 1/nt if kind == "temporal" else m.h_max
            eoc = np.log(err / prev_err) / np.log(scale / prev_scale) if prev_err is not None else np.nan
            rows.append(line(number(1/nt, 4), number(m.h_max, 4), m.N, sci(err_inf), sci(err),
                             sci(err_grad), number(eoc), number(elapsed)))
            prev_scale, prev_err = scale, err
        rows.append(r"\midrule")
    return rows[:-1]


def run_stencils():
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")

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
        axs[0].loglog(dts, errs_fine, ls=ls, marker=mk, ms=4, lw=1.1, label=f"{method.capitalize()} ($h=0.04$)")

    errs_coarse = []
    for nt in nts:
        p_c, g_c = solve_frozen(mesh_coarse, nt, splitting="strang")
        _, e2, _ = eval_errors_on_ref(mesh_coarse, p_c, g_c, mesh_fine, p_ref_f, g_ref_f)
        errs_coarse.append(e2)
    axs[0].loglog(dts, errs_coarse, ls="-.", marker="^", ms=4, lw=1.1, color="#222222", label=r"Strang ($h=0.11$)")

    axs[0].set(
        xlabel=r"Time step $\Delta t$",
        ylabel=r"$\mathrm{err}_2(\varphi)$",
        title="(a) Lie and symmetric splitting",
    )
    axs[0].legend(frameon=False, fontsize=7.5)
    axs[0].grid(True, which="both", ls=":", alpha=0.5)

    mesh_s = make_maze_mesh(0.07)
    nts_s = [10, 20, 40, 80, 160]
    dts_s = [1.0 / n for n in nts_s]
    for stencil, ls, mk in [("axial4", ":", "^"), ("axial5", "-.", "d"), ("mc", "--", "x")]:
        errs_st = []
        for nt in nts_s:
            p_gh9, _ = solve_frozen(mesh_s, nt, stencil="gh9")
            p_st, _ = solve_frozen(mesh_s, nt, stencil=stencil)
            errs_st.append(float(np.sqrt(mesh_s.mass @ ((p_st - p_gh9) ** 2))))
        axs[1].loglog(dts_s, errs_st, ls=ls, marker=mk, ms=4, lw=1.1, label=f"{stencil.upper()} vs GH9")

    axs[1].set(
        xlabel=r"Time step $\Delta t$",
        ylabel=r"$\|\varphi_{\mathrm{stencil}} - \varphi_{\mathrm{GH9}}\|_{L^2}$",
        title="(b) Quadrature Stencil Discrepancy",
    )
    axs[1].legend(frameon=False, fontsize=7.5)
    axs[1].grid(True, which="both", ls=":", alpha=0.5)

    fig.savefig(OUT / "fig2_splitting_stencils.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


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
    m1d = Mesh1D(181)
    xx = m1d.nodes[:, 0]
    nt = 80
    tt = np.linspace(0.0, 1.0, nt + 1)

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
    fig_diag.savefig(OUT / "interval_convergence.png", dpi=240, bbox_inches="tight")
    plt.close(fig_diag)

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
    fig_5.savefig(OUT / "interval_transport.png", dpi=240, bbox_inches="tight")
    plt.close(fig_5)


def main():
    OUT.mkdir(exist_ok=True)
    mesh = make_maze_mesh()
    tables = {}
    print("Maze", flush=True)
    tables["MFRMazeRows"], slide = maze_rows(mesh)
    print("Refinement and interval experiments", flush=True)
    tables["MFRFrozenRows"] = run_frozen()
    run_stencils()
    run_intervals()
    for key, run in [("Wall", wall_rows), ("Scheme", scheme_rows), ("Theta", theta_rows)]:
        print(key, flush=True)
        tables[f"MFR{key}Rows"] = run(mesh)
    tables["SlideMFRMazeRows"] = slide
    with (OUT / "manuscript_tables.tex").open("w", encoding="utf-8") as file:
        for name, rows in tables.items():
            print(rf"\newcommand{{\{name}}}{{%", *rows, "}", sep="\n", file=file)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"), plt.rc_context(PLOT_STYLE):
        main()

