# """Diagnostics, exact P1 sampling, particles, academic plotting, and Gmsh geometry."""
# from pathlib import Path
# from dataclasses import dataclass, field
# import json
# import numpy as np
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import matplotlib.tri

# plt.rc("font", family="serif", size=9)
# plt.rc("axes", labelsize=9, titlesize=9, facecolor="white", edgecolor="black", linewidth=0.6)
# plt.rc("legend", fontsize=8)
# plt.rc("xtick", labelsize=8)
# plt.rc("ytick", labelsize=8)
# plt.rc("figure", facecolor="white")

# @dataclass
# class Experiment:
#     path: str = "results"
#     history: list = field(default_factory=list)

#     def __post_init__(self):
#         Path(self.path).mkdir(parents=True, exist_ok=True)

#     def log_step(self, record: dict, verbose: bool = True):
#         self.history.append(record)
#         if verbose:
#             if record["n"] == 1:
#                 hdr = (
#                     "Iter (n) || ||drho||_L1 || q_L1   || ||drho||_inf || "
#                     "||rho0-mu0||_L1 || ||pairT-muT||_L1 || SW2(pairT,muT) || "
#                     "max|logZ| || Adjoint  || CPU (s)"
#                 )
#                 print(hdr, flush=True)

#             q_str = f"{record['q_l1']:.3f}" if np.isfinite(record["q_l1"]) else "  --- "
#             line = (
#                 f"{record['n']:8d} || {record['drho_l1']:11.3e} || {q_str:6s} || "
#                 f"{record['drho_inf']:12.3e} || {record['mu0_l1']:15.3e} || "
#                 f"{record['muT_l1']:15.3e} || {record['w2_T']:12.3e} || "
#                 f"{record['logz_max']:9.3e} || {record['adj_err']:8.2e} || "
#                 f"{record['cpu_time']:6.2f}"
#             )
#             print(line, flush=True)

#     def export(self, name="history.json"):
#         rows = [{key: (value if np.isfinite(value) else None) for key, value in row.items()}
#                 for row in self.history]
#         Path(self.path, name).write_text(json.dumps(rows, indent=2, allow_nan=False))


# def free_energy(mesh, E, rho, kappa, state_cost_fn=None):
#     m = rho * mesh.mass
#     energy = kappa * np.sum(m * np.log(np.maximum(rho, 1e-300)), axis=1) + 0.5 * np.einsum(
#         "ti,ij,tj->t", m, E.E, m
#     )
#     energy -= E.background * (m @ np.sin(mesh.nodes).sum(axis=1))
#     if state_cost_fn is not None:
#         energy = energy + np.sum(m * state_cost_fn(mesh.nodes, rho), axis=1)
#     return energy


# def plot_fixed_point(sol, save_path, title=None):
#     """Plot 2x2 fixed-point convergence diagnostics for Picard--Sinkhorn."""
#     hist = sol.get("history", [])
#     if not hist:
#         raise ValueError("Solution dictionary contains an empty history list.")

#     ns = [r["n"] for r in hist]
#     fig, axs = plt.subplots(2, 2, figsize=(8.6, 5.4), layout="constrained")

#     # Density updates and the actual stopping residual
#     axs[0, 0].semilogy(
#         ns,
#         np.maximum([r["drho_l1"] for r in hist], 1e-16),
#         "-o",
#         markevery=max(1, len(ns) // 8),
#         ms=4,
#         lw=1.1,
#         color="#1976d2",
#         label=r"$\|\rho^n - \rho^{n-1}\|_{L^1}$",
#     )
#     axs[0, 0].semilogy(
#         ns,
#         np.maximum([r["drho_raw_l1"] for r in hist], 1e-16),
#         "--s",
#         markevery=max(1, len(ns) // 8),
#         ms=4,
#         lw=1.1,
#         color="#455a64",
#         label=r"$\|\Delta \rho_{\mathrm{raw}}^n\|_{L^1}$",
#     )
#     axs[0, 0].semilogy(ns, np.maximum([r["fixed_res"] for r in hist], 1e-16),
#                        label=r"$\|p^n-\rho^{n-1}\|_{L^1}$")
#     axs[0, 0].set(
#         title="(a) Density increments",
#         xlabel="Iteration $n$",
#         ylabel=r"$L^1$ Residual",
#     )
#     axs[0, 0].legend(frameon=False, fontsize=7.5)
#     axs[0, 0].grid(True, which="both", ls=":", alpha=0.5)

#     # (b) Marginal & normalization fidelity
#     axs[0, 1].semilogy(
#         ns,
#         np.maximum([r["mu0_l1"] for r in hist], 1e-16),
#         "-o",
#         markevery=max(1, len(ns) // 8),
#         ms=4,
#         lw=1.1,
#         color="#1976d2",
#         label=r"$\|p_0^n - \mu_{\mathrm{init}}\|_{L^1}$",
#     )
#     axs[0, 1].semilogy(
#         ns,
#         np.maximum([r["muT_l1"] for r in hist], 1e-16),
#         "--s",
#         markevery=max(1, len(ns) // 8),
#         ms=4,
#         lw=1.1,
#         color="#d32f2f",
#         label=r"$\|p_T^n - \mu_{\mathrm{targ}}\|_{L^1}$",
#     )
#     axs[0, 1].semilogy(
#         ns,
#         np.maximum([r["logz_max"] for r in hist], 1e-16),
#         ":d",
#         markevery=max(1, len(ns) // 8),
#         ms=4,
#         lw=1.1,
#         color="#2e7d32",
#         label=r"$\max_k |\log Z_k|$",
#     )
#     axs[0, 1].set(
#         title="(b) Endpoint and pair-mass errors",
#         xlabel="Iteration $n$",
#         ylabel="Defect",
#     )
#     axs[0, 1].legend(frameon=False, fontsize=7.5)
#     axs[0, 1].grid(True, which="both", ls=":", alpha=0.5)

#     # (c) Relative terminal mismatch
#     axs[1, 0].semilogy(
#         ns,
#         np.maximum([r["terminal_res"] for r in hist], 1e-16),
#         ":s",
#         markevery=max(1, len(ns) // 8),
#         ms=4,
#         lw=1.1,
#         color="#00838f",
#         label=r"$\|\Delta f_T^n\|_{L^\infty}$",
#     )
#     axs[1, 0].set(
#         title="(c) Terminal scaling update",
#         xlabel="Iteration $n$",
#         ylabel=r"$L^\infty$ Norm",
#     )
#     axs[1, 0].legend(frameon=False, fontsize=7.5)
#     axs[1, 0].grid(True, which="both", ls=":", alpha=0.5)

#     # (d) Terminal sliced distance
#     ax_w2 = axs[1, 1]
#     ax_w2.semilogy(
#         ns,
#         np.maximum([r["w2_T"] for r in hist], 1e-16),
#         "-o",
#         markevery=max(1, len(ns) // 8),
#         ms=4,
#         lw=1.1,
#         color="#1976d2",
#         label=r"$\mathrm{SW}_2(\rho_T^{\mathrm{pair}}, \mu_{\mathrm{targ}})$",
#     )
#     ax_w2.set(
#         title="(d) Terminal sliced $W_2$",
#         xlabel="Iteration $n$",
#         ylabel=r"$\mathrm{SW}_2(\rho_T^{\mathrm{pair}}, \mu_{\mathrm{targ}})$",
#     )
#     ax_w2.grid(True, which="both", ls=":", alpha=0.5)

#     ax_w2.legend(frameon=False, fontsize=7.5)

#     if title is not None:
#         fig.suptitle(title, fontsize=10)

#     fig.savefig(save_path, dpi=220, bbox_inches="tight")
#     plt.close(fig)

# def sliced_w2(nodes_a, weights_a, nodes_b, weights_b, angles=32):
#     p = np.asarray(weights_a, float)
#     q = np.asarray(weights_b, float)
#     p = p / p.sum()
#     q = q / q.sum()
#     total = 0.0
#     if nodes_a.shape[1] == 1:
#         dirs = np.ones((1, 1))
#     else:
#         a = np.arange(angles) * np.pi / angles
#         dirs = np.column_stack([np.cos(a), np.sin(a)])
#     for direction in dirs:
#         a = nodes_a @ direction
#         b = nodes_b @ direction
#         ia = np.argsort(a)
#         ib = np.argsort(b)
#         ca = np.cumsum(p[ia])
#         cb = np.cumsum(q[ib])
#         ca = np.minimum(ca, 1.0)
#         cb = np.minimum(cb, 1.0)
#         ca[-1] = cb[-1] = 1.0
#         breaks = np.unique(np.r_[0.0, ca, cb])
#         mid = (breaks[:-1] + breaks[1:]) / 2.0
#         qa = a[ia[np.searchsorted(ca, mid)]]
#         qb = b[ib[np.searchsorted(cb, mid)]]
#         total += np.sum(np.diff(breaks) * (qa - qb) ** 2)
#     return float(np.sqrt(total / len(dirs)))


# def compute_w2_marginal(nodes, mass, rho_a, rho_b):
#     return sliced_w2(nodes, mass * rho_a, nodes, mass * rho_b)


# def sample_p1_density(mesh, density, Np, rng):
#     vals = density[mesh.elements]
#     em = mesh.area * vals.mean(axis=1)
#     quotas = Np * em / em.sum()
#     counts = np.floor(quotas).astype(int)
#     missing = Np - counts.sum()
#     if missing:
#         rem = quotas - counts
#         counts += np.bincount(
#             rng.choice(len(em), missing, p=rem / rem.sum()), minlength=len(em)
#         )
#     ids = np.repeat(np.arange(len(em)), counts)
#     rng.shuffle(ids)
#     v = vals[ids]
#     cdf = np.cumsum(v / v.sum(axis=1)[:, None], axis=1)
#     j = (rng.random(Np)[:, None] > cdf).sum(axis=1)
#     j = np.minimum(j, 2)
#     shapes = np.ones((Np, 3))
#     shapes[np.arange(Np), j] = 2.0
#     g = rng.gamma(shapes)
#     lam = g / g.sum(axis=1)[:, None]
#     return np.sum(mesh.nodes[mesh.elements[ids]] * lam[:, :, None], axis=1)


# def path_sim(mesh, sol, Np=1500, substeps=8, seed=42):
#     rng = np.random.default_rng(seed)
#     dt = sol["dt"] / substeps
#     vel = sol["b"] + np.sqrt(2.0 * sol["kappa"]) * sol["opt_alpha"]
#     X = np.empty((len(vel), Np, 2))
#     X[0] = sample_p1_density(mesh, sol["mu0"], Np, rng)
#     hits = 0
#     for k in range(len(vel) - 1):
#         x = X[k].copy()
#         for j in range(substeps):
#             frac = j / substeps
#             v = (1.0 - frac) * vel[k] + frac * vel[k + 1]
#             idx, w = mesh.interp(x)
#             drift = np.sum(w[:, :, None] * v[idx], axis=1)
#             prop = x + dt * drift + np.sqrt(2.0 * sol["kappa"] * dt) * rng.normal(size=x.shape)
#             x, h = mesh.reflect_step(x, prop)
#             hits += h
#         X[k + 1] = x
#     return X, dict(
#         collisions=hits,
#         outside=int(np.sum(mesh.find(*X[-1].T) < 0)),
#         sw2=sliced_w2(X[-1], np.ones(Np), mesh.nodes, mesh.mass * sol["muT"]),
#     )


# def draw_domain(ax, mesh, target=None):
#     from matplotlib.patches import Circle, FancyBboxPatch

#     for center, r in mesh.dom.circles:
#         ax.add_patch(
#             Circle(center, r, facecolor="#e6e6e6", edgecolor="black", lw=0.7, zorder=4)
#         )
#     for x0, x1, y0, y1, r in mesh.dom.rrects:
#         ax.add_patch(
#             FancyBboxPatch(
#                 (x0, y0),
#                 x1 - x0,
#                 y1 - y0,
#                 boxstyle=f"round,pad=0,rounding_size={r}",
#                 facecolor="#e6e6e6",
#                 edgecolor="black",
#                 lw=0.7,
#                 zorder=4,
#             )
#         )
#     if target is not None:
#         ax.tricontour(
#             mesh.tri,
#             target,
#             levels=[0.25 * target.max()],
#             colors="black",
#             linestyles="--",
#             linewidths=0.6,
#             zorder=5,
#         )
#     a, b, c, d = mesh.dom.bounds
#     ax.set(xlim=(a, b), ylim=(c, d), aspect="equal")
#     ax.set_xticks([0.0, 1.0, 2.0, 3.0])
#     ax.set_yticks([0.0, 0.6, 1.2])


# def save_snapshot2d(mesh, sol, save_path, X_traj=None, n_shots=6):
#     ks = np.linspace(0, len(sol["rho"]) - 1, n_shots, dtype=int)
#     fig, axs = plt.subplots(3, 2, figsize=(8.5, 5.2), layout="constrained", sharex=True, sharey=True)
#     vmax = float(np.percentile(sol["rho"], 99.5))

#     for ax, k in zip(axs.flat, ks):
#         if X_traj is None:
#             artist = ax.tripcolor(
#                 mesh.tri,
#                 sol["rho"][k],
#                 shading="gouraud",
#                 cmap="YlGnBu",
#                 vmin=0.0,
#                 vmax=vmax,
#             )
#         else:
#             ax.scatter(
#                 *X_traj[k, :: max(1, X_traj.shape[1] // 400)].T,
#                 s=1.8,
#                 color="#4a6fe3",
#                 alpha=0.35,
#                  zorder=2,
#             )
#             for j in range(min(8, X_traj.shape[1])):
#                 ax.plot(*X_traj[: k + 1, j].T, lw=0.75, color="black", alpha=0.75, zorder=3)
#                 ax.scatter(*X_traj[k, j], s=7, color="#d32f2f", zorder=6)
#         draw_domain(ax, mesh, sol["muT"])
#         ax.set_title(f"$t = {k * sol['dt']:.2f}$")

#     if X_traj is None:
#         fig.colorbar(artist, ax=axs, label=r"$\rho(t, x)$", shrink=0.75, pad=0.02)
#     fig.savefig(save_path, dpi=220, bbox_inches="tight")
#     plt.close(fig)


# def build_dom_example(bounds, circles, rounded_rects, h_min=0.028, h_max=0.040):
#     import gmsh
#     gmsh.initialize()
#     try:
#         gmsh.option.setNumber("General.Terminal", 0)
#         occ = gmsh.model.occ

#         xmin, xmax, ymin, ymax = bounds
#         outer_tag = occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)
#         holes = []

#         for (cx, cy), r in circles:
#             holes.append((2, occ.addDisk(cx, cy, 0.0, r, r)))

#         for rx0, rx1, ry0, ry1, rf in rounded_rects:
#             cx = 0.5 * (rx0 + rx1)
#             cy = 0.5 * (ry0 + ry1)
#             hx = max(0.0, 0.5 * (rx1 - rx0) - rf)
#             hy = max(0.0, 0.5 * (ry1 - ry0) - rf)

#             parts = []
#             if hx > 1e-8 and hy > 1e-8:
#                 parts.append((2, occ.addRectangle(cx - hx, cy - hy - rf, 0.0, 2.0 * hx, 2.0 * (hy + rf))))
#                 parts.append((2, occ.addRectangle(cx - hx - rf, cy - hy, 0.0, 2.0 * (hx + rf), 2.0 * hy)))
#                 for sx in (-1.0, 1.0):
#                     for sy in (-1.0, 1.0):
#                         parts.append((2, occ.addDisk(cx + sx * hx, cy + sy * hy, 0.0, rf, rf)))
#             elif hx > 1e-8:
#                 parts.append((2, occ.addRectangle(cx - hx, cy - rf, 0.0, 2.0 * hx, 2.0 * rf)))
#                 parts.append((2, occ.addDisk(cx - hx, cy, 0.0, rf, rf)))
#                 parts.append((2, occ.addDisk(cx + hx, cy, 0.0, rf, rf)))
#             elif hy > 1e-8:
#                 parts.append((2, occ.addRectangle(cx - rf, cy - hy, 0.0, 2.0 * rf, 2.0 * hy)))
#                 parts.append((2, occ.addDisk(cx, cy - hy, 0.0, rf, rf)))
#                 parts.append((2, occ.addDisk(cx, cy + hy, 0.0, rf, rf)))
#             else:
#                 parts.append((2, occ.addDisk(cx, cy, 0.0, rf, rf)))

#             if len(parts) > 1:
#                 fused, _ = occ.fuse([parts[0]], parts[1:])
#                 holes.extend(fused)
#             else:
#                 holes.extend(parts)

#         if holes:
#             occ.cut([(2, outer_tag)], holes)

#         occ.synchronize()
#         gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
#         gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
#         gmsh.option.setNumber("Mesh.Algorithm", 6)
#         gmsh.model.mesh.generate(2)

#         node_tags, coords, _ = gmsh.model.mesh.getNodes()
#         all_nodes = coords.reshape(-1, 3)[:, :2]
#         tag_to_index = dict((tag, i) for i, tag in enumerate(node_tags))

#         elem_types, _, node_indices = gmsh.model.mesh.getElements(dim=2)
#         primary_type = elem_types[0]
#         _, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(primary_type)
#         element_node_tags = node_indices[0].reshape(-1, num_nodes)
#         raw_elements = np.vectorize(tag_to_index.get)(element_node_tags)
#     finally:
#         gmsh.finalize()

#     used_nodes, inverse_idx = np.unique(raw_elements, return_inverse=True)
#     nodes = all_nodes[used_nodes]
#     elements = inverse_idx.reshape(raw_elements.shape)

#     x0 = nodes[elements[:, 0]]
#     x1 = nodes[elements[:, 1]]
#     x2 = nodes[elements[:, 2]]
#     detJ = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
#     cw_mask = detJ < 0.0
#     if np.any(cw_mask):
#         elements[cw_mask, 1], elements[cw_mask, 2] = (
#             elements[cw_mask, 2].copy(),
#             elements[cw_mask, 1].copy(),
#         )

#     return nodes, elements

import os
import numpy as np
import gmsh
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle


def set_bw_style():
    """Clean black-and-white publication theme with crisp zebra hatching."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "black",
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "hatch.color": "#222222",
        "hatch.linewidth": 0.55,
        "grid.color": "#bdbdbd",
        "grid.linestyle": ":",
        "grid.linewidth": 0.6,
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10,
        "legend.frameon": True,
        "legend.edgecolor": "black",
        "legend.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


def build_maze_mesh(bounds, circles, rounded_rects, h_min=0.04, h_max=0.06):
    """Generate a 2D unstructured triangular mesh with circular and rounded-rectangle holes."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ

    xmin, xmax, ymin, ymax = bounds
    outer_tag = occ.addRectangle(xmin, ymin, 0.0, xmax - xmin, ymax - ymin)
    holes = [(2, occ.addDisk(cx, cy, 0.0, r, r)) for (cx, cy), r in circles]

    for rx0, rx1, ry0, ry1, rf in rounded_rects:
        cx, cy = 0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)
        hx = max(0.0, 0.5 * (rx1 - rx0) - rf)
        hy = max(0.0, 0.5 * (ry1 - ry0) - rf)
        parts = []
        if hx > 1e-8 and hy > 1e-8:
            parts.append((2, occ.addRectangle(cx - hx, cy - hy - rf, 0.0, 2.0 * hx, 2.0 * (hy + rf))))
            parts.append((2, occ.addRectangle(cx - hx - rf, cy - hy, 0.0, 2.0 * (hx + rf), 2.0 * hy)))
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    parts.append((2, occ.addDisk(cx + sx * hx, cy + sy * hy, 0.0, rf, rf)))
        elif hx > 1e-8:
            parts.append((2, occ.addRectangle(cx - hx, cy - rf, 0.0, 2.0 * hx, 2.0 * rf)))
            parts.extend([(2, occ.addDisk(cx - hx, cy, 0.0, rf, rf)), (2, occ.addDisk(cx + hx, cy, 0.0, rf, rf))])
        elif hy > 1e-8:
            parts.append((2, occ.addRectangle(cx - rf, cy - hy, 0.0, 2.0 * rf, 2.0 * hy)))
            parts.extend([(2, occ.addDisk(cx, cy - hy, 0.0, rf, rf)), (2, occ.addDisk(cx, cy + hy, 0.0, rf, rf))])
        else:
            parts.append((2, occ.addDisk(cx, cy, 0.0, rf, rf)))

        if len(parts) > 1:
            fused, _ = occ.fuse([parts[0]], parts[1:])
            holes.extend(fused)
        else:
            holes.extend(parts)

    if holes:
        occ.cut([(2, outer_tag)], holes)

    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", h_min)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    all_nodes = coords.reshape(-1, 3)[:, :2]
    tag_to_index = {tag: i for i, tag in enumerate(node_tags)}

    elem_types, _, node_indices = gmsh.model.mesh.getElements(dim=2)
    _, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(elem_types[0])
    raw_elements = np.vectorize(tag_to_index.get)(node_indices[0].reshape(-1, num_nodes))
    gmsh.finalize()

    used_nodes, inverse_idx = np.unique(raw_elements, return_inverse=True)
    nodes = all_nodes[used_nodes]
    elements = inverse_idx.reshape(raw_elements.shape)

    x0, x1, x2 = nodes[elements[:, 0]], nodes[elements[:, 1]], nodes[elements[:, 2]]
    detJ = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
    cw = detJ < 0.0
    if np.any(cw):
        elements[cw, 1], elements[cw, 2] = elements[cw, 2].copy(), elements[cw, 1].copy()

    return nodes, elements


# --- Metrics ---

def compute_sw2(nodes, mass, rho_a, rho_b, n_angles=32):
    """32-direction sliced Wasserstein-2 distance between two nodal PDE densities."""
    p = np.maximum(rho_a * mass, 0.0)
    q = np.maximum(rho_b * mass, 0.0)
    p /= np.sum(p)
    q /= np.sum(q)

    u = np.linspace(0.0, 1.0, 250)
    w2_sq = 0.0
    for theta in np.linspace(0.0, np.pi, n_angles, endpoint=False):
        proj = nodes[:, 0] * np.cos(theta) + nodes[:, 1] * np.sin(theta)
        idx = np.argsort(proj)
        proj_s = proj[idx]
        qp = np.interp(u, np.cumsum(p[idx]), proj_s)
        qq = np.interp(u, np.cumsum(q[idx]), proj_s)
        w2_sq += (2.0 / n_angles) * np.mean((qp - qq) ** 2)
    return float(np.sqrt(w2_sq))


def compute_empirical_sw2(particles, nodes, mass, rho_ref, n_angles=32):
    """32-direction sliced Wasserstein-2 distance between an empirical particle cloud and a PDE density."""
    q = np.maximum(rho_ref * mass, 0.0)
    q /= np.sum(q)
    u = np.linspace(0.0, 1.0, 250)
    w2_sq = 0.0
    for theta in np.linspace(0.0, np.pi, n_angles, endpoint=False):
        p_proj = np.sort(particles[:, 0] * np.cos(theta) + particles[:, 1] * np.sin(theta))
        m_proj = nodes[:, 0] * np.cos(theta) + nodes[:, 1] * np.sin(theta)
        idx = np.argsort(m_proj)
        qp = np.quantile(p_proj, u)
        qq = np.interp(u, np.cumsum(q[idx]), m_proj[idx])
        w2_sq += (2.0 / n_angles) * np.mean((qp - qq) ** 2)
    return float(np.sqrt(w2_sq))


def compute_diagnostics(mesh, sol, trajs=None, total_hits=None, bl_width=0.06):
    """Compute summary metrics: kinetic action, boundary mass, contraction rate, and particle consistency."""
    h = sol["history"]
    alpha_sq = np.sum(sol["opt_alpha"] ** 2, axis=-1)
    energy_t = 0.5 * ((alpha_sq * sol["rho"]) @ mesh.mass)
    j_kin = float(0.5 * sol["dt"] * (energy_t[0] + 2.0 * np.sum(energy_t[1:-1]) + energy_t[-1]))

    bl_mask = mesh.d_wall <= bl_width
    bl_mass = float(np.mean(sol["rho"][:, bl_mask] @ mesh.mass[bl_mask])) if np.any(bl_mask) else 0.0

    q_valid = [q for q in h["q_n"] if not np.isnan(q) and q > 0]
    q_asymp = float(np.exp(np.mean(np.log(q_valid[-4:])))) if q_valid else np.nan

    out = {
        "iters": h["n"][-1],
        "cpu_time": h["cpu_time"][-1],
        "drho_l1": h["drho_l1"][-1],
        "q_asymp": q_asymp,
        "muT_l1": h["muT_l1"][-1],
        "sw2_T": h["sw2_T"][-1],
        "err_mass": h["err_mass"][-1],
        "pe_h": h["pe_h"][-1],
        "cfl": h["cfl"][-1],
        "j_kin": j_kin,
        "bl_mass": bl_mass,
    }

    if trajs is not None:
        Nt = trajs.shape[0] - 1
        check_idx = np.unique(np.linspace(0, Nt, 6, dtype=int))
        path_sw2 = [
            compute_empirical_sw2(trajs[k], mesh.nodes, mesh.mass, sol["rho"][k], n_angles=32)
            for k in check_idx
        ]
        out["part_sw2_T"] = compute_empirical_sw2(trajs[-1], mesh.nodes, mesh.mass, sol["muT"], n_angles=32)
        out["path_sw2_max"] = float(np.max(path_sw2))
        if total_hits is not None:
            out["bounces_per_part"] = float(total_hits / trajs.shape[1])

    return out


# --- Particle Simulation with Substep Trajectory Tracing ---

def sample_p1_density(mesh, density, Np, rng):
    """Sample Np particles from a nodal P1 density field."""
    masses = mesh.area * np.sum(density[mesh.elements], axis=1) / 3.0
    probs = masses / np.sum(masses)
    expected = probs * Np
    n_per_el = expected.astype(int)
    rem = Np - n_per_el.sum()
    if rem > 0:
        res = expected - n_per_el
        sel = rng.choice(len(masses), size=rem, p=res / res.sum())
        n_per_el += np.bincount(sel, minlength=len(masses))

    el_ids = np.repeat(np.arange(len(masses)), n_per_el)
    rng.shuffle(el_ids)

    r = rng.uniform(size=(Np, 2))
    flip = r.sum(axis=1) > 1.0
    r[flip] = 1.0 - r[flip]
    bary = np.column_stack([1.0 - r.sum(axis=1), r])
    return np.sum(bary[:, :, None] * mesh.nodes[mesh.elements[el_ids]], axis=1)


def path_sim(mesh, sol, Np=450, substeps=8, n_trace=15, seed=42):
    """
    8-substep reflected Euler-Maruyama simulation.
    Returns:
        trajs       : (Nt+1, Np_even, 2) macro-step particle positions
        trace_paths : (Nt*substeps+1, n_trace, 2) fine-resolution paths for trajectory tracing
        total_hits  : total wall reflection count across all particles
    """
    rng = np.random.default_rng(seed)
    dt = sol["dt"] / substeps
    diff = np.sqrt(2.0 * sol["kappa"])
    velocity = sol["b"] + diff * sol["opt_alpha"]

    n_steps = velocity.shape[0] - 1
    n_pairs = Np // 2
    n_particles = 2 * n_pairs
    trajs = np.empty((n_steps + 1, n_particles, 2), dtype=float)
    trajs[0] = sample_p1_density(mesh, sol["mu0"], n_particles, rng)

    n_trace = min(n_trace, n_particles)
    order_y = np.argsort(trajs[0, :, 1])
    trace_idx = order_y[np.linspace(0, n_particles - 1, n_trace, dtype=int)]

    trace_paths = np.empty((n_steps * substeps + 1, n_trace, 2), dtype=float)
    trace_paths[0] = trajs[0, trace_idx]

    total_hits = 0
    step_ptr = 0
    for k in range(n_steps):
        pos = trajs[k].copy()
        for j in range(substeps):
            vn = velocity[k] + (j / substeps) * (velocity[k + 1] - velocity[k])
            en, bt = mesh.interp(pos)
            vp = np.sum(bt[:, :, None] * vn[en], axis=1)
            noise = rng.standard_normal((n_pairs, 2))
            inc = np.vstack([noise, -noise])
            pos, hits = mesh.reflect_step(pos, pos + dt * vp + diff * np.sqrt(dt) * inc)
            total_hits += hits
            step_ptr += 1
            trace_paths[step_ptr] = pos[trace_idx]
        trajs[k + 1] = pos

    return trajs, trace_paths, total_hits


# --- Publication Plots (B&W Zebra Obstacles + Mesh + Separate 2x2 Density & Particle Figures) ---

def _style_spatial_ax(ax, mesh):
    """Render zebra-hatched obstacle cutouts, white fluid base, crisp walls, and no axis ticks."""
    if mesh.bounds is not None:
        xmin, xmax, ymin, ymax = mesh.bounds
    else:
        xmin, xmax = float(mesh.nodes[:, 0].min()), float(mesh.nodes[:, 0].max())
        ymin, ymax = float(mesh.nodes[:, 1].min()), float(mesh.nodes[:, 1].max())

    ax.add_patch(
        Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            facecolor="white", edgecolor="#000000", hatch="//////", linewidth=0.0, zorder=0
        )
    )
    ax.tripcolor(
        mesh.tri, np.zeros(mesh.M), shading="flat",
        cmap="Greys", vmin=0.0, vmax=1.0, zorder=1
    )
    ax.add_collection(
        LineCollection(mesh.nodes[mesh.bc_edges], colors="black", linewidths=0.85, zorder=5)
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")


def save_density_snapshot2d(mesh, sol, save_path="assets/density_2x2.png", title=None):
    """2x2 snapshot of blue PDE density evolution with mesh triangles and zebra obstacles."""
    set_bw_style()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    rho, dt, Nt = sol["rho"], sol["dt"], len(sol["rho"]) - 1
    vmax = float(np.percentile(rho, 99.0))
    snap_idx = np.linspace(0, Nt, 4, dtype=int)

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 3.8), constrained_layout=True)
    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")

    for ax, k in zip(axes.ravel(), snap_idx):
        _style_spatial_ax(ax, mesh)
        tpc = ax.tripcolor(
            mesh.tri, rho[k], shading="gouraud", cmap="Blues", vmin=0.0, vmax=vmax, zorder=2
        )##########
        ax.triplot(mesh.tri, color="#6c6c6c", lw=0.22, alpha=0.28, zorder=3)
        ax.set_title(rf"$t = {k * dt:.2f}$", pad=4)

    cbar = fig.colorbar(tpc, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
    cbar.set_label(r"$\rho(t,x)$")
    cbar.outline.set_edgecolor("black")
    fig.savefig(save_path, dpi=240)
    plt.close(fig)


def save_particle_snapshot2d(
    mesh,
    sol,
    X_traj,
    trace_paths=None,
    save_path="assets/particles_2x2.png",
    tail_frac=0.45,
    title=None,
):
    """2x2 snapshot of controlled SDE particles, thin trajectory traces, mesh, and zebra obstacles."""
    set_bw_style()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    dt, Nt = sol["dt"], len(sol["rho"]) - 1
    snap_idx = np.linspace(0, Nt, 4, dtype=int)

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 3.8), constrained_layout=True)
    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold")

    substeps = (trace_paths.shape[0] - 1) // Nt if trace_paths is not None else 1
    tail_len = max(1, int(tail_frac * Nt * substeps))

    for ax, k in zip(axes.ravel(), snap_idx):
        _style_spatial_ax(ax, mesh)
        ax.triplot(mesh.tri, color="#8a8a8a", lw=0.26, alpha=0.45, zorder=2)

        ax.scatter(
            X_traj[k, :, 0], X_traj[k, :, 1],
            c="#111111", s=3.5, alpha=0.42, linewidths=0, zorder=3
        )

        if trace_paths is not None:
            end_s = k * substeps
            start_s = max(0, end_s - tail_len)
            for j in range(trace_paths.shape[1]):
                seg = trace_paths[start_s : end_s + 1, j]
                if len(seg) > 1:
                    ax.plot(seg[:, 0], seg[:, 1], color="#000000", lw=0.35, alpha=0.78, zorder=4)
                ax.scatter(
                    seg[-1, 0], seg[-1, 1],
                    c="#000000", edgecolors="white", linewidths=0.3, s=8, zorder=6
                )

        ax.set_title(rf"$t = {k * dt:.2f}$", pad=4)

    fig.savefig(save_path, dpi=240)
    plt.close(fig)


def save_density_animation2d(mesh, sol, save_path="assets/density_2d.gif", fps=12, title=None):
    """Animated GIF of blue PDE density evolution with mesh triangles and zebra obstacles."""
    set_bw_style()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    rho, dt, Nt = sol["rho"], sol["dt"], len(sol["rho"]) - 1
    vmax = float(np.percentile(rho, 99.0))

    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    _style_spatial_ax(ax, mesh)
    tpc = ax.tripcolor(mesh.tri, rho[0], shading="gouraud", cmap="Blues", vmin=0.0, vmax=vmax, zorder=2)
    ax.triplot(mesh.tri, color="#1b3b5c", lw=0.22, alpha=0.28, zorder=3)

    cbar = fig.colorbar(tpc, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label(r"$\rho(t,x)$")
    cbar.outline.set_edgecolor("black")

    prefix = f"{title} | " if title else ""
    ax.set_title(f"{prefix}$t = 0.00$")

    def update(k):
        tpc.set_array(rho[k])
        ax.set_title(f"{prefix}$t = {k * dt:.2f}$")
        return (tpc,)

    FuncAnimation(fig, update, frames=Nt + 1, interval=int(1000 / fps), blit=False).save(
        save_path, writer=PillowWriter(fps=fps)
    )
    plt.close(fig)


def save_particle_animation2d(
    mesh,
    sol,
    X_traj,
    trace_paths=None,
    save_path="assets/particles_2d.gif",
    fps=12,
    tail_frac=0.30,
    title=None,
):
    """Animated GIF of SDE particles with thin trajectory traces, mesh triangles, and zebra obstacles."""
    set_bw_style()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    dt, Nt = sol["dt"], len(sol["rho"]) - 1

    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    _style_spatial_ax(ax, mesh)
    ax.triplot(mesh.tri, color="#8a8a8a", lw=0.26, alpha=0.45, zorder=2)

    scat_cloud = ax.scatter(
        X_traj[0, :, 0], X_traj[0, :, 1],
        c="#111111", s=4.0, alpha=0.45, linewidths=0, zorder=3
    )

    lines, head_scat = [], None
    substeps = (trace_paths.shape[0] - 1) // Nt if trace_paths is not None else 1
    tail_len = max(1, int(tail_frac * Nt * substeps))
    if trace_paths is not None:
        lines = [
            ax.plot([], [], color="#000000", lw=0.38, alpha=0.80, zorder=4)[0]
            for _ in range(trace_paths.shape[1])
        ]
        head_scat = ax.scatter(
            trace_paths[0, :, 0], trace_paths[0, :, 1],
            c="#000000", edgecolors="white", linewidths=0.3, s=9, zorder=6
        )

    prefix = f"{title} | " if title else ""
    ax.set_title(f"{prefix}$t = 0.00$")

    def update(k):
        scat_cloud.set_offsets(X_traj[k])
        artists = [scat_cloud]
        if trace_paths is not None:
            end_s = k * substeps
            start_s = max(0, end_s - tail_len)
            for j, line in enumerate(lines):
                seg = trace_paths[start_s : end_s + 1, j]
                line.set_data(seg[:, 0], seg[:, 1])
            head_scat.set_offsets(trace_paths[end_s])
            artists.extend(lines)
            artists.append(head_scat)
        ax.set_title(f"{prefix}$t = {k * dt:.2f}$")
        return artists

    FuncAnimation(fig, update, frames=Nt + 1, interval=int(1000 / fps), blit=False).save(
        save_path, writer=PillowWriter(fps=fps)
    )
    plt.close(fig)


def save_convergence_plot(histories_dict, save_path="assets/convergence_bw.png"):
    """Pure B&W multi-curve convergence diagnostic plot."""
    set_bw_style()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    styles = [
        {"color": "#000000", "ls": "-",  "marker": "o", "mfc": "black"},
        {"color": "#333333", "ls": "--", "marker": "s", "mfc": "white"},
        {"color": "#555555", "ls": "-.", "marker": "^", "mfc": "#555555"},
        {"color": "#777777", "ls": ":",  "marker": "D", "mfc": "white"},
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3), constrained_layout=True)
    panels = [
        (axes[0], "drho_l1", r"$\|\Delta \rho^n\|_{L^1}$", "Fixed-Point Increment"),
        (axes[1], "muT_l1",  r"$\|p_T^n - \mu_T\|_{L^1}$", "Terminal Marginal Error"),
        (axes[2], "sw2_T",   r"$\mathcal{W}_2(p_T^n, \mu_T)$", "Terminal Sliced $W_2$"),
    ]

    for idx, (label, hist) in enumerate(histories_dict.items()):
        st = styles[idx % len(styles)]
        n = hist["n"]
        every = max(1, len(n) // 10)
        for ax, key, ylabel, title in panels:
            ax.semilogy(
                n, hist[key],
                color=st["color"], linestyle=st["ls"], marker=st["marker"],
                markerfacecolor=st["mfc"], markersize=4.5, markevery=every,
                lw=1.3, label=label,
            )
            ax.set(xlabel="Iteration $n$", ylabel=ylabel, title=title)
            ax.grid(True, which="both")

    axes[0].legend(fontsize=8.5, loc="upper right")
    fig.savefig(save_path, dpi=240)
    plt.close(fig)


def save_bw_curve_plot(x, series_dict, xlabel, ylabel, title, save_path, logx=False, logy=True):
    """Generic pure B&W line/log plot for EOC, quadrature, splitting, or theta ablations."""
    set_bw_style()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    styles = [
        {"color": "#000000", "ls": "-",  "marker": "o", "mfc": "black"},
        {"color": "#333333", "ls": "--", "marker": "s", "mfc": "white"},
        {"color": "#555555", "ls": "-.", "marker": "^", "mfc": "#555555"},
        {"color": "#777777", "ls": ":",  "marker": "D", "mfc": "white"},
    ]

    fig, ax = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
    for i, (label, vals) in enumerate(series_dict.items()):
        st = styles[i % len(styles)]
        plot_fn = (
            ax.loglog if (logx and logy)
            else ax.semilogx if logx
            else ax.semilogy if logy
            else ax.plot
        )
        plot_fn(
            x, vals,
            color=st["color"], linestyle=st["ls"], marker=st["marker"],
            markerfacecolor=st["mfc"], markersize=5.0, lw=1.3, label=label,
        )

    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, which="both")
    ax.legend(fontsize=8.5)
    fig.savefig(save_path, dpi=240)
    plt.close(fig)