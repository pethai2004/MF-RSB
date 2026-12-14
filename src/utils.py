import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle


DENSITY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "density", ["#ffffff", "#dadada", "#aaaaaa", "#747474"])
CURVE_STYLES = [
    ("#111111", "-", "o"), ("#4a4a4a", "--", "s"), ("#252525", "-.", "^"),
    ("#626262", ":", "D"), ("#333333", (0, (6, 2, 1, 2, 1, 2)), "x"),
]
PLOT_STYLE = {
    "font.family": "serif", "font.size": 10, "axes.titlesize": 10,
    "axes.labelsize": 10, "axes.linewidth": 0.8, "legend.fontsize": 8,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.bbox": "tight", "savefig.dpi": 240,
    "hatch.linewidth": 0.45, "grid.linestyle": ":", "grid.color": "#bbbbbb",
    "axes.prop_cycle": plt.cycler(color=[style[0] for style in CURVE_STYLES]),
}


def build_maze_mesh(bounds, circles, rounded_rects, h_min=0.04, h_max=0.06):
    import gmsh
    gmsh.initialize()
    try:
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
    finally:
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

def sliced_w2(nodes_a, weights_a, nodes_b, weights_b, angles=32):
    p = np.asarray(weights_a, float)
    q = np.asarray(weights_b, float)
    p = p / p.sum()
    q = q / q.sum()
    total = 0.0
    if nodes_a.shape[1] == 1:
        dirs = np.ones((1, 1))
    else:
        a = np.arange(angles) * np.pi / angles
        dirs = np.column_stack([np.cos(a), np.sin(a)])
    for direction in dirs:
        a = nodes_a @ direction
        b = nodes_b @ direction
        ia = np.argsort(a)
        ib = np.argsort(b)
        ca = np.cumsum(p[ia])
        cb = np.cumsum(q[ib])
        ca = np.minimum(ca, 1.0)
        cb = np.minimum(cb, 1.0)
        ca[-1] = cb[-1] = 1.0
        breaks = np.unique(np.r_[0.0, ca, cb])
        mid = (breaks[:-1] + breaks[1:]) / 2.0
        qa = a[ia[np.searchsorted(ca, mid)]]
        qb = b[ib[np.searchsorted(cb, mid)]]
        total += np.sum(np.diff(breaks) * (qa - qb) ** 2)
    return float(np.sqrt(total / len(dirs)))


def compute_sw2(nodes, mass, rho_a, rho_b, n_angles=32):
    return sliced_w2(nodes, mass * rho_a, nodes, mass * rho_b, n_angles)


def compute_empirical_sw2(particles, nodes, mass, rho_ref, n_angles=32):
    return sliced_w2(particles, np.ones(len(particles)), nodes, mass * rho_ref, n_angles)


def contraction(history):
    q = [x for x in history["q_n"] if x > 0]
    return np.exp(np.mean(np.log(q[-4:]))) if q else np.nan


def kinetic(mesh, sol):
    energy = 0.5 * ((np.sum(sol["opt_alpha"] ** 2, axis=-1) * sol["rho"]) @ mesh.mass)
    return 0.5 * sol["dt"] * (energy[0] + 2.0 * np.sum(energy[1:-1]) + energy[-1])


# --- Particle Simulation with Substep Trajectory Tracing ---

def sample_p1_density(mesh, density, Np, rng):
    vals = density[mesh.elements]
    em = mesh.area * vals.mean(axis=1)
    quotas = Np * em / em.sum()
    counts = np.floor(quotas).astype(int)
    missing = Np - counts.sum()
    if missing:
        rem = quotas - counts
        counts += np.bincount(
            rng.choice(len(em), missing, p=rem / rem.sum()), minlength=len(em)
        )
    ids = np.repeat(np.arange(len(em)), counts)
    rng.shuffle(ids)
    v = vals[ids]
    cdf = np.cumsum(v / v.sum(axis=1)[:, None], axis=1)
    j = (rng.random(Np)[:, None] > cdf).sum(axis=1)
    j = np.minimum(j, 2)
    shapes = np.ones((Np, 3))
    shapes[np.arange(Np), j] = 2.0
    g = rng.gamma(shapes)
    lam = g / g.sum(axis=1)[:, None]
    return np.sum(mesh.nodes[mesh.elements[ids]] * lam[:, :, None], axis=1)


def path_sim(mesh, sol, Np=450, substeps=8, n_trace=15, seed=42, antithetic=True):
    rng = np.random.default_rng(seed)
    dt = sol["dt"] / substeps
    diff = np.sqrt(2.0 * sol["kappa"])
    velocity = sol["b"] + diff * sol["opt_alpha"]

    n_steps = velocity.shape[0] - 1
    n_pairs = Np // 2
    trajs = np.empty((n_steps + 1, Np, 2), dtype=float)
    trajs[0] = sample_p1_density(mesh, sol["mu0"], Np, rng)

    n_trace = min(n_trace, Np)
    order_y = np.argsort(trajs[0, :, 1])
    trace_idx = order_y[np.linspace(0, Np - 1, n_trace, dtype=int)]

    trace_paths = np.empty((n_steps * substeps + 1, n_trace, 2), dtype=float)
    trace_paths[0] = trajs[0, trace_idx]

    total_hits = 0
    for k in range(n_steps):
        pos = trajs[k].copy()
        for j in range(substeps):
            vn = velocity[k] + (j / substeps) * (velocity[k + 1] - velocity[k])
            en, bt = mesh.interp(pos)
            vp = np.sum(bt[:, :, None] * vn[en], axis=1)
            if antithetic:
                noise = rng.standard_normal(((Np + 1) // 2, 2))
                inc = np.concatenate((noise, -noise[:n_pairs]))
            else:
                inc = rng.standard_normal((Np, 2))
            pos, hits = mesh.reflect_step(pos, pos + dt * vp + diff * np.sqrt(dt) * inc)
            total_hits += hits
            trace_paths[k * substeps + j + 1] = pos[trace_idx]
        trajs[k + 1] = pos

    return trajs, trace_paths, total_hits


# --- Publication Plots (B&W Zebra Obstacles + Mesh + Separate 2x2 Density & Particle Figures) ---

def snapshots(mesh, sol, density, particles, paths, prefix, title=None, tail=0.45):
    nt = len(density) - 1
    substeps = (len(paths) - 1) // nt
    tail_len = max(1, int(tail * nt * substeps))
    vmax = float(np.percentile(density, 99))
    xmin, xmax, ymin, ymax = mesh.bounds
    for kind in ("density", "particles"):
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 3.8), constrained_layout=True)
        if title:
            fig.suptitle(title, fontsize=11, fontweight="bold")
        for ax, k in zip(axes.flat, np.linspace(0, nt, 4, dtype=int)):
            ax.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, facecolor="white",
                                   edgecolor="black", hatch="//////", linewidth=0, zorder=0))
            ax.tripcolor(mesh.tri, np.zeros(mesh.M), shading="flat", cmap="Greys", vmin=0, vmax=1, zorder=1)
            ax.add_collection(LineCollection(mesh.nodes[mesh.bc_edges], colors="black", linewidths=0.85, zorder=5))
            ax.triplot(mesh.tri, color="#555555", lw=0.25, alpha=0.30, zorder=2.5)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            if kind == "density":
                field = ax.tripcolor(mesh.tri, density[k], shading="gouraud", cmap=DENSITY_CMAP,
                                     vmin=0, vmax=vmax, zorder=2)
            else:
                ax.scatter(*particles[k].T, c="#111111", s=3.5, alpha=0.42, linewidths=0, zorder=3)
                end = k * substeps
                for seg in paths[max(0, end-tail_len):end+1].transpose(1, 0, 2):
                    if len(seg) > 1:
                        ax.plot(*seg.T, color="black", lw=0.35, alpha=0.78, zorder=4)
                    ax.scatter(*seg[-1], c="black", edgecolors="white", linewidths=0.3, s=8, zorder=6)
            ax.set_title(rf"$t = {k * sol['dt']:.2f}$", pad=4)
        if kind == "density":
            bar = fig.colorbar(field, ax=list(axes.flat), fraction=0.022, pad=0.02)
            bar.set_label(r"$\rho(t,x)$")
            bar.outline.set_edgecolor("black")
        fig.savefig(str(prefix).format(kind), dpi=240)
        plt.close(fig)


def save_convergence_plot(histories_dict, save_path):

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3), constrained_layout=True)
    panels = [
        (axes[0], "drho_l1", r"$\|\Delta \rho^n\|_{L^1}$", "Fixed-Point Increment"),
        (axes[1], "muT_l1",  r"$\|p_T^n - \mu_T\|_{L^1}$", "Terminal Marginal Error"),
        (axes[2], "sw2_T",   r"$\mathrm{SW}_2(p_T^n, \mu_T)$", "Terminal Sliced $W_2$"),
    ]

    for idx, (label, hist) in enumerate(histories_dict.items()):
        color, line, marker = CURVE_STYLES[idx % len(CURVE_STYLES)]
        n = hist["n"]
        every = max(1, len(n) // 10)
        for ax, key, ylabel, title in panels:
            ax.semilogy(
                n, hist[key],
                color=color, linestyle=line, marker=marker,
                markerfacecolor="white", markersize=4.5, markevery=every,
                lw=1.3, label=label,
            )
            ax.set(xlabel="Iteration $n$", ylabel=ylabel, title=title)
            ax.grid(True, which="both")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(5, len(labels)), fontsize=9)
    fig.savefig(save_path, dpi=240)
    plt.close(fig)
