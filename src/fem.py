import numpy as np
from scipy.sparse import block_diag, csr_matrix, diags
from scipy.spatial import cKDTree
import matplotlib.tri as mtri


class Mesh:
    """Unstructured 2D P1 finite element mesh with exact ray-segment boundary reflection."""

    def __init__(self, nodes, elements, bounds=None):
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = np.asarray(elements, dtype=int)
        self.bounds = bounds
        self.N, self.M = len(self.nodes), len(self.elements)

        if len(np.unique(self.elements)) < self.N:
            raise ValueError("Mesh contains unreferenced nodes.")

        # Element Jacobians, areas, and P1 basis gradients
        xe = self.nodes[self.elements]  # (M, 3, 2)
        J = np.stack((xe[:, 1] - xe[:, 0], xe[:, 2] - xe[:, 0]), axis=-1)
        detJ = np.linalg.det(J)
        if np.any(np.abs(detJ) < 1e-14):
            raise ValueError("Degenerate triangle detected in mesh.")

        self.area = 0.5 * np.abs(detJ)
        self.invJ = np.linalg.inv(J)
        nxa, nxb = self.invJ[:, 0, :], self.invJ[:, 1, :]
        self.basis_grad = np.stack([-(nxa + nxb), nxa, nxb], axis=1)  # (M, 3, 2)

        # Lumped mass matrix M_lump = diag(m_i) and local mesh size h_i
        self.mass = np.bincount(
            self.elements.ravel(), weights=np.repeat(self.area / 3.0, 3), minlength=self.N
        )
        self.lgm = np.log(self.mass)
        # Element diameter and mean adjacent diameter at each vertex.
        diameter = np.max(np.linalg.norm(xe - np.roll(xe, 1, axis=1), axis=2), axis=1)
        self.h_max = float(diameter.max())
        self.node_h = np.bincount(self.elements.ravel(), weights=np.repeat(diameter, 3))
        self.node_h /= np.bincount(self.elements.ravel())

        # Recovered nodal gradient operators: (D_l)_{ij} = m_i^{-1} \int \beta_i \partial_{x_l}\beta_j dx
        rows = np.repeat(self.elements, 3, axis=1).ravel()
        cols = np.tile(self.elements, (1, 3)).ravel()
        wg = (self.area[:, None, None] / 3.0) * self.basis_grad
        self.Dx = csr_matrix(
            (np.tile(wg[:, :, 0], (1, 3)).ravel() / self.mass[rows], (rows, cols)),
            shape=(self.N, self.N),
        )
        self.Dy = csr_matrix(
            (np.tile(wg[:, :, 1], (1, 3)).ravel() / self.mass[rows], (rows, cols)),
            shape=(self.N, self.N),
        )

        # Triangulation point-locator
        self.tri = mtri.Triangulation(self.nodes[:, 0], self.nodes[:, 1], self.elements)
        self.finder = self.tri.get_trifinder()

        # Extract exterior & obstacle boundary edges (degree-1 edges) and outward normals
        all_edges = np.sort(
            np.vstack([self.elements[:, [0, 1]], self.elements[:, [1, 2]], self.elements[:, [2, 0]]]),
            axis=1,
        )
        unique_edges, counts = np.unique(all_edges, axis=0, return_counts=True)
        self.bc_edges = unique_edges[counts == 1]

        self.wall_a = self.nodes[self.bc_edges[:, 0]]
        self.wall_e = self.nodes[self.bc_edges[:, 1]] - self.wall_a
        self.wall_mid = self.wall_a + 0.5 * self.wall_e

        self.wall_normal = np.column_stack([self.wall_e[:, 1], -self.wall_e[:, 0]])
        self.wall_normal /= np.linalg.norm(self.wall_normal, axis=1, keepdims=True)

        edge_to_ele = {
            tuple(sorted((el[a], el[b]))): j
            for j, el in enumerate(self.elements)
            for a, b in ((0, 1), (1, 2), (2, 0))
        }
        self.wall_owner = np.array([edge_to_ele[tuple(e)] for e in self.bc_edges])
        centers = xe.mean(axis=1)
        flip = np.sum(self.wall_normal * (centers[self.wall_owner] - self.wall_mid), axis=1) > 0
        self.wall_normal[flip] *= -1.0

        self.wall_tree = cKDTree(self.wall_mid, balanced_tree=True)
        self.wall_radius = 0.5 * float(np.linalg.norm(self.wall_e, axis=1).max())

        # The nearest midpoint supplies an upper bound on the segment distance.
        # Every closer segment has a midpoint within that bound plus its half length.
        dist, _ = self.wall_tree.query(self.nodes)
        nearby = self.wall_tree.query_ball_point(self.nodes, dist + self.wall_radius + 1e-12)
        i = np.repeat(np.arange(self.N), [len(w) for w in nearby])
        j = np.concatenate(nearby)
        t = np.clip(np.sum((self.nodes[i] - self.wall_a[j]) * self.wall_e[j], axis=1)
                    / np.sum(self.wall_e[j] ** 2, axis=1), 0.0, 1.0)
        self.d_wall = np.full(self.N, np.inf)
        np.minimum.at(self.d_wall, i, np.linalg.norm(self.nodes[i] - self.wall_a[j]
                                                     - t[:, None] * self.wall_e[j], axis=1))

    def grad(self, f):
        """Nodal P1 gradient for shape (N,) or (Nt+1, N)."""
        if f.ndim == 1:
            return np.column_stack([self.Dx @ f, self.Dy @ f])
        return np.stack([(self.Dx @ f.T).T, (self.Dy @ f.T).T], axis=-1)

    def interp(self, pts):
        """Barycentric P1 weights for points pts of shape (P, 2)."""
        e = self.finder(pts[:, 0], pts[:, 1])
        enodes = np.zeros((len(pts), 3), dtype=int)
        betas = np.zeros((len(pts), 3), dtype=float)
        isin = e != -1

        if np.any(isin):
            ei = e[isin]
            l12 = np.einsum("abc,ac->ab", self.invJ[ei], pts[isin] - self.nodes[self.elements[ei, 0]])
            lam = np.maximum(np.column_stack([1.0 - l12.sum(1), l12]), 0.0)
            enodes[isin] = self.elements[ei]
            betas[isin] = lam / lam.sum(1, keepdims=True)

        if np.any(~isin):
            out = pts[~isin]
            _, cand = self.wall_tree.query(out, k=min(4, len(self.wall_a)))
            cand = np.atleast_2d(cand)
            sa, we = self.wall_a[cand], self.wall_e[cand]
            t = np.clip(np.sum((out[:, None] - sa) * we, axis=2) / np.sum(we * we, axis=2), 0.0, 1.0)
            proj = sa + t[:, :, None] * we
            best = np.linalg.norm(out[:, None] - proj, axis=2).argmin(axis=1)
            idx = np.arange(len(out))
            own = self.wall_owner[cand[idx, best]]
            l12 = np.einsum(
                "abc,ac->ab", self.invJ[own], proj[idx, best] - self.nodes[self.elements[own, 0]]
            )
            lam = np.maximum(np.column_stack([1.0 - l12.sum(1), l12]), 0.0)
            enodes[~isin] = self.elements[own]
            betas[~isin] = lam / lam.sum(1, keepdims=True)

        return enodes, betas

    def reflect_step(self, start, proposal, max_bounces=8):
        """Exact multi-bounce ray-segment normal reflection from `start` to `proposal`."""
        pos = np.asarray(start, dtype=float).copy()
        disp = np.asarray(proposal, dtype=float) - pos
        hits = 0
        end = np.empty_like(pos)
        active = np.arange(len(pos))

        def cross2d(u, v):
            return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        for bounce in range(max_bounces + 1):
            radius = 0.5 * np.linalg.norm(disp, axis=1) + self.wall_radius + 1e-10
            nearby = self.wall_tree.query_ball_point(pos + 0.5 * disp, radius)
            p_ids = np.repeat(np.arange(len(pos)), [len(w) for w in nearby])
            if not len(p_ids):
                break
            w_ids = np.concatenate([w for w in nearby if w])

            mv, wv = disp[p_ids], self.wall_e[w_ids]
            delta = self.wall_a[w_ids] - pos[p_ids]
            den = cross2d(mv, wv)
            valid = np.abs(den) > 1e-15

            ht = np.full(len(p_ids), np.inf)
            hp = np.full(len(p_ids), np.inf)
            ht[valid] = cross2d(delta[valid], wv[valid]) / den[valid]
            hp[valid] = cross2d(delta[valid], mv[valid]) / den[valid]

            is_hit = (
                valid
                & (ht >= -1e-9)
                & (ht < 1.0 - 1e-12)
                & (hp >= -1e-9)
                & (hp <= 1.0 + 1e-9)
                & (np.sum(mv * self.wall_normal[w_ids], axis=1) > 1e-14)
            )

            first_time = np.full(len(pos), np.inf)
            np.minimum.at(first_time, p_ids[is_hit], np.maximum(ht[is_hit], 0.0))
            collided = np.isfinite(first_time)
            if not np.any(collided):
                break

            if bounce == max_bounces:
                raise RuntimeError("Reflection budget exhausted; reduce dt or increase max_bounces.")

            hits += int(np.sum(collided))
            hit_wall = np.full(len(pos), len(self.wall_e))
            is_first = np.zeros(len(p_ids), bool)
            is_first[is_hit] = np.abs(ht[is_hit] - first_time[p_ids[is_hit]]) < 1e-8
            np.minimum.at(hit_wall, p_ids[is_first], w_ids[is_first])

            end[active[~collided]] = pos[~collided] + disp[~collided]
            active = active[collided]
            pos = pos[collided]
            disp = disp[collided]

            n = self.wall_normal[hit_wall[collided]]
            th = first_time[collided, None]
            pos += th * disp - 1e-10 * n
            rem = (1.0 - th) * disp
            disp = rem - 2.0 * np.sum(rem * n, axis=1, keepdims=True) * n

        end[active] = pos + disp
        return end, hits


class Mesh1D:
    """Uniform P1 grids on one or more disjoint reflecting intervals."""
    def __init__(self, nodes_per_interval=181, intervals=((-1.0, 1.0),)):
        x = [np.linspace(a, b, nodes_per_interval) for a, b in intervals]
        self.nodes = np.concatenate(x)[:, None]
        self.N = len(self.nodes)
        self.interval_nodes = nodes_per_interval
        self.left = np.repeat([a for a, b in intervals], nodes_per_interval)
        self.length = np.repeat([b-a for a, b in intervals], nodes_per_interval)
        self.node_h = self.length / (nodes_per_interval - 1)
        self.h_max = float(self.node_h.max())
        self.mass = self.node_h.copy()
        self.mass[::nodes_per_interval] *= 0.5
        self.mass[nodes_per_interval-1::nodes_per_interval] *= 0.5
        self.lgm = np.log(self.mass)
        gradients = []
        for (lower, upper), grid in zip(intervals, x):
            n = len(grid)
            dx = (upper - lower) / (n - 1)
            D = diags([-np.ones(n-1), np.ones(n-1)], [-1, 1], shape=(n, n)).tolil() / (2*dx)
            D[0, 0], D[0, 1] = -1/dx, 1/dx
            D[-1, -2], D[-1, -1] = -1/dx, 1/dx
            gradients.append(D)
        self.D = block_diag(gradients, format="csr")

    def grad(self, f):
        return ((self.D @ f.T).T)[..., None]


def get_quadrature(spec="gh9", ns=32, seed=555):
    """2D moment-matching diffusion quadrature stencils."""
    if spec == "axial4":
        pts = np.sqrt(2.0) * np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        w = np.full(4, 0.25)
    elif spec == "axial5":
        pts = np.sqrt(6.0) * np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        w = np.array([2.0 / 3.0, 1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0])
    elif spec == "gh9":
        z1 = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
        w1 = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
        Z1, Z2 = np.meshgrid(z1, z1)
        pts = np.column_stack([Z1.ravel(), Z2.ravel()])
        w = np.outer(w1, w1).ravel()
    elif spec in ("mc", "mc_adpt"):
        if ns < 4 or ns % 2 != 0:
            raise ValueError("mc_adpt requires an even sample count ns >= 4.")
        half = np.random.default_rng(seed).standard_normal((ns // 2, 2))
        pts = np.vstack([half, -half])
        w = np.full(ns, 1.0 / ns)
    else:
        raise ValueError(f"Unknown quadrature stencil: {spec}")
    return pts, w


def build_stencil(mesh, b_k, dt, kappa, spec="gh9", ns=32, seed=555):
    """Assemble sparse row-stochastic Semi-Lagrangian transition operator Pi_k."""
    if isinstance(mesh, Mesh1D):
        if spec not in ("gh9", "gh3"):
            raise ValueError("The interval experiments use the three-point Gaussian rule.")
        z = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
        ws = np.array([1/6, 2/3, 1/6])
        y = mesh.nodes + dt * b_k + np.sqrt(2.0 * kappa * dt) * z
        length, left = mesh.length[:, None], mesh.left[:, None]
        y = (left + length) - np.abs((y - left) % (2 * length) - length)
        coord = np.clip((y - left) * (mesh.interval_nodes - 1) / length, 0, mesh.interval_nodes - 1)
        base = np.minimum(coord.astype(int), mesh.interval_nodes - 2)
        frac = coord - base
        base += (np.arange(mesh.N) // mesh.interval_nodes * mesh.interval_nodes)[:, None]
        cols = np.stack((base, base + 1), axis=-1).ravel()
        rows = np.repeat(np.arange(mesh.N), 6)
        weights = (np.stack((1 - frac, frac), axis=-1) * ws[None, :, None]).ravel()
    else:
        pts, ws = get_quadrature(spec, ns, seed)
        displacement = dt * b_k[None] + np.sqrt(2.0 * kappa * dt) * pts[:, None]
        xp = mesh.nodes[None] + displacement
        # The ball of radius d_wall around a vertex lies inside the domain.
        can_hit = np.sum(displacement**2, axis=-1) >= (mesh.d_wall[None] - 1e-12).clip(0)**2
        q, i = np.nonzero(can_hit)
        if len(i):
            xp[q, i], _ = mesh.reflect_step(mesh.nodes[i], xp[q, i])
        verts, betas = mesh.interp(xp.reshape(-1, 2))
        rows = np.repeat(np.tile(np.arange(mesh.N), len(ws)), 3)
        cols = verts.ravel()
        weights = (np.repeat(ws, mesh.N)[:, None] * betas).ravel()

    keep = weights > 1e-14
    P = csr_matrix((weights[keep], (rows[keep], cols[keep])), shape=(mesh.N, mesh.N))
    P.sum_duplicates()
    P.eliminate_zeros()

    src = np.repeat(np.arange(mesh.N), np.diff(P.indptr))
    dst = P.indices.copy()
    lgw = np.log(P.data)
    row_err = float(np.max(np.abs(np.asarray(P.sum(axis=1)).ravel() - 1.0)))
    nnz_ratio = float(P.nnz / (mesh.N ** 2))
    return {"src": src, "dst": dst, "lgw": lgw, "row_err": row_err, "nnz_ratio": nnz_ratio}


def feyn_bwd(op, logv):
    """Log-domain backward propagation: log(Pi_k @ exp(logv))."""
    out = np.full(len(logv), -np.inf)
    np.logaddexp.at(out, op["src"], op["lgw"] + logv[op["dst"]])
    return out


def feyn_fwd(op, logv, lgm):
    """Log-domain lumped-mass adjoint propagation: log(M^{-1} Pi_k^T M @ exp(logv))."""
    out = np.full(len(logv), -np.inf)
    np.logaddexp.at(out, op["dst"], op["lgw"] + logv[op["src"]] + lgm[op["src"]])
    return out - lgm
