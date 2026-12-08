import time
import numpy as np
from scipy.special import logsumexp

from fem import build_stencil, feyn_bwd, feyn_fwd
from utils import compute_sw2


def solve_mfrsb(
    mesh,
    field_fn,
    marginals_fn,
    T=1.0,
    Nt=50,
    kappa=0.12,
    theta=0.65,
    tol=1e-5,
    N_iter=60,
    splitting="strang",
    stencil="gh9",
    mc_samples=32,
    seed=555,
    verbose=True,
    initialize_endpoints=False,
    scaling_tol=None,
):
    """
    Single-loop damped Picard-Sinkhorn solver for the density-penalized MF-RSB (Algorithm 1).

    Parameters
    ----------
    mesh : Mesh
    field_fn : callable(mesh, rho, f, t_grid, kappa) -> (b, V)
        Returns drift b of shape (Nt+1, N, d) and reaction potential V of shape (Nt+1, N).
    marginals_fn : callable(nodes, mass) -> (mu0, muT)
        Returns normalized initial and terminal probability densities of shape (N,).
    initialize_endpoints : bool
        Set the initial time and terminal time slices of the first lagged density to the inputs.
    scaling_tol : float or None
        With a value, test the unrelaxed residual against tol, and both terminal
        errors (absolute L1 and the log-scaling increment) against scaling_tol.
        With None, use the damped L1 increment and the absolute terminal L1 error.
    Returns
    -------
    dict
        rho is the damped outer iterate. p = exp(f + h) is the matched sweep,
        and log_s_next seeds the next sweep. cpu_time in history is elapsed
        wall time in seconds.
    """
    if Nt < 1 or N_iter < 1 or min(T, kappa, tol) <= 0 or not 0 < theta <= 1:
        raise ValueError("Invalid grid, diffusion, tolerance or relaxation parameter.")
    if scaling_tol is not None and scaling_tol <= 0:
        raise ValueError("The log-scaling tolerance must be positive.")
    t0 = time.perf_counter()
    dt = T / Nt
    t_grid = np.linspace(0.0, T, Nt + 1)

    mu0, muT = marginals_fn(mesh.nodes, mesh.mass)
    for mu in (mu0, muT):
        if (mu.shape != mesh.mass.shape or np.any(mu <= 0)
                or not np.isclose(mu @ mesh.mass, 1., atol=1e-10, rtol=0)):
            raise ValueError("Endpoint densities must be positive and have unit lumped mass.")
    lgmu0, lgmuT = np.log(mu0), np.log(muT)

    rho = np.full((Nt + 1, mesh.N), 1.0 / mesh.mass.sum())
    if initialize_endpoints:
        rho[0], rho[-1] = mu0, muT
    previous_pair = rho.copy()
    f = np.zeros_like(rho)
    h = np.zeros_like(rho)
    s = np.zeros(mesh.N)

    history = {
        "fixed_res": [], "drho_raw_l1": [], "pair_l1": [],
        "n": [], "drho_l1": [], "drho_inf": [], "q_n": [],
        "mu0_l1": [], "muT_l1": [], "sw2_T": [], "dfT_inf": [],
        "logz_max": [], "err_mass": [], "pe_h": [], "cfl": [],
        "nnz_ratio": [], "cpu_time": [],
    }
    if initialize_endpoints:
        # The original fixed-point histories also record these structural checks.
        history.update(row_err=[], adj_err=[], damped_mass_err=[])
        probe_rng = np.random.default_rng(123)
        u, v = probe_rng.uniform(-0.5, 0.5, (2, mesh.N))
    prev_drho = None
    status = "max_iter"
    previous_b = None

    for n in range(1, N_iter + 1):
        b, V = field_fn(mesh, rho, f, t_grid, kappa)
        if not (np.all(np.isfinite(b)) and np.all(np.isfinite(V))):
            raise FloatingPointError("Nonfinite drift or reaction.")
        # Identical prescribed drifts give exactly the same sparse operators.
        if previous_b is None or not np.array_equal(b, previous_b):
            if np.all(b[:-1] == b[0]) and stencil not in ("mc", "mc_adpt"):
                ops = [build_stencil(mesh, b[0], dt, kappa, stencil, mc_samples, seed)] * Nt
            else:
                ops = [build_stencil(mesh, b[k], dt, kappa, stencil, mc_samples, seed + k)
                       for k in range(Nt)]
            previous_b = b.copy()

        fn = np.empty_like(f)
        hn = np.empty_like(h)
        fn[-1] = s

        # Backward sweep for log(Phi)
        for k in range(Nt - 1, -1, -1):
            if splitting == "strang":
                fn[k] = -0.5 * dt * V[k] + feyn_bwd(ops[k], fn[k + 1] - 0.5 * dt * V[k + 1])
            elif splitting == "lie":
                fn[k] = feyn_bwd(ops[k], fn[k + 1] - dt * V[k + 1])
            else:
                raise ValueError(f"Unknown splitting: {splitting}")

        # Initial endpoint scaling
        hn[0] = lgmu0 - fn[0]

        # Forward adjoint sweep for log(Phi_hat)
        for k in range(Nt):
            if splitting == "strang":
                hn[k + 1] = -0.5 * dt * V[k + 1] + feyn_fwd(
                    ops[k], hn[k] - 0.5 * dt * V[k], mesh.lgm
                )
            elif splitting == "lie":
                hn[k + 1] = -dt * V[k + 1] + feyn_fwd(ops[k], hn[k], mesh.lgm)

        # Terminal endpoint scaling update
        if not np.all(np.isfinite(hn[-1])):
            raise ValueError("The stencil cannot reach a positive target node.")
        s_next = lgmuT - hn[-1]

        # Unnormalized matched pair p = Phi * Phi_hat (Algorithm 1) & relaxed outer update
        logp = fn + hn
        p = np.exp(logp)
        rho_next = (1.0 - theta) * rho + theta * p

        # Diagnostics
        drho_l1 = float(np.max(np.abs(rho_next - rho) @ mesh.mass))
        drho_inf = float(np.max(np.abs(rho_next - rho)))
        q_n = float(drho_l1 / prev_drho) if (prev_drho is not None and prev_drho > 1e-15) else np.nan
        mu0_l1 = float(mesh.mass @ np.abs(p[0] - mu0))
        muT_l1 = float(mesh.mass @ np.abs(p[-1] - muT))
        sw2_T = compute_sw2(mesh.nodes, mesh.mass, p[-1], muT, n_angles=32)
        dfT_inf = float(np.max(np.abs(s_next - s)))

        logz = logsumexp(logp + mesh.lgm[None, :], axis=1)
        logz_max = float(np.max(np.abs(logz)))
        err_mass = float(
            max(np.max(np.abs((p @ mesh.mass) - 1.0)), max(op["row_err"] for op in ops))
        )
        b_norm = np.linalg.norm(b, axis=-1)
        pe_h = float(np.max(b_norm * mesh.node_h[None, :]) / (2.0 * kappa))
        cfl = float(np.max(b_norm / mesh.node_h[None, :]) * dt)
        nnz_ratio = float(np.mean([op["nnz_ratio"] for op in ops]))
        if initialize_endpoints:
            lhs = np.sum(mesh.mass * np.exp(u) * np.exp(feyn_bwd(ops[0], v)))
            rhs = np.sum(mesh.mass * np.exp(feyn_fwd(ops[0], u, mesh.lgm)) * np.exp(v))
            history["adj_err"].append(float(abs(lhs - rhs) / max(1., abs(lhs), abs(rhs))))
            history["row_err"].append(max(op["row_err"] for op in ops))
            history["damped_mass_err"].append(float(np.max(np.abs(rho_next @ mesh.mass - 1))))
        cpu_time = time.perf_counter() - t0

        fixed_res = float(np.max(np.abs(p - rho) @ mesh.mass))
        raw_l1 = float(np.max(np.abs(p - previous_pair) @ mesh.mass))
        pair_mass = float(np.max(np.abs(p @ mesh.mass - 1.0)))
        previous_pair = p
        for key, val in [
            ("fixed_res", fixed_res), ("drho_raw_l1", raw_l1), ("pair_l1", pair_mass),
            ("n", n), ("drho_l1", drho_l1), ("drho_inf", drho_inf), ("q_n", q_n),
            ("mu0_l1", mu0_l1), ("muT_l1", muT_l1), ("sw2_T", sw2_T), ("dfT_inf", dfT_inf),
            ("logz_max", logz_max), ("err_mass", err_mass), ("pe_h", pe_h),
            ("cfl", cfl), ("nnz_ratio", nnz_ratio), ("cpu_time", cpu_time),
        ]:
            history[key].append(val)

        if verbose:
            q_str = f"{q_n:.3f}" if not np.isnan(q_n) else "  ---"
            print(
                f"[Iter {n:02d}] ||drho||_L1: {drho_l1:.2e} | q: {q_str} | "
                f"||p_T - muT||_L1: {muT_l1:.2e} | SW2: {sw2_T:.2e} | "
                f"MassErr: {err_mass:.1e} | t: {cpu_time:.2f}s"
            )

        prev_drho = drho_l1
        rho, f, h, s = rho_next, fn, hn, s_next

        if scaling_tol is None:
            done = drho_l1 <= tol and muT_l1 <= tol
        else:
            done = fixed_res <= tol and max(muT_l1, dfT_inf) <= scaling_tol
        if done:
            status = "converged"
            break

    # f, h, p, b and V all belong to the same completed adjoint sweep.
    # s is the updated scaling available for a subsequent sweep.
    # Optimal feedback control alpha* = sqrt(2*kappa) * grad(log Phi)
    opt_alpha = np.sqrt(2.0 * kappa) * mesh.grad(f)

    return {
        "status": status,
        "log_s_next": s,
        "rho": rho,
        "p": p,
        "f": f,
        "h": h,
        "b": b,
        "V": V,
        "opt_alpha": opt_alpha,
        "mu0": mu0,
        "muT": muT,
        "t_grid": t_grid,
        "dt": dt,
        "T": T,
        "kappa": kappa,
        "history": history,
    }
