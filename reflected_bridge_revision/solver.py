"""Single-loop Picard--Sinkhorn in standard Hopf--Cole variables."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.special import logsumexp
from scipy.integrate import trapezoid

from fem import Ekern
from utils import compute_w2_marginal, free_energy


@dataclass
class Config:
    name_path: str = "results"
    T: float = 1.0
    Nt: int = 40
    h_min: float = 0.028
    h_max: float = 0.04
    kappa: float = 0.12
    gamma: float = 0.02
    sigma: float = 0.35
    N_iter: int = 60
    tol: float = 1e-5
    terminal_tol: float = 1e-5
    theta: float = 0.65
    splitting: str = "strang"
    mc_samples: int = 32
    stencil: str = "gh9"
    seed: int = 555
    verbose: bool = True
    congestion_coeff: float = 0.0
    congestion_power: float = 2.0


@dataclass
class PowerCost:
    """Per-time cost g = integral a*rho^p/p. Both methods accept a full time grid."""
    coefficient: float = 0.0
    power: float = 2.0

    def __post_init__(self):
        if self.power < 1 or self.coefficient < 0:
            raise ValueError("Power congestion requires power >= 1 and coefficient >= 0.")

    def value(self, mesh, times, rho):
        return (self.coefficient / self.power) * (rho**self.power @ mesh.mass)

    def variation(self, mesh, times, rho):
        return self.coefficient * rho**(self.power - 1)


def solve_mfrsb(mesh, E, SL, c, marginals_func, logger=None, cost=None):
    """E supplies drift and its density adjoint in the lumped inner products.
    cost.value returns g(t_k,rho_k); cost.variation its lumped density derivative.
    rho is the physical factor product of the returned sweep; rho_lag froze b,V.
    """
    if (c.Nt < 1 or c.N_iter < 1 or c.T <= 0 or c.kappa <= 0
            or not 0 < c.theta <= 1 or min(c.tol, c.terminal_tol) <= 0):
        raise ValueError("Invalid time grid, diffusivity, iteration count, damping or tolerance.")
    if c.splitting not in ("lie", "strang"):
        raise ValueError("splitting must be lie or strang")
    if cost is None:
        cost = PowerCost(c.congestion_coeff, c.congestion_power)

    dt = c.T / c.Nt
    times = np.linspace(0, c.T, c.Nt + 1)
    mass = mesh.mass
    mu0, muT = (np.asarray(v, dtype=float) for v in marginals_func(mesh.nodes, mass))
    for mu in (mu0, muT):
        if mu.shape != mass.shape or np.any(mu <= 0) or not np.isclose(mu @ mass, 1., atol=1e-10, rtol=0):
            raise ValueError("Endpoint nodal densities must be strictly positive with unit lumped mass.")

    rho = np.full((c.Nt + 1, mesh.N), 1.0 / mass.sum())
    rho[0], rho[-1] = mu0, muT
    f = np.zeros_like(rho)
    log_s = f[-1].copy()
    pair_prev = rho.copy()
    prev_l1 = prev_raw_l1 = np.nan
    start = time.perf_counter()
    history = []
    status = "max_iter"

    for n in range(1, c.N_iter + 1):
        rho_lag = rho
        grad_lag = np.array([mesh.compute_relative_grad(row) for row in f])
        b = E.drift(mesh, times, rho_lag)
        V = cost.variation(mesh, times, rho_lag) - E.density_adjoint(
            mesh, times, rho_lag, rho_lag[:, :, None] * grad_lag)
        if not np.all(np.isfinite(V)) or not np.all(np.isfinite(b)):
            raise FloatingPointError("Nonfinite model coefficients.")
        ops = [SL.build(mesh, bk, dt, c.kappa, c.stencil, c.mc_samples, c.seed) for bk in b[:-1]]
        # Strang uses both endpoints. Lie places the whole reaction at the right.
        left = -0.5 * dt * V[:-1] if c.splitting == "strang" else np.zeros_like(V[:-1])
        right = -(0.5 if c.splitting == "strang" else 1.0) * dt * V[1:]
        f = np.empty_like(rho)
        h = np.empty_like(rho)
        f[-1] = log_s
        for k in reversed(range(c.Nt)):
            f[k] = left[k] + ops[k].feyn_bwd(f[k+1] + right[k])
        h[0] = np.log(mu0) - f[0]
        for k, op in enumerate(ops):
            h[k+1] = right[k] + op.feyn_fwd(h[k] + left[k])
        if not np.isfinite(h[-1]).all():
            raise ValueError("A positive target node is unreachable by this discrete propagation.")

        # Keep the old terminal factor in f. The new scaling seeds the next sweep.
        log_s = np.log(muT) - h[-1]
        log_pair = f + h
        logz = logsumexp(log_pair + np.log(mass), axis=1)
        pair = np.exp(log_pair)
        terminal_l1 = float(np.abs(pair[-1] - muT) @ mass)
        rho = (1 - c.theta) * rho_lag + c.theta * pair
        raw_l1 = float(np.max(np.abs(pair - pair_prev) @ mass))
        fixed_res = float(np.max(np.abs(pair - rho_lag) @ mass))
        damped_l1 = c.theta * fixed_res
        bn = np.linalg.norm(b, axis=-1)
        record = dict(
            n=n, drho_l1=damped_l1, drho_raw_l1=raw_l1, fixed_res=fixed_res,
            drho_inf=float(np.max(np.abs(rho - rho_lag))),
            q_l1=float(damped_l1 / prev_l1) if prev_l1 > 1e-15 else np.nan,
            q_raw=float(raw_l1 / prev_raw_l1) if prev_raw_l1 > 1e-15 else np.nan,
            terminal_res=float(np.max(np.abs(log_s - f[-1]))),
            pair_l1=float(np.max(np.abs(pair @ mass - 1))),
            mu0_l1=float(np.abs(pair[0] - mu0) @ mass), muT_l1=terminal_l1,
            w2_T=compute_w2_marginal(mesh.nodes, mass, pair[-1], muT),
            logz_max=float(np.max(np.abs(logz))),
            err_mass=float(np.max(np.abs(rho @ mass - 1))),
            pe_h=float(np.max(bn * mesh.node_h) / (2*c.kappa)),
            cfl=float(dt * np.max(bn / mesh.node_h)),
            row_err=float(max(op.row_err for op in ops)), adj_err=float(ops[0].adjoint_error()),
            nnz_row=float(np.mean([op.P.nnz / mesh.N for op in ops])),
            cpu_time=time.perf_counter()-start)
        history.append(record)
        if logger is not None:
            logger.log_step(record, verbose=c.verbose)
        # Scaling residual also controls relative endpoint errors on small positive tails.
        if fixed_res <= c.tol and terminal_l1 <= c.terminal_tol and record["terminal_res"] <= c.terminal_tol:
            status = "converged"
            break
        prev_l1, prev_raw_l1, pair_prev = damped_l1, raw_l1, pair

    alpha = np.sqrt(2*c.kappa) * np.array([mesh.compute_relative_grad(row) for row in f])
    rate = 0.5 * ((pair * np.sum(alpha**2, axis=-1)) @ mass) + cost.value(mesh, times, pair)
    return dict(status=status, history=history, rho=pair, rho_lag=rho_lag, rho_damped=rho,
                f=f, h=h, b=b, V=V, mu0=mu0, muT=muT, opt_alpha=alpha, dt=dt, T=c.T,
                kappa=c.kappa, action=float(trapezoid(rate, x=times)),
                free_energy=free_energy(mesh, E, pair, c.kappa) if isinstance(E, Ekern) else None,
                endtime=time.perf_counter()-start)



