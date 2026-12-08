Numerical solver for dynamic **Mean-Field Reflected Schrödinger Bridges (MF-RSB)** with running density penalization and normal Skorokhod boundary reflection on non-convex domains $U \subset \mathbb{R}^2$.

![2D MF-RSB Simulation](assets/mfrsb_2d_i.gif)
*(Replace `assets/mfrsb_2d_i.gif` with your generated animation via `python simulate.py --model i --gif`)*

## Mathematical Formulation

Given initial and terminal probability densities $\mu_0, \mu_T$ on a bounded domain $U$ with outward unit normal $n$, we seek an optimal controlled path law $\mathbb{P}$ solving

$$
\inf_{(\mathbb{P}, \alpha)} \int_0^T \int_U \left[ \frac{1}{2} \|\alpha(t,x)\|^2 + c(x, \rho_t(x)) \right] \rho_t(x)\,dx\,dt
$$

subject to the reflected McKean–Vlasov stochastic differential equation

$$
dX_t = \big[b(t, X_t, \rho_t) + \sqrt{2\kappa}\,\alpha(t, X_t)\big]\,dt + \sqrt{2\kappa}\,dW_t - n(X_t)\,dK_t, \qquad X_0 \sim \mu_0, \; X_T \sim \mu_T.
$$

First-order optimality characterizes the optimal feedback control $\alpha^* = \sqrt{2\kappa}\nabla \log \Phi$ and marginal flow $\rho = \Phi \hat{\Phi}$ through a coupled forward–backward parabolic system with homogeneous Neumann ($\partial_n \Phi = 0$) and zero-flux boundary conditions.

## Numerical Method

* **Single-Loop Damped Picard–Sinkhorn Iteration:** Freezes the nonlocal drift $b[\rho]$ and reaction potential $V(t,x)$, executes one log-domain forward–backward Sinkhorn sweep, and applies outer relaxation $\rho^{n+1} = (1-\theta)\rho^n + \theta p^{n+1}$.
* **Structure-Preserving $P_1$ Semi-Lagrangian Discretization:** Constructs nonnegative, row-stochastic transition matrices $\Pi_k^n$ on unstructured triangular meshes using 9-point Gauss–Hermite quadrature (`gh9`) and exact multi-bounce ray-segment boundary reflection. Forward propagation uses the exact lumped-mass adjoint $(\Pi_k^n)^\dagger = M_{\mathrm{lump}}^{-1}(\Pi_k^n)^\top M_{\mathrm{lump}}$, preserving positivity and discrete mass conservation without linear PDE solves.
* **Strang Operator Splitting:** Separates the conservative reflected transport step from the nonlinear interaction and density-penalization reaction terms $R_k^n = \operatorname{diag}(e^{-\Delta t V_k^n / 2})$.

## Repository Structure

* `fem.py` — Unstructured $P_1$ mesh operators, barycentric interpolation, multi-bounce ray-segment reflection, and log-domain Semi-Lagrangian sweeps.
* `solver.py` — Damped single-loop Picard–Sinkhorn solver (`solve_mfrsb`).
* `utils.py` — Gmsh obstacle domain generator, 32-direction sliced Wasserstein-2 ($SW_2$) metric, 8-substep reflected Euler–Maruyama particle simulator, and PNG/GIF plotting helpers.
* `simulate.py` — Entry point containing baseline 2D maze models (nonlocal Gaussian convolution, nonlinear circulation with quadratic congestion, time-varying drift, and boundary-weighted congestion).

## Quickstart

```bash
pip install numpy scipy matplotlib gmsh pillow

# Run baseline convolution + forcing model (i) and export GIF + diagnostic plots
python simulate.py --model i --gif

# Run nonlinear circulation + quadratic congestion model (ii)
python simulate.py --model ii --gif

# Run boundary-penalized wall-avoidance model
python simulate.py --model wall --kappa 0.06 --theta 0.45 --gif