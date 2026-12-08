```markdown
# Density-Penalized Mean-Field Reflected Schrödinger Bridge (MF-RSB)


![2D MF-RSB Simulation](assets/mfrsb_2d.gif)


## Mathematical Formulation

Given initial and terminal probability densities $\mu_0, \mu_T$ on a bounded domain $U$ with outward unit normal $n$, we seek an optimal controlled path law $\mathbb{P}$ solving

$$
\inf_{(\mathbb{P}, \alpha)} \int_0^T \int_U \left[ \frac{1}{2} \|\alpha(t,x)\|^2 + c(x, \rho_t(x)) \right] \rho_t(x)\,dx\,dt
$$

subject to the reflected McKean–Vlasov stochastic differential equation

$$
dX_t = \big[b(t, X_t, \rho_t) + \sqrt{2\kappa}\,\alpha(t, X_t)\big]\,dt + \sqrt{2\kappa}\,dW_t - n(X_t)\,dK_t, \qquad X_0 \sim \mu_0, \; X_T \sim \mu_T.
$$



## Repository Structure

* `fem.py` — Unstructured $P_1$ mesh operators, barycentric interpolation, multi-bounce ray-segment reflection, and log-domain Semi-Lagrangian sweeps.
* `solver.py` — Damped single-loop Picard–Sinkhorn solver (`solve_mfrsb`).
* `utils.py` — Gmsh obstacle domain generator, 32-direction sliced Wasserstein-2 ($SW_2$) metric, 8-substep reflected Euler–Maruyama particle simulator, and PNG/GIF plotting helpers.
* `simulate.py` — Entry point containing baseline 2D maze models (nonlocal Gaussian convolution, nonlinear circulation with quadratic congestion, time-varying drift, and boundary-weighted congestion).

## Quickstart

run small end-to-end sciprt in `playground.ipynb` with less than 200 code to generate above GIF. (the file will be dispatched to `assets/mfrsb_2d.gif`)