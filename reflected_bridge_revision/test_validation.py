"""Run with python -m unittest -v test_validation (no Gmsh needed)."""
import unittest
import numpy as np
from numpy.testing import assert_allclose

from fem import (DOM, Mesh, Mesh1D, Ekern, NonlinearDrift, IndependentDrift,
                 StencilOps, SLStencil1D, quadrature)
from solver import Config, PowerCost, solve_mfrsb


def square():
    return Mesh(np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]),
                np.array([[0, 1, 2], [0, 2, 3]]), DOM(bounds=(0., 1., 0., 1.)))


def marginals(nodes, mass):
    x = nodes[:, 0]
    a, b = np.exp(-2*(x+0.25)**2), np.exp(-2*(x-0.32)**2)
    return a/(a @ mass), b/(b @ mass)


class Validation(unittest.TestCase):
    def test_density_derivatives(self):
        mesh = square()
        times = np.array([0., 0.4, 1.])
        rng = np.random.default_rng(91)
        rho = rng.uniform(0.4, 1.6, (3, mesh.N))
        direction = rng.normal(size=rho.shape)
        direction -= ((direction @ mesh.mass) / mesh.mass.sum())[:, None]
        vector = rng.normal(size=(3, mesh.N, 2))
        eps = 1e-5
        for model in (Ekern(mesh.nodes, .4, .8, background=.08),
                      NonlinearDrift(mesh.nodes), IndependentDrift()):
            with self.subTest(model=type(model).__name__):
                delta_b = (model.drift(mesh, times, rho+eps*direction)
                           - model.drift(mesh, times, rho-eps*direction))/(2*eps)
                expected = np.einsum("tid,tid,i->t", delta_b, vector, mesh.mass)
                actual = (model.density_adjoint(mesh, times, rho, vector)*direction) @ mesh.mass
                assert_allclose(actual, expected, atol=1e-9)
        cost = PowerCost(.3, 2.5)
        diff = (cost.value(mesh, times, rho+eps*direction)
                - cost.value(mesh, times, rho-eps*direction))/(2*eps)
        assert_allclose(diff, (cost.variation(mesh, times, rho)*direction) @ mesh.mass, atol=1e-9)

    def test_nonlinear_witness(self):
        mesh = square()
        times = np.array([0.])
        model = NonlinearDrift(mesh.nodes)
        rho = np.ones((1, mesh.N))
        delta = np.array([[.3, -.3, -.15, .0]])
        delta -= delta @ mesh.mass
        a = model.drift(mesh, times, rho+delta)
        b = model.drift(mesh, times, rho-delta)
        self.assertGreater(np.max(abs((a+b)/2 - model.drift(mesh, times, rho))), 1e-6)

    def test_geometry_and_adjoint(self):
        mesh = square()
        pts, hits = mesh.reflect_step([[0.8, 0.4]], [[1.3, 0.5]])
        self.assertEqual(hits, 1)
        assert_allclose(pts, [[0.7, 0.5]], atol=1e-9)
        for spec in ("axial4", "axial5", "gh9"):
            xi, w = quadrature(spec)
            assert_allclose(w @ xi, 0, atol=1e-14)
            assert_allclose(xi.T @ (w[:, None]*xi), np.eye(2), atol=1e-14)
            op = StencilOps.build(mesh, np.zeros_like(mesh.nodes), .01, .12, spec)
            self.assertLess(op.row_err, 1e-12)
            self.assertLess(op.adjoint_error(), 1e-12)

    def test_segment_crosses_hole_with_interior_endpoint(self):
        axis = np.array([0., 1., 1.2, 3.])
        nodes = np.array([(x, y) for y in axis for x in axis])
        cells = []
        for j in range(3):
            for i in range(3):
                if (i, j) == (1, 1):
                    continue
                v = 4*j+i
                cells.extend([(v, v+1, v+5), (v, v+5, v+4)])
        mesh = Mesh(nodes, np.array(cells), DOM(bounds=(0., 3., 0., 3.)))
        self.assertGreaterEqual(mesh.find(1.3, 1.1), 0)
        foot, hits = mesh.reflect_step([[.9, 1.1]], [[1.3, 1.1]])
        self.assertEqual(hits, 1)
        assert_allclose(foot, [[.7, 1.1]], atol=1e-9)

    def test_general_cost_and_gaussian_reaction_in_solver(self):
        # Nonlocal running cost g(rho)=1/2 (integral x*rho)^2.
        class MomentCost:
            def value(self, mesh, times, rho):
                return .5 * (rho @ (mesh.mass * mesh.nodes[:, 0]))**2

            def variation(self, mesh, times, rho):
                moment = rho @ (mesh.mass * mesh.nodes[:, 0])
                return moment[:, None] * mesh.nodes[:, 0]

        mesh = Mesh1D(19)
        model = Ekern(mesh.nodes, gamma=.3, sigma=.5, background=.08)
        cost = MomentCost()
        c = Config(Nt=8, N_iter=2, tol=1e-12)
        prior = solve_mfrsb(mesh, model, SLStencil1D, c, marginals, cost=cost)
        c.N_iter += 1
        sol = solve_mfrsb(mesh, model, SLStencil1D, c, marginals, cost=cost)
        k = 3
        rho = sol["rho_lag"][k]
        q = rho*mesh.compute_relative_grad(prior["f"][k])[:,0]
        x = mesh.nodes[:,0]
        distance = x[:,None] - x[None,:]  # evaluating y minus density input x
        grad_w = model.gamma * distance / model.sigma**2 * np.exp(-.5*(distance/model.sigma)**2)
        expected = (rho @ (mesh.mass*x))*x - (mesh.mass*q) @ grad_w
        assert_allclose(sol["V"][k], expected)
        self.assertGreater(np.max(abs((mesh.mass*q) @ grad_w)), .01)

    def test_bridge_and_matched_fields(self):
        mesh = Mesh1D(25)
        for model, name in ((IndependentDrift(), "lie"), (NonlinearDrift(mesh.nodes), "strang"),
                            (Ekern(mesh.nodes, background=.08), "strang")):
            with self.subTest(model=type(model).__name__):
                c = Config(Nt=12, N_iter=200, kappa=.25, splitting=name, congestion_coeff=.01)
                sol = solve_mfrsb(mesh, model, SLStencil1D, c, marginals)
                self.assertEqual(sol["status"], "converged")
                pair = np.exp(sol["f"] + sol["h"])
                assert_allclose(sol["rho"], pair)
                assert_allclose(pair @ mesh.mass, 1., atol=1e-12)
                assert_allclose(pair[0], sol["mu0"], atol=1e-12)
                self.assertLess(np.abs(pair[-1]-sol["muT"]) @ mesh.mass, c.terminal_tol)
                times = np.linspace(0,c.T,c.Nt+1)
                assert_allclose(sol["b"], model.drift(mesh, times, sol["rho_lag"]))
                self.assertTrue(np.isfinite(sol["action"]))

    def test_reaction_sign_and_terminal_order(self):
        mesh = Mesh1D(31)
        for splitting in ("lie", "strang"):
            # A constant cost adds exactly a scalar exponential to the backward factor.
            c = Config(Nt=8, N_iter=1, theta=1e-8, splitting=splitting)
            sol = solve_mfrsb(mesh, IndependentDrift(), SLStencil1D, c, marginals,
                              cost=PowerCost(.35, 1))
            assert_allclose(sol["V"], .35)
            assert_allclose(sol["f"][0], -.35*c.T, atol=1e-12)
            self.assertEqual(sol["status"], "max_iter")
            self.assertGreater(sol["history"][0]["muT_l1"], .01)
            assert_allclose(sol["f"][-1], 0.)


if __name__ == "__main__":
    unittest.main()
