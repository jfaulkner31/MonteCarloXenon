"""Physics and boundary-condition checks for the slab S_N solver."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq

from DiscreteOrdinates1D.Sn import Cell, SnSolver


class TestSnSolver(unittest.TestCase):
    def make_solver(self, **kwargs):
        settings = dict(bounds=[0, 0.2, 0.8, 2, 4], sigmaA=0.2, sigmaF=0.1,
                        sigmaTotal=1.0, nubar=2.4, quadrature_order=8,
                        left_bc="reflective", right_bc="reflective")
        settings.update(kwargs)
        return SnSolver(**settings)

    def check_balance(self, solver, result):
        current = (solver.weights * solver.mu) @ result.edge_angular_flux
        absorption = np.dot(solver.widths, np.array([c.sigmaA for c in solver.cells])
                            * result.scalar_flux)
        production = np.dot(solver.widths, np.array([c.nuSigmaF for c in solver.cells])
                            * result.scalar_flux) / result.k_eff
        assert_allclose(absorption + current[-1] - current[0], production,
                        rtol=2e-9, atol=1e-12)
        assert_allclose(solver.weights @ result.angular_flux, result.scalar_flux,
                        rtol=1e-11, atol=1e-13)
        assert_allclose(np.dot(solver.widths, result.scalar_flux), 1.0)
        self.assertTrue(np.all(result.scalar_flux >= 0))
        self.assertTrue(np.all(result.angular_flux >= 0))

    def test_reflected_homogeneous_slab_has_analytic_eigenpair(self):
        for order in (2, 4, 8, 16):
            with self.subTest(order=order):
                solver = self.make_solver(quadrature_order=order)
                result = solver.solve(tolerance=1e-11, initial_flux=[1, 2, 3, 1])
                assert_allclose(result.k_eff, 2.4 * 0.1 / 0.2, rtol=1e-11)
                assert_allclose(result.scalar_flux, 0.25, atol=2e-11)
                assert_allclose(result.angular_flux, 0.125, atol=2e-11)
                assert_allclose(result.edge_angular_flux,
                                result.edge_angular_flux[::-1], atol=2e-11)
                self.check_balance(solver, result)
                self.assertLess(result.k_error, 1e-11)
                self.assertLess(result.flux_error, 1e-11)

    def test_quadrature_and_cells(self):
        solver = self.make_solver(quadrature_order=6, sigmaA=[0.2, 0.3, 0.4, 0.5])
        self.assertTrue(all(isinstance(cell, Cell) for cell in solver.cells))
        assert_allclose(solver.bounds, [0, 0.2, 0.8, 2, 4])
        assert_allclose(solver.widths, [0.2, 0.6, 1.2, 2])
        assert_allclose(solver.centers, [0.1, 0.5, 1.4, 3])
        self.assertEqual(solver.cells[2].sigmaA, 0.4)
        for degree in range(12):
            expected = 0 if degree % 2 else 2 / (degree + 1)
            assert_allclose(solver.weights @ solver.mu**degree, expected, atol=1e-14)

    def test_vacuum_s2_converges_to_independent_continuous_solution(self):
        # For S2, the exact scalar-flux equation has D=mu^2/Sigma_t and
        # vacuum Robin BCs. Its even mode satisfies B*tan(B*L/2)=Sigma_t/mu.
        length, total, absorption, nu_fission = 6.0, 1.0, 0.2, 0.24
        mu = 1 / np.sqrt(3)
        buckling = brentq(lambda b: b * np.tan(b * length / 2) - total / mu,
                         1e-10, np.pi / length - 1e-10)
        reference_k = nu_fission / (absorption + mu**2 / total * buckling**2)
        errors = []
        for count in (80, 160):
            solver = self.make_solver(bounds=np.linspace(0, length, count + 1),
                                      quadrature_order=2, left_bc="vacuum",
                                      right_bc="vacuum")
            result = solver.solve(tolerance=1e-12)
            errors.append(abs(result.k_eff - reference_k))
            assert_allclose(result.scalar_flux, result.scalar_flux[::-1], atol=1e-12)
            assert_allclose(result.edge_angular_flux[solver.mu > 0, 0], 0)
            assert_allclose(result.edge_angular_flux[solver.mu < 0, -1], 0)
            self.check_balance(solver, result)
        self.assertLess(errors[1], 0.3 * errors[0])
        self.assertLess(errors[1] / reference_k, 1e-4)

    def test_heterogeneous_mixed_boundaries_and_void_cell(self):
        widths = np.array([0.15, 0.8, 0.25, 1.3])
        data = dict(sigmaA=[0.2, 0, 0.4, 0.3], sigmaF=[0.1, 0, 0.15, 0.1],
                    sigmaTotal=[1, 0, 0.9, 1.2], nubar=[2.4, 0, 2.5, 2.3])
        solver = self.make_solver(bounds=np.r_[0, np.cumsum(widths)],
                                  left_bc="reflective", right_bc="vacuum", **data)
        result = solver.solve(tolerance=1e-11)
        mirror = self.make_solver(bounds=np.r_[0, np.cumsum(widths[::-1])],
                                  left_bc="vacuum", right_bc="reflective",
                                  **{key: value[::-1] for key, value in data.items()})
        mirrored = mirror.solve(tolerance=1e-11)
        assert_allclose(result.k_eff, mirrored.k_eff, rtol=1e-11)
        assert_allclose(result.scalar_flux, mirrored.scalar_flux[::-1], rtol=1e-11)
        assert_allclose(result.angular_flux, mirrored.angular_flux[::-1, ::-1], rtol=1e-11)
        assert_allclose(result.edge_angular_flux[:, 0], result.edge_angular_flux[::-1, 0])
        assert_allclose(result.edge_angular_flux[solver.mu < 0, -1], 0)
        self.check_balance(solver, result)
        self.check_balance(mirror, mirrored)

    def test_updated_cell_cross_sections_are_used_on_next_solve(self):
        solver = self.make_solver(left_bc="vacuum", right_bc="reflective")
        first = solver.solve(tolerance=1e-11)
        for cell in solver.cells:
            cell.sigmaF *= 1.5
        second = solver.solve(tolerance=1e-11, initial_flux=first.scalar_flux)
        assert_allclose(second.k_eff, 1.5 * first.k_eff, rtol=1e-10)
        assert_allclose(second.scalar_flux, first.scalar_flux, rtol=1e-10)
        for i, cell in enumerate(solver.cells):
            self.assertEqual(cell.scalar_flux, second.scalar_flux[i])
            assert_allclose(cell.angular_flux, second.angular_flux[:, i])

    def test_single_thick_cell_and_high_scattering(self):
        for total in (0.2, 100.0):
            solver = self.make_solver(bounds=[0, 100], sigmaTotal=total)
            result = solver.solve(tolerance=1e-11)
            assert_allclose(result.k_eff, 1.2, rtol=1e-10)
            self.check_balance(solver, result)

    def test_invalid_inputs_and_nonconvergence(self):
        for settings in (
            dict(bounds=[0, 0, 1]), dict(bounds=[0, np.nan]),
            dict(quadrature_order=3), dict(quadrature_order=2.5),
            dict(sigmaA=[0.1, 0.2]), dict(sigmaA=[[0.2] * 4]),
            dict(sigmaA=-1), dict(sigmaF=0.3), dict(sigmaTotal=0.1),
            dict(nubar=np.inf), dict(left_bc="periodic"),
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.make_solver(**settings)
        solver = self.make_solver(left_bc="vacuum")
        for settings in (dict(tolerance=0), dict(tolerance=np.nan),
                         dict(max_iterations=0), dict(initial_k=-1),
                         dict(initial_flux=[0, 0, 0, 0])):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                solver.solve(**settings)
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            solver.solve(tolerance=1e-14, max_iterations=1)
        self.assertIsNone(solver.result)
        self.assertTrue(all(cell.scalar_flux is None for cell in solver.cells))
        with self.assertRaisesRegex(ValueError, "nonzero fission"):
            self.make_solver(sigmaF=0).solve()
        solver.cells[0].sigmaA = -1
        with self.assertRaises(ValueError):
            solver.solve()


if __name__ == "__main__":
    unittest.main()
