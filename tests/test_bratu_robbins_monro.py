import numpy as np
import pytest
from scipy.optimize import root

from CustomSchemes.Bratu import BratuSolver


def test_zero_source_is_running_mean_of_unchanged_noise():
    """For lambda=0, every RM iterate is the mean of the noise samples so far."""
    solver = BratuSolver(mr=3, n_interior=4, lam=0.0, noise=0.02, beta=0.5)
    solver._max_solves = 20
    initial_x = np.ones(solver.n)
    rng = np.random.default_rng(1234123123109123)
    samples = solver._epsilon * rng.standard_normal((solver._max_solves, solver.n))
    expected = np.cumsum(samples, axis=0) / np.arange(1, 21)[:, None]

    result = solver.solve_robbins_monro(initial_x)

    np.testing.assert_allclose(solver.rm_iterates[1:], expected, atol=1e-15)
    np.testing.assert_allclose(result, expected[-1], atol=1e-15)
    np.testing.assert_allclose(list(solver.x.values()), expected, atol=1e-15)
    previous = np.vstack([initial_x, expected[:-1]])
    np.testing.assert_allclose(
        solver.rm_residual_norms, np.linalg.norm(samples - previous, axis=1)
    )
    assert solver._epsilon == 0.02
    assert solver._rng.bit_generator.state == rng.bit_generator.state
    np.testing.assert_array_equal(initial_x, np.ones(solver.n))

    # Changing the returned solution must not change either saved history.
    result[:] = -100.0
    np.testing.assert_allclose(solver.rm_iterates[-1], expected[-1], atol=1e-15)
    np.testing.assert_allclose(solver.x[19], expected[-1], atol=1e-15)


def test_noiseless_solution_approaches_independent_bratu_root():
    solver = BratuSolver(mr=1, n_interior=10, lam=1.0, noise=0.0)
    solver._max_solves = 2000
    laplacian = (
        2 * np.eye(solver.n)
        - np.eye(solver.n, k=1)
        - np.eye(solver.n, k=-1)
    ) / solver.h**2
    reference = root(
        lambda x: laplacian @ x - solver.lam * np.exp(x), np.zeros(solver.n)
    )
    assert reference.success

    result = solver.solve_robbins_monro(np.zeros(solver.n))

    np.testing.assert_allclose(result, reference.x, rtol=0.0, atol=1e-4)
    assert np.linalg.norm(result - reference.x) < np.linalg.norm(
        solver.rm_iterates[1] - reference.x
    ) / 100


def test_repeated_solves_restart_histories_and_gains_but_continue_rng():
    solver = BratuSolver(mr=1, n_interior=3, lam=0.0, noise=0.01)
    rng = np.random.default_rng(1234123123109123)
    solver._max_solves = 8
    solver.solve_robbins_monro([0.0] * solver.n)
    rng.standard_normal((8, solver.n))

    solver._max_solves = 2
    samples = solver._epsilon * rng.standard_normal((2, solver.n))
    result = solver.solve_robbins_monro([1.0] * solver.n)

    np.testing.assert_allclose(result, samples.mean(axis=0), atol=1e-15)
    assert list(solver.x) == [0, 1]
    assert len(solver.rm_iterates) == 3
    assert len(solver.rm_residual_norms) == 2
    assert solver.rm_step_sizes == [1.0, 0.5]
    assert solver._rng.bit_generator.state == rng.bit_generator.state


def test_zero_residual_still_uses_full_evaluation_budget():
    solver = BratuSolver(mr=1, n_interior=2, lam=0.0, noise=0.0)
    solver._max_solves = 5
    result = solver.solve_robbins_monro([0.0, 0.0])

    np.testing.assert_array_equal(result, np.zeros(solver.n))
    assert len(solver.rm_iterates) == 6
    assert solver.rm_residual_norms == [0.0] * 5


@pytest.mark.parametrize("initial_x", [[0.0], [[0.0], [0.0]], 0.0])
def test_initial_guess_must_match_grid(initial_x):
    solver = BratuSolver(mr=1, n_interior=2, lam=1.0)
    with pytest.raises(ValueError, match="initial_x must have shape"):
        solver.solve_robbins_monro(initial_x)
