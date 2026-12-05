from __future__ import annotations

import numpy as np
import pytest

from protein_discovery.selectfit.numerics import (
    checked_cholesky,
    gls_normal_cholesky,
    gls_qr,
    shared_reference_covariance,
    solve_diagonal_plus_rank1,
    stable_logdet_spd,
)


def test_qr_and_cholesky_match_dense_gls_reference() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 4))
    y = rng.normal(size=30)
    cov = shared_reference_covariance(rng.uniform(0.5, 2.0, size=30), 0.4)
    dense = np.linalg.solve(x.T @ np.linalg.solve(cov, x), x.T @ np.linalg.solve(cov, y))
    assert np.allclose(gls_qr(x, y, cov), dense, rtol=1e-10, atol=1e-10)
    assert np.allclose(gls_normal_cholesky(x, y, cov), dense, rtol=1e-10, atol=1e-10)


def test_rank1_solver_matches_dense_and_handles_matrix_rhs() -> None:
    rng = np.random.default_rng(5)
    d = rng.uniform(0.5, 2.0, size=20)
    u = rng.normal(size=20)
    for rhs in (rng.normal(size=20), rng.normal(size=(20, 3))):
        expected = np.linalg.solve(np.diag(d) + np.outer(u, u), rhs)
        actual = solve_diagonal_plus_rank1(d, u, rhs)
        assert np.allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_spd_and_logdet_checks_are_strict() -> None:
    matrix = np.array([[2.0, 0.3], [0.3, 1.0]])
    assert stable_logdet_spd(matrix) == pytest.approx(np.linalg.slogdet(matrix)[1])
    with pytest.raises(ValueError, match="positive definite"):
        checked_cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="symmetric"):
        checked_cholesky(np.array([[1.0, 0.2], [0.1, 1.0]]))
