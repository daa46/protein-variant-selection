"""Numerically auditable generalized least-squares primitives."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular


def checked_cholesky(matrix: np.ndarray, symmetry_tol: float = 1e-10) -> np.ndarray:
    a = np.asarray(matrix)
    if a.dtype not in (np.dtype("float32"), np.dtype("float64")):
        a = a.astype(np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or np.any(~np.isfinite(a)):
        raise ValueError("matrix must be finite and square")
    if not np.allclose(a, a.T, rtol=0.0, atol=symmetry_tol):
        raise ValueError("matrix is not symmetric")
    try:
        return np.linalg.cholesky(a)
    except np.linalg.LinAlgError as exc:
        raise ValueError("matrix is not positive definite") from exc


def stable_logdet_spd(matrix: np.ndarray) -> float:
    chol = checked_cholesky(matrix)
    return float(2.0 * np.sum(np.log(np.diag(chol))))


def gls_qr(design: np.ndarray, response: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """GLS via Cholesky whitening followed by QR/SVD least squares."""

    x, y = _validate_gls(design, response, covariance)
    chol = checked_cholesky(covariance)
    xw = solve_triangular(chol, x, lower=True, check_finite=False)
    yw = solve_triangular(chol, y, lower=True, check_finite=False)
    beta, _, rank, _ = np.linalg.lstsq(xw, yw, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("whitened design is rank deficient")
    return beta


def gls_normal_cholesky(
    design: np.ndarray, response: np.ndarray, covariance: np.ndarray
) -> np.ndarray:
    """Fast normal-equation reference, guarded by two Cholesky factorizations."""

    x, y = _validate_gls(design, response, covariance)
    chol_cov = checked_cholesky(covariance)
    xw = solve_triangular(chol_cov, x, lower=True, check_finite=False)
    yw = solve_triangular(chol_cov, y, lower=True, check_finite=False)
    gram = xw.T @ xw
    rhs = xw.T @ yw
    chol_gram = checked_cholesky(gram)
    z = solve_triangular(chol_gram, rhs, lower=True, check_finite=False)
    return solve_triangular(chol_gram.T, z, lower=False, check_finite=False)


def shared_reference_covariance(candidate_variances: np.ndarray, reference_variance: float) -> np.ndarray:
    v = np.asarray(candidate_variances, dtype=float)
    if v.ndim != 1 or np.any(~np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("candidate variances must be a positive finite vector")
    if not np.isfinite(reference_variance) or reference_variance <= 0:
        raise ValueError("reference_variance must be positive and finite")
    return np.diag(v) + reference_variance * np.ones((v.size, v.size))


def solve_diagonal_plus_rank1(
    diagonal: np.ndarray, rank_vector: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Woodbury solve for ``(diag(d)+u u')x=b`` without dense allocation."""

    d = np.asarray(diagonal, dtype=float)
    u = np.asarray(rank_vector, dtype=float)
    b = np.asarray(rhs, dtype=float)
    if d.ndim != 1 or u.shape != d.shape or b.shape[0] != d.size:
        raise ValueError("incompatible diagonal, rank vector, and rhs")
    if np.any(~np.isfinite(d)) or np.any(d <= 0) or np.any(~np.isfinite(u)) or np.any(~np.isfinite(b)):
        raise ValueError("inputs must be finite and diagonal positive")
    inv_b = b / d[:, None] if b.ndim == 2 else b / d
    inv_u = u / d
    denominator = 1.0 + float(np.dot(u, inv_u))
    projection = u @ inv_b
    if b.ndim == 1:
        return inv_b - inv_u * projection / denominator
    return inv_b - np.multiply.outer(inv_u, projection) / denominator


def _validate_gls(
    design: np.ndarray, response: np.ndarray, covariance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    dtype = np.result_type(design, response, covariance, np.float32)
    x = np.asarray(design, dtype=dtype)
    y = np.asarray(response, dtype=dtype)
    cov = np.asarray(covariance, dtype=dtype)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.size:
        raise ValueError("design/response shape mismatch")
    if cov.shape != (y.size, y.size):
        raise ValueError("covariance shape mismatch")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("design and response must be finite")
    return x, y
