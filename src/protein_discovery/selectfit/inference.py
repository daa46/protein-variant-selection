"""Frequentist intervals for a candidate chosen by a screening experiment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float
    method: str

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def covers(self, truth: float) -> bool:
        return self.lower <= truth <= self.upper


def naive_interval(estimate: float, standard_error: float, alpha: float = 0.05) -> Interval:
    """Ordinary normal interval; invalid if ``estimate`` drove selection."""

    _check_se_alpha(standard_error, alpha)
    half = float(norm.ppf(1.0 - alpha / 2.0) * standard_error)
    return Interval(float(estimate), float(estimate - half), float(estimate + half), "naive")


def independent_confirmation_interval(
    confirmation_estimate: float, standard_error: float, alpha: float = 0.05
) -> Interval:
    """Normal interval using data independent of the selection sigma-field."""

    base = naive_interval(confirmation_estimate, standard_error, alpha)
    return Interval(base.estimate, base.lower, base.upper, "independent_confirmation")


def bonferroni_selected_interval(
    screening_estimates: np.ndarray,
    standard_errors: np.ndarray,
    selected_index: int,
    alpha: float = 0.05,
) -> Interval:
    """Projection of simultaneous marginal normal intervals onto a winner."""

    y = np.asarray(screening_estimates, dtype=float)
    se = np.asarray(standard_errors, dtype=float)
    if y.ndim != 1 or se.shape != y.shape or y.size == 0:
        raise ValueError("estimates and standard errors must be nonempty equal vectors")
    if not 0 <= selected_index < y.size:
        raise IndexError("selected_index outside estimate vector")
    if np.any(~np.isfinite(y)) or np.any(~np.isfinite(se)) or np.any(se <= 0):
        raise ValueError("estimates must be finite and standard errors positive")
    _check_alpha(alpha)
    half = float(norm.ppf(1.0 - alpha / (2.0 * y.size)) * se[selected_index])
    estimate = float(y[selected_index])
    return Interval(estimate, estimate - half, estimate + half, "bonferroni_simultaneous")


def normal_mixture_cs(
    observations: np.ndarray,
    variance_proxy: float,
    alpha: float = 0.05,
    rho: float = 0.5,
) -> list[Interval]:
    r"""Two-sided normal-mixture confidence sequence for an unknown mean.

    Assumes each centered increment is conditionally sub-Gaussian with known
    variance proxy ``variance_proxy``.  At time t, mixing
    ``exp(lambda*S_t - lambda^2*V_t/2)`` over
    ``lambda ~ N(0, rho)`` and applying Ville's inequality gives the boundary

    ``S_t(mu)^2 <= (1+rho*V_t)/rho * (2 log(1/alpha)+log(1+rho*V_t))``.

    The returned sequence is time-uniform, but selection must be fixed before
    these independent confirmation observations begin.
    """

    x = np.asarray(observations, dtype=float)
    if x.ndim != 1 or x.size == 0 or np.any(~np.isfinite(x)):
        raise ValueError("observations must be a nonempty finite vector")
    if not np.isfinite(variance_proxy) or variance_proxy <= 0:
        raise ValueError("variance_proxy must be positive and finite")
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be positive and finite")
    _check_alpha(alpha)
    t = np.arange(1, x.size + 1, dtype=float)
    means = np.cumsum(x) / t
    v = t * variance_proxy
    boundary_sum = np.sqrt(
        (1.0 + rho * v)
        / rho
        * (2.0 * np.log(1.0 / alpha) + np.log1p(rho * v))
    )
    half = boundary_sum / t
    return [
        Interval(float(mean), float(mean - h), float(mean + h), "normal_mixture_cs")
        for mean, h in zip(means, half, strict=True)
    ]


def winner_optimism_bound(n_candidates: int, subgaussian_sigma: float) -> float:
    """Return the standard ``sigma*sqrt(2 log m)`` maximum bound."""

    if n_candidates < 1 or subgaussian_sigma < 0:
        raise ValueError("n_candidates must be positive and sigma nonnegative")
    return float(subgaussian_sigma * np.sqrt(2.0 * np.log(n_candidates)))


def _check_se_alpha(standard_error: float, alpha: float) -> None:
    if not np.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("standard_error must be positive and finite")
    _check_alpha(alpha)


def _check_alpha(alpha: float) -> None:
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
