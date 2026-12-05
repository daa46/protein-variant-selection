"""Gaussian winner inference with explicit selection and confirmation roles.

The constructions here are special cases of Gaussian selective inference and
Andrews, Kitagawa, and McCloskey (2024).  They are implemented for auditability,
not presented as new statistical methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr
from scipy.stats import norm

from .inference import Interval
from .numerics import checked_cholesky


@dataclass(frozen=True)
class Truncation:
    lower: float
    upper: float
    residual: np.ndarray


@dataclass(frozen=True)
class ReuseStatistic:
    value: float
    variance: float
    screening_weight: float
    covariance_with_screen: np.ndarray


def deterministic_argmax(values: np.ndarray) -> int:
    """First-index deterministic argmax, including exact ties."""

    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < 2 or np.any(~np.isfinite(x)):
        raise ValueError("values must be a finite vector of length at least two")
    return int(np.argmax(x))


def argmax_constraints(n_candidates: int, selected_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``A, b`` for the event ``A @ screen <= b`` selecting one winner."""

    if n_candidates < 2 or not 0 <= selected_index < n_candidates:
        raise ValueError("invalid candidate count or selected index")
    others = [k for k in range(n_candidates) if k != selected_index]
    a = np.zeros((n_candidates - 1, n_candidates), dtype=float)
    for row, k in enumerate(others):
        a[row, k] = 1.0
        a[row, selected_index] = -1.0
    return a, np.zeros(n_candidates - 1, dtype=float)


def ordered_topk_constraints(order: np.ndarray, n_candidates: int) -> tuple[np.ndarray, np.ndarray]:
    """Polyhedron for an observed, deterministically ordered top-k list.

    The event records the order among the selected entries and requires the
    kth entry to exceed every unselected entry. Continuous Gaussian draws make
    the distinction between strict and weak inequalities probability zero.
    """

    selected = np.asarray(order, dtype=int)
    if selected.ndim != 1 or not 1 <= selected.size < n_candidates:
        raise ValueError("order must contain between one and m-1 indices")
    if len(set(selected.tolist())) != selected.size or np.any(selected < 0) or np.any(
        selected >= n_candidates
    ):
        raise ValueError("order contains invalid or repeated indices")
    rows: list[np.ndarray] = []
    for first, second in zip(selected[:-1], selected[1:], strict=True):
        row = np.zeros(n_candidates)
        row[second] = 1.0
        row[first] = -1.0
        rows.append(row)
    unselected = sorted(set(range(n_candidates)) - set(selected.tolist()))
    for k in unselected:
        row = np.zeros(n_candidates)
        row[k] = 1.0
        row[selected[-1]] = -1.0
        rows.append(row)
    return np.vstack(rows), np.zeros(len(rows))


def append_threshold_constraint(
    constraints: tuple[np.ndarray, np.ndarray], selected_index: int, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Add the reported-selection event ``screen[selected] >= threshold``."""

    a, b = constraints
    if not np.isfinite(threshold) or not 0 <= selected_index < a.shape[1]:
        raise ValueError("invalid threshold or selected index")
    row = np.zeros(a.shape[1])
    row[selected_index] = -1.0
    return np.vstack([a, row]), np.append(b, -threshold)


def inverse_variance_reuse_statistic(
    screening: np.ndarray,
    confirmation_estimate: float,
    screening_covariance: np.ndarray,
    confirmation_variance: float,
    selected_index: int,
) -> ReuseStatistic:
    """Efficient linear combination of one screen coordinate and fresh data."""

    x, cov = _validate_screen_covariance(screening, screening_covariance)
    if not 0 <= selected_index < x.size:
        raise IndexError("selected_index outside screening vector")
    if not np.isfinite(confirmation_estimate):
        raise ValueError("confirmation estimate must be finite")
    if not np.isfinite(confirmation_variance) or confirmation_variance <= 0:
        raise ValueError("confirmation variance must be positive")
    screen_variance = float(cov[selected_index, selected_index])
    weight = confirmation_variance / (screen_variance + confirmation_variance)
    value = weight * x[selected_index] + (1.0 - weight) * confirmation_estimate
    variance = screen_variance * confirmation_variance / (
        screen_variance + confirmation_variance
    )
    covariance = weight * cov[:, selected_index]
    return ReuseStatistic(float(value), float(variance), float(weight), covariance)


def polyhedral_truncation(
    screening: np.ndarray,
    constraints: tuple[np.ndarray, np.ndarray],
    target_value: float,
    target_variance: float,
    covariance_with_screen: np.ndarray,
    *,
    tolerance: float = 1e-10,
) -> Truncation:
    """Condition out nuisance means and return the target's truncation set.

    For ``screen = residual + c * target``, with
    ``c=Cov(screen,target)/Var(target)``, the polyhedron ``A screen <= b``
    becomes scalar bounds on the target conditional on ``residual``.
    """

    x = np.asarray(screening, dtype=float)
    a, b = (np.asarray(constraints[0], dtype=float), np.asarray(constraints[1], dtype=float))
    cov_xy = np.asarray(covariance_with_screen, dtype=float)
    if x.ndim != 1 or np.any(~np.isfinite(x)):
        raise ValueError("screening must be a finite vector")
    if a.ndim != 2 or a.shape[1] != x.size or b.shape != (a.shape[0],):
        raise ValueError("constraint dimensions do not match screening")
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("constraints must be finite")
    if cov_xy.shape != x.shape or np.any(~np.isfinite(cov_xy)):
        raise ValueError("target covariance has wrong shape or nonfinite values")
    if not np.isfinite(target_value) or not np.isfinite(target_variance) or target_variance <= 0:
        raise ValueError("finite target and positive target variance required")
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")

    c = cov_xy / target_variance
    residual = x - c * target_value
    denominator = a @ c
    numerator = b - a @ residual
    scale = max(1.0, float(np.max(np.abs(denominator), initial=0.0)))
    zero = np.abs(denominator) <= tolerance * scale
    if np.any(zero & (numerator < -tolerance)):
        raise ValueError("observed data do not satisfy the declared selection event")
    lower_values = numerator[denominator < -tolerance] / denominator[denominator < -tolerance]
    upper_values = numerator[denominator > tolerance] / denominator[denominator > tolerance]
    lower = float(np.max(lower_values, initial=-inf))
    upper = float(np.min(upper_values, initial=inf))
    slack = max(1.0, abs(target_value)) * 50.0 * np.finfo(float).eps
    if target_value < lower - slack or target_value > upper + slack or lower > upper + slack:
        raise ValueError("target is outside truncation implied by selection")
    return Truncation(lower, upper, residual)


def truncated_normal_cdf(
    value: float, mean: float, standard_deviation: float, lower: float, upper: float
) -> float:
    """Stable CDF for a normal variable restricted to ``[lower, upper]``."""

    if not all(np.isfinite(v) for v in (value, mean, standard_deviation)):
        raise ValueError("value, mean, and standard deviation must be finite")
    if standard_deviation <= 0 or lower >= upper:
        raise ValueError("positive standard deviation and ordered bounds required")
    if value <= lower:
        return 0.0
    if value >= upper:
        return 1.0
    z_lower = (lower - mean) / standard_deviation
    z_value = (value - mean) / standard_deviation
    z_upper = (upper - mean) / standard_deviation
    log_num = _log_normal_interval(z_lower, z_value)
    log_den = _log_normal_interval(z_lower, z_upper)
    result = float(np.exp(min(0.0, log_num - log_den)))
    return float(np.clip(result, 0.0, 1.0))


def conditional_interval_from_truncation(
    value: float,
    variance: float,
    truncation: Truncation,
    alpha: float = 0.05,
    *,
    method: str = "gaussian_conditional",
) -> Interval:
    """Equal-tailed interval by inversion of the truncated-normal pivot."""

    _check_alpha_variance(alpha, variance)
    sd = float(np.sqrt(variance))
    boundary_tolerance = 100.0 * np.finfo(float).eps * max(
        1.0, abs(value), sd
    )
    if value <= truncation.lower + boundary_tolerance or value >= truncation.upper - boundary_tolerance:
        # Exact selection-boundary observations have probability zero under the
        # continuous model. Rounded ties can land there; returning the whole
        # line is conservative and makes the loss of information explicit.
        return Interval(float(value), -inf, inf, method)
    pivot = lambda mu: truncated_normal_cdf(
        value, mu, sd, truncation.lower, truncation.upper
    )
    lower = _invert_decreasing_pivot(pivot, 1.0 - alpha / 2.0, value, sd)
    upper = _invert_decreasing_pivot(pivot, alpha / 2.0, value, sd)
    estimate = _invert_decreasing_pivot(pivot, 0.5, value, sd)
    return Interval(estimate, lower, upper, method)


def conditional_lower_bound_from_truncation(
    value: float,
    variance: float,
    truncation: Truncation,
    alpha: float = 0.05,
) -> float:
    """One-sided lower endpoint with coverage ``1-alpha``."""

    _check_alpha_variance(alpha, variance)
    sd = float(np.sqrt(variance))
    boundary_tolerance = 100.0 * np.finfo(float).eps * max(1.0, abs(value), sd)
    if value <= truncation.lower + boundary_tolerance:
        return -inf
    pivot = lambda mu: truncated_normal_cdf(
        value, mu, sd, truncation.lower, truncation.upper
    )
    return _invert_decreasing_pivot(pivot, 1.0 - alpha, value, sd)


def conditional_screen_interval(
    screening: np.ndarray,
    screening_covariance: np.ndarray,
    selected_index: int | None = None,
    alpha: float = 0.05,
    *,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
) -> Interval:
    """Known-covariance conditional interval from the winning screen alone."""

    x, cov = _validate_screen_covariance(screening, screening_covariance)
    selected = deterministic_argmax(x) if selected_index is None else int(selected_index)
    if not 0 <= selected < x.size:
        raise IndexError("selected_index outside screening vector")
    event = argmax_constraints(x.size, selected) if constraints is None else constraints
    value = float(x[selected])
    variance = float(cov[selected, selected])
    truncation = polyhedral_truncation(x, event, value, variance, cov[:, selected])
    return conditional_interval_from_truncation(
        value, variance, truncation, alpha, method="gaussian_conditional_screen"
    )


def conditional_reuse_interval(
    screening: np.ndarray,
    confirmation_estimate: float,
    screening_covariance: np.ndarray,
    confirmation_variance: float,
    selected_index: int | None = None,
    alpha: float = 0.05,
    *,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
) -> Interval:
    """Conditionally valid inverse-variance screen/confirmation reuse interval."""

    x, cov = _validate_screen_covariance(screening, screening_covariance)
    selected = deterministic_argmax(x) if selected_index is None else int(selected_index)
    event = argmax_constraints(x.size, selected) if constraints is None else constraints
    statistic = inverse_variance_reuse_statistic(
        x, confirmation_estimate, cov, confirmation_variance, selected
    )
    truncation = polyhedral_truncation(
        x,
        event,
        statistic.value,
        statistic.variance,
        statistic.covariance_with_screen,
    )
    return conditional_interval_from_truncation(
        statistic.value,
        statistic.variance,
        truncation,
        alpha,
        method="gaussian_conditional_reuse",
    )


def shared_wt_conditional_reuse_interval(
    screening: np.ndarray,
    confirmation_estimate: float,
    selected_candidate_variance: float,
    reference_variance: float,
    confirmation_variance: float,
    selected_index: int | None = None,
    alpha: float = 0.05,
) -> Interval:
    """Linear-memory reuse interval for ``diag(d)+v_wt 11'`` covariance.

    Only the selected candidate's non-WT variance is needed because all
    off-diagonal covariances with that contrast equal ``reference_variance``.
    """

    x = np.asarray(screening)
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        x = x.astype(float)
    if x.ndim != 1 or x.size < 2 or np.any(~np.isfinite(x)):
        raise ValueError("screening must be a finite vector of length at least two")
    for value, name in (
        (selected_candidate_variance, "selected candidate variance"),
        (reference_variance, "reference variance"),
        (confirmation_variance, "confirmation variance"),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    selected = deterministic_argmax(x) if selected_index is None else int(selected_index)
    if not 0 <= selected < x.size:
        raise IndexError("selected_index outside screening vector")
    screen_variance = selected_candidate_variance + reference_variance
    weight = confirmation_variance / (screen_variance + confirmation_variance)
    target = weight * float(x[selected]) + (1.0 - weight) * confirmation_estimate
    target_variance = screen_variance * confirmation_variance / (
        screen_variance + confirmation_variance
    )
    correlation_coefficient = reference_variance / screen_variance
    largest_other = float(np.max(np.delete(x, selected)))
    lower = target + (largest_other - float(x[selected])) / (
        1.0 - correlation_coefficient
    )
    truncation = Truncation(float(lower), inf, np.empty(0))
    return conditional_interval_from_truncation(
        target,
        target_variance,
        truncation,
        alpha,
        method="gaussian_conditional_reuse_shared_wt_linear_memory",
    )


def hybrid_reuse_interval(
    screening: np.ndarray,
    confirmation_estimate: float,
    screening_covariance: np.ndarray,
    confirmation_variance: float,
    selected_index: int | None = None,
    alpha: float = 0.05,
    beta: float = 0.005,
    *,
    constraints: tuple[np.ndarray, np.ndarray] | None = None,
) -> Interval:
    """AKM hybrid interval using a Bonferroni projection event.

    Its guarantee is marginal over selected identities, not conditional on the
    identity of the winner. ``beta`` must be fixed before observing outcomes.
    """

    x, cov = _validate_screen_covariance(screening, screening_covariance)
    selected = deterministic_argmax(x) if selected_index is None else int(selected_index)
    event = argmax_constraints(x.size, selected) if constraints is None else constraints
    statistic = inverse_variance_reuse_statistic(
        x, confirmation_estimate, cov, confirmation_variance, selected
    )
    truncation = polyhedral_truncation(
        x,
        event,
        statistic.value,
        statistic.variance,
        statistic.covariance_with_screen,
    )
    return hybrid_interval_from_truncation(
        statistic.value,
        statistic.variance,
        truncation,
        n_candidates=x.size,
        alpha=alpha,
        beta=beta,
    )


def hybrid_interval_from_truncation(
    value: float,
    variance: float,
    truncation: Truncation,
    n_candidates: int,
    alpha: float = 0.05,
    beta: float = 0.005,
) -> Interval:
    """Invert the projection-truncated hybrid pivot with adjusted tails."""

    _check_alpha_variance(alpha, variance)
    if not 0 < beta < alpha or n_candidates < 2:
        raise ValueError("need 0 < beta < alpha and at least two candidates")
    sd = float(np.sqrt(variance))
    critical = float(norm.ppf(1.0 - beta / (2.0 * n_candidates)))
    projection_lower = value - critical * sd
    projection_upper = value + critical * sd
    boundary_tolerance = 100.0 * np.finfo(float).eps * max(1.0, abs(value), sd)
    if value <= truncation.lower + boundary_tolerance or value >= truncation.upper - boundary_tolerance:
        return Interval(
            float(value),
            float(projection_lower),
            float(projection_upper),
            "akm_hybrid_reuse",
        )
    adjusted_tail = (alpha - beta) / (2.0 * (1.0 - beta))

    def pivot(mu: float) -> float:
        lower = max(truncation.lower, mu - critical * sd)
        upper = min(truncation.upper, mu + critical * sd)
        if not lower < upper:
            return 1.0 if mu < value else 0.0
        return truncated_normal_cdf(value, mu, sd, lower, upper)

    lower = _invert_bounded_decreasing_pivot(
        pivot, 1.0 - adjusted_tail, projection_lower, projection_upper
    )
    upper = _invert_bounded_decreasing_pivot(
        pivot, adjusted_tail, projection_lower, projection_upper
    )
    estimate = _invert_bounded_decreasing_pivot(
        pivot, 0.5, projection_lower, projection_upper
    )
    return Interval(estimate, lower, upper, "akm_hybrid_reuse")


def selective_pivot(
    truth: float,
    value: float,
    variance: float,
    truncation: Truncation,
) -> float:
    """Pivot at a hypothesized selected-effect value."""

    _check_alpha_variance(0.05, variance)
    return truncated_normal_cdf(
        value, truth, float(np.sqrt(variance)), truncation.lower, truncation.upper
    )


def hybrid_pivot(
    truth: float,
    value: float,
    variance: float,
    truncation: Truncation,
    n_candidates: int,
    beta: float = 0.005,
) -> tuple[float, bool]:
    """Return hybrid pivot and whether the projection event contains truth."""

    if not 0 < beta < 1 or n_candidates < 2:
        raise ValueError("invalid beta or candidate count")
    sd = float(np.sqrt(variance))
    critical = float(norm.ppf(1.0 - beta / (2.0 * n_candidates)))
    in_projection = abs(value - truth) <= critical * sd
    lower = max(truncation.lower, truth - critical * sd)
    upper = min(truncation.upper, truth + critical * sd)
    if not lower < upper:
        return (float("nan"), bool(in_projection))
    return (
        truncated_normal_cdf(value, truth, sd, lower, upper),
        bool(in_projection),
    )


def _log_normal_interval(lower: float, upper: float) -> float:
    if lower >= upper:
        return -inf
    if np.isneginf(lower):
        return float(log_ndtr(upper))
    if np.isposinf(upper):
        return float(log_ndtr(-lower))
    if lower >= 0.0:
        return _logdiffexp(float(log_ndtr(-lower)), float(log_ndtr(-upper)))
    return _logdiffexp(float(log_ndtr(upper)), float(log_ndtr(lower)))


def _logdiffexp(log_large: float, log_small: float) -> float:
    if log_small > log_large:
        if log_small - log_large < 1e-12:
            log_large, log_small = log_small, log_large
        else:
            raise FloatingPointError("log difference has negative sign")
    if np.isneginf(log_small):
        return log_large
    ratio = np.exp(log_small - log_large)
    if ratio >= 1.0:
        return -inf
    return float(log_large + np.log1p(-ratio))


def _invert_decreasing_pivot(
    pivot, target: float, center: float, scale: float
) -> float:
    if not 0 < target < 1:
        raise ValueError("pivot target must lie in (0,1)")
    step = max(scale, np.finfo(float).eps * max(1.0, abs(center)))
    lower = center - 8.0 * step
    upper = center + 8.0 * step
    f_lower = pivot(lower) - target
    f_upper = pivot(upper) - target
    for _ in range(80):
        if f_lower >= 0.0 and f_upper <= 0.0:
            break
        step *= 2.0
        if f_lower < 0.0:
            lower = center - 8.0 * step
            f_lower = pivot(lower) - target
        if f_upper > 0.0:
            upper = center + 8.0 * step
            f_upper = pivot(upper) - target
    else:
        raise RuntimeError("failed to bracket truncated-normal pivot inversion")
    return float(brentq(lambda mu: pivot(mu) - target, lower, upper, xtol=1e-11, rtol=1e-12))


def _invert_bounded_decreasing_pivot(
    pivot, target: float, lower: float, upper: float
) -> float:
    if not lower < upper or not 0 < target < 1:
        raise ValueError("invalid bounded inversion")
    left = np.nextafter(lower, upper)
    right = np.nextafter(upper, lower)
    f_left = pivot(left) - target
    f_right = pivot(right) - target
    tolerance = 1e-10
    if f_left < -tolerance or f_right > tolerance:
        raise RuntimeError("hybrid pivot does not bracket requested quantile")
    if abs(f_left) <= tolerance:
        return float(left)
    if abs(f_right) <= tolerance:
        return float(right)
    return float(brentq(lambda mu: pivot(mu) - target, left, right, xtol=1e-11, rtol=1e-12))


def _validate_screen_covariance(
    screening: np.ndarray, screening_covariance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(screening, dtype=float)
    cov = np.asarray(screening_covariance, dtype=float)
    if x.ndim != 1 or x.size < 2 or np.any(~np.isfinite(x)):
        raise ValueError("screening must be a finite vector of length at least two")
    if cov.shape != (x.size, x.size):
        raise ValueError("screening covariance shape mismatch")
    checked_cholesky(cov)
    return x, cov


def _check_alpha_variance(alpha: float, variance: float) -> None:
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("variance must be positive and finite")
