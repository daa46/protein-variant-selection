"""Chunked controlled simulations for SELECTFIT operating characteristics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class SimulationSpec:
    candidates: int
    trials: int
    signal: str
    error: str
    screening_replicates: int = 3
    confirmation_replicates: int = 12
    alpha: float = 0.05
    rho: float = 0.5
    chunk_size: int = 250


METHODS = (
    "pooled_naive",
    "independent_confirmation",
    "bonferroni_simultaneous",
    "hierarchical_eb",
    "normal_mixture_cs",
)


def simulate_cell(spec: SimulationSpec, seed: int) -> list[dict[str, float | int | str]]:
    if spec.candidates < 2 or spec.trials < 1:
        raise ValueError("need at least two candidates and one trial")
    rng = np.random.default_rng(seed)
    aggregates = {
        method: {"covered": 0.0, "false_claim": 0.0, "width": 0.0, "bias": 0.0, "stop": 0.0}
        for method in METHODS
    }
    optimism = 0.0
    completed = 0
    while completed < spec.trials:
        n = min(spec.chunk_size, spec.trials - completed)
        batch = _simulate_chunk(spec, n, rng)
        optimism += float(np.sum(batch.pop("optimism")))
        for method, metrics in batch.items():
            for key in aggregates[method]:
                aggregates[method][key] += float(np.sum(metrics[key]))
        completed += n

    rows: list[dict[str, float | int | str]] = []
    for method, totals in aggregates.items():
        coverage = totals["covered"] / spec.trials
        false_claim = totals["false_claim"] / spec.trials
        rows.append(
            {
                "candidates": spec.candidates,
                "trials": spec.trials,
                "signal": spec.signal,
                "error": spec.error,
                "method": method,
                "coverage": coverage,
                "coverage_mcse": np.sqrt(coverage * (1.0 - coverage) / spec.trials),
                "false_claim_rate": false_claim,
                "false_claim_mcse": np.sqrt(false_claim * (1.0 - false_claim) / spec.trials),
                "mean_width": totals["width"] / spec.trials,
                "mean_bias": totals["bias"] / spec.trials,
                "mean_stop": totals["stop"] / spec.trials,
                "mean_screening_optimism": optimism / spec.trials,
                "screening_replicates": spec.screening_replicates,
                "confirmation_replicates": spec.confirmation_replicates,
            }
        )
    return rows


def _simulate_chunk(
    spec: SimulationSpec, n: int, rng: np.random.Generator
) -> dict[str, dict[str, np.ndarray] | np.ndarray]:
    m = spec.candidates
    nd = spec.screening_replicates
    nc = spec.confirmation_replicates
    alpha = spec.alpha
    theta = _effects(spec.signal, n, m, rng)

    candidate_sd = np.ones((n, m))
    if spec.error == "heteroscedastic":
        candidate_sd = rng.uniform(0.5, 1.75, size=(n, m))
    elif spec.error not in {
        "gaussian",
        "shared_batch",
        "student_t3",
        "confirmation_shift",
        "correlated_confirmation",
    }:
        raise ValueError(f"unknown error scenario: {spec.error}")

    screen_candidate_error = _standard_noise(spec.error, (n, m), rng) * candidate_sd / np.sqrt(nd)
    screen_reference_error = _standard_noise(spec.error, (n, 1), rng) / np.sqrt(nd)
    if spec.error == "shared_batch":
        batch = rng.normal(0.0, 0.6 / np.sqrt(nd), size=(n, 1))
        loadings = np.linspace(0.5, 1.5, m)[None, :]
        screen_candidate_error += loadings * batch
        screen_reference_error += batch
    discovery = theta + screen_candidate_error - screen_reference_error
    selected = np.argmax(discovery, axis=1)
    row = np.arange(n)
    truth = theta[row, selected]
    d_selected = discovery[row, selected]
    sd_selected = candidate_sd[row, selected]
    optimism = d_selected - truth

    # New candidate and WT measurements. They are independent except in the
    # explicitly misspecified correlated-confirmation negative control.
    cand_noise = _standard_noise(spec.error, (n, nc), rng) * sd_selected[:, None]
    ref_noise = _standard_noise(spec.error, (n, nc), rng)
    if spec.error == "confirmation_shift":
        cand_noise += 0.35
    if spec.error == "correlated_confirmation":
        standardized_screen = screen_candidate_error[row, selected] * np.sqrt(nd) / sd_selected
        cand_noise = 0.65 * standardized_screen[:, None] * sd_selected[:, None] + np.sqrt(
            1.0 - 0.65**2
        ) * cand_noise
    confirmation_pairs = truth[:, None] + cand_noise - ref_noise
    confirm_mean = np.mean(confirmation_pairs, axis=1)
    confirm_se = np.sqrt((sd_selected**2 + 1.0) / nc)

    z = norm.ppf(1.0 - alpha / 2.0)
    results: dict[str, dict[str, np.ndarray] | np.ndarray] = {"optimism": optimism}
    results["independent_confirmation"] = _summaries(
        confirm_mean, z * confirm_se, truth, stop=np.full(n, nc)
    )

    # Same physical measurements, but pooling data that selected the candidate.
    pooled_candidate = (nd * (truth + screen_candidate_error[row, selected]) + np.sum(
        truth[:, None] + cand_noise, axis=1
    )) / (nd + nc)
    pooled_reference = (nd * screen_reference_error[:, 0] + np.sum(ref_noise, axis=1)) / (nd + nc)
    pooled = pooled_candidate - pooled_reference
    pooled_se = np.sqrt((sd_selected**2 + 1.0) / (nd + nc))
    results["pooled_naive"] = _summaries(pooled, z * pooled_se, truth, stop=np.full(n, nd + nc))

    discovery_se = np.sqrt((candidate_sd**2 + 1.0) / nd)
    bonf_half = norm.ppf(1.0 - alpha / (2.0 * m)) * discovery_se[row, selected]
    results["bonferroni_simultaneous"] = _summaries(
        d_selected, bonf_half, truth, stop=np.full(n, nd)
    )

    # Fast empirical-Bayes baseline. Centering across candidates eliminates the
    # common WT error from the dispersion estimate; hyperparameters are plug-in.
    center = np.mean(discovery, axis=1, keepdims=True)
    sample_var = np.var(discovery, axis=1, ddof=1)
    mean_candidate_noise_var = np.mean(candidate_sd**2 / nd, axis=1)
    tau2 = np.maximum(sample_var - mean_candidate_noise_var, 1e-10)
    candidate_measurement_var = candidate_sd**2 / nd
    shrink = tau2[:, None] / (tau2[:, None] + candidate_measurement_var)
    post_mean_all = center + shrink * (discovery - center)
    # Keep shared wild-type uncertainty in every contrast. This empirical-Bayes
    # estimate does not include hyperparameter uncertainty.
    post_var_all = (
        tau2[:, None] * candidate_measurement_var / (tau2[:, None] + candidate_measurement_var)
        + 1.0 / nd
        + mean_candidate_noise_var[:, None] / m
    )
    post_mean = post_mean_all[row, selected]
    post_half = z * np.sqrt(post_var_all[row, selected])
    results["hierarchical_eb"] = _summaries(
        post_mean, post_half, truth, stop=np.full(n, nd)
    )

    # Normal-mixture CS on independent confirmation pairs. Under the Gaussian
    # core, each pair is sub-Gaussian with variance proxy sd_i^2 + 1.
    cumsum = np.cumsum(confirmation_pairs, axis=1)
    time = np.arange(1, nc + 1, dtype=float)[None, :]
    variance_proxy = sd_selected[:, None] ** 2 + 1.0
    v = time * variance_proxy
    boundary_sum = np.sqrt(
        (1.0 + spec.rho * v)
        / spec.rho
        * (2.0 * np.log(1.0 / alpha) + np.log1p(spec.rho * v))
    )
    means = cumsum / time
    halves = boundary_sum / time
    crossed = means - halves > 0.0
    first = np.argmax(crossed, axis=1)
    has_crossed = np.any(crossed, axis=1)
    stop_idx = np.where(has_crossed, first, nc - 1)
    cs_mean = means[row, stop_idx]
    cs_half = halves[row, stop_idx]
    results["normal_mixture_cs"] = _summaries(
        cs_mean, cs_half, truth, stop=stop_idx + 1
    )
    return results


def _effects(signal: str, n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    if signal in {"null", "global_null"}:
        return np.zeros((n, m))
    if signal == "sparse":
        theta = np.zeros((n, m))
        beneficial = rng.random((n, m)) < 0.05
        theta[beneficial] = rng.normal(0.8, 0.15, size=int(np.sum(beneficial)))
        return theta
    if signal == "hierarchical":
        return rng.normal(0.0, 0.4, size=(n, m))
    raise ValueError(f"unknown signal scenario: {signal}")


def _standard_noise(error: str, shape: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    if error == "student_t3":
        return rng.standard_t(3, size=shape) / np.sqrt(3.0)
    return rng.normal(size=shape)


def _summaries(
    estimate: np.ndarray, half: np.ndarray, truth: np.ndarray, stop: np.ndarray
) -> dict[str, np.ndarray]:
    lower = estimate - half
    upper = estimate + half
    return {
        "covered": (lower <= truth) & (truth <= upper),
        "false_claim": (lower > 0.0) & (truth <= 0.0),
        "width": 2.0 * half,
        "bias": estimate - truth,
        "stop": np.asarray(stop),
    }
