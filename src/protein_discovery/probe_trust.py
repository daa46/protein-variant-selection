"""Compare two Bayesian models using randomized, budget-charged probes.

The models use a frozen ESM anchor or sequence-derived features. Both train on
revealed outcomes, while scheduled probes supply the comparison statistic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .oracle import Observations
from .policies import CandidateView, observation_indices, observed_mask
from .probe_schedule import ProbeSchedule, episode_fingerprint, select_random_probe
from .surrogates import (
    expected_improvement_t,
    fit_bayes_linear,
    student_t_logpdf,
    unit_information_precision,
)


def standardise_targets(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Transform targets using outcomes already revealed at that instant."""
    y = np.asarray(y, dtype=float)
    mu = float(np.mean(y))
    sd = float(np.std(y))
    if not np.isfinite(sd) or sd < 1e-12:
        sd = 1.0
    return (y - mu) / sd, mu, sd


@dataclass(frozen=True)
class ModelPrediction:
    mean: np.ndarray
    scale: np.ndarray
    epistemic_sd: np.ndarray
    df: float
    target_mean: float
    target_sd: float

    def raw_mean(self) -> np.ndarray:
        return self.mean * self.target_sd + self.target_mean

    def raw_scale(self) -> np.ndarray:
        return self.scale * self.target_sd


def fit_predict(
    X: np.ndarray,
    obs_idx: np.ndarray,
    y_raw: np.ndarray,
    *,
    prior_precision: float,
    a0: float,
    b0: float,
) -> tuple[object, ModelPrediction]:
    y, mu, sd = standardise_targets(y_raw)
    post = fit_bayes_linear(
        X[obs_idx],
        y,
        prior_precision=unit_information_precision(X.shape[1], prior_precision),
        a0=a0,
        b0=b0,
    )
    mean, scale, epi, df = post.predict(X)
    return post, ModelPrediction(mean, scale, epi, df, mu, sd)


def predictive_log_density(value: float, pred: ModelPrediction, idx: int) -> float:
    """Raw-scale Student-t log predictive density for one not-yet-seen label."""
    scale = max(float(pred.raw_scale()[idx]), 1e-300)
    z = (float(value) - float(pred.raw_mean()[idx])) / scale
    return float(student_t_logpdf(np.array([z]), pred.df)[0] - np.log(scale))


def prequential_probe_gaps(
    view: CandidateView,
    obs: Observations,
    schedule: ProbeSchedule,
    *,
    prior_precision: float = 1.0,
    a0: float = 2.0,
    b0: float = 1.0,
) -> list[dict]:
    """Reconstruct test-then-train log scores for completed probe actions.

    Each probe label is scored from the strict prefix that existed before that
    label was revealed.  Reconstructing from immutable observations avoids
    state leaking across reused policy objects or worker processes.
    """
    records = obs.records
    lookup = {v: i for i, v in enumerate(view.variant_ids)}
    out: list[dict] = []
    for pos, record in enumerate(records):
        if record.source == "init" or not schedule.is_probe(record.step):
            continue
        history = records[:pos]
        if not history:
            continue
        ids = [r.variant_id for r in history]
        obs_idx = np.array([lookup[v] for v in ids], dtype=int)
        y = np.array([r.score for r in history], dtype=float)
        idx = lookup[record.variant_id]
        _, pa = fit_predict(
            view.designs["anchor"], obs_idx, y,
            prior_precision=prior_precision, a0=a0, b0=b0,
        )
        _, pb = fit_predict(
            view.designs["cheap"], obs_idx, y,
            prior_precision=prior_precision, a0=a0, b0=b0,
        )
        la = predictive_log_density(record.score, pa, idx)
        lb = predictive_log_density(record.score, pb, idx)
        out.append(
            {
                "step": int(record.step),
                "variant_id": record.variant_id,
                "logp_anchor": la,
                "logp_cheap": lb,
                "gap": la - lb,
            }
        )
    return out


def leave_one_probe_out_gaps(
    view: CandidateView,
    obs: Observations,
    schedule: ProbeSchedule,
    *,
    prior_precision: float = 1.0,
    a0: float = 2.0,
    b0: float = 1.0,
) -> list[dict]:
    """Exact evaluation-only leave-one-probe-out predictive comparisons.

    Each completed probe is excluded from model fitting and then scored.  Other
    observations available at the requested analysis checkpoint may be used,
    including observations collected after the held-out probe.  This is a
    symmetric diagnostic over the randomized probe subset, not an online trust
    score and never an acquisition input.
    """
    records = obs.records
    lookup = {v: i for i, v in enumerate(view.variant_ids)}
    probe_positions = [
        pos
        for pos, record in enumerate(records)
        if record.source != "init" and schedule.is_probe(record.step)
    ]
    out: list[dict] = []
    for held_position in probe_positions:
        held = records[held_position]
        train = [record for pos, record in enumerate(records) if pos != held_position]
        obs_idx = np.array([lookup[record.variant_id] for record in train], dtype=int)
        y = np.array([record.score for record in train], dtype=float)
        idx = lookup[held.variant_id]
        _, pa = fit_predict(
            view.designs["anchor"], obs_idx, y,
            prior_precision=prior_precision, a0=a0, b0=b0,
        )
        _, pb = fit_predict(
            view.designs["cheap"], obs_idx, y,
            prior_precision=prior_precision, a0=a0, b0=b0,
        )
        la = predictive_log_density(held.score, pa, idx)
        lb = predictive_log_density(held.score, pb, idx)
        out.append(
            {
                "step": int(held.step),
                "variant_id": held.variant_id,
                "logp_anchor": la,
                "logp_cheap": lb,
                "gap": la - lb,
            }
        )
    return out


def shrunk_gap(
    gaps: list[float] | np.ndarray,
    *,
    shrinkage: float = 4.0,
    clip: float = 5.0,
) -> float:
    """Robust zero-centred sum, shrunk by pseudo-count ``shrinkage``."""
    values = np.asarray(gaps, dtype=float)
    if values.size == 0:
        return 0.0
    if shrinkage < 0 or clip <= 0:
        raise ValueError("shrinkage must be nonnegative and clip positive")
    return float(np.clip(values, -clip, clip).sum() / (values.size + shrinkage))


def trust_weight(gap: float, slope: float) -> float:
    """Predeclared bounded monotone map; weight applies to Model A/anchor."""
    return float(np.clip(0.5 + float(slope) * float(gap), 0.0, 1.0))


def adaptive_loo_gap(
    view: CandidateView,
    obs: Observations,
    *,
    prior_precision: float = 1.0,
    a0: float = 2.0,
    b0: float = 1.0,
) -> float:
    """Biased comparison ablation: LOO gap on the policy-selected history."""
    taken = observed_mask(view, obs)
    idx = observation_indices(view, obs)
    y, _, _ = standardise_targets(obs.y)
    scores = []
    for key in ("anchor", "cheap"):
        X = view.designs[key][idx]
        post = fit_bayes_linear(
            X,
            y,
            prior_precision=unit_information_precision(X.shape[1], prior_precision),
            a0=a0,
            b0=b0,
        )
        scores.append(post.loo_log_density(X, y))
    return float(np.mean(scores[0] - scores[1]))


class TwoModelTrustPolicy:
    """Greedy two-model mixture with fixed, selected-sample, or probe trust."""

    def __init__(
        self,
        *,
        mode: str,
        acquisition: str = "greedy",
        schedule: ProbeSchedule | None = None,
        slope: float = 0.5,
        shrinkage: float = 4.0,
        gap_clip: float = 5.0,
        prior_precision: float = 1.0,
        a0: float = 2.0,
        b0: float = 1.0,
        name: str | None = None,
    ) -> None:
        if mode not in {"fixed", "adaptive_loo", "probe"}:
            raise ValueError(f"unknown trust mode {mode!r}")
        if acquisition not in {"greedy", "ei"}:
            raise ValueError(f"unknown acquisition {acquisition!r}")
        if mode == "probe" and schedule is None:
            raise ValueError("probe mode requires a schedule")
        self.mode = mode
        self.acquisition = acquisition
        self.schedule = schedule
        self.slope = float(slope)
        self.shrinkage = float(shrinkage)
        self.gap_clip = float(gap_clip)
        self.prior_precision = float(prior_precision)
        self.a0 = float(a0)
        self.b0 = float(b0)
        self.name = name or f"two_model_{mode}"
        self._probe_cache: dict[tuple, list[dict]] = {}

    def select(self, view, obs, rng):
        step = 1 + max((r.step for r in obs.records if r.source != "init"), default=0)
        taken = observed_mask(view, obs)
        obs_idx = observation_indices(view, obs)
        y = obs.y
        _, pa = fit_predict(
            view.designs["anchor"], obs_idx, y,
            prior_precision=self.prior_precision, a0=self.a0, b0=self.b0,
        )
        _, pb = fit_predict(
            view.designs["cheap"], obs_idx, y,
            prior_precision=self.prior_precision, a0=self.a0, b0=self.b0,
        )

        if self.mode == "fixed":
            gap = 0.0
            n_valid = 0
        elif self.mode == "adaptive_loo":
            gap = adaptive_loo_gap(
                view, obs, prior_precision=self.prior_precision, a0=self.a0, b0=self.b0
            )
            n_valid = len(obs)
        else:
            cache_key = (view.assay_id, episode_fingerprint(obs))
            completed_count = sum(
                r.source != "init" and self.schedule.is_probe(r.step) for r in obs.records
            )
            completed = self._probe_cache.get(cache_key, [])
            if len(completed) != completed_count:
                completed = prequential_probe_gaps(
                    view,
                    obs,
                    self.schedule,
                    prior_precision=self.prior_precision,
                    a0=self.a0,
                    b0=self.b0,
                )
                self._probe_cache[cache_key] = completed
            gap = shrunk_gap(
                [r["gap"] for r in completed], shrinkage=self.shrinkage, clip=self.gap_clip
            )
            n_valid = len(completed)

        weight = trust_weight(gap, self.slope)
        common = {
            "trust_anchor": weight,
            "trust_gap": gap,
            "n_valid_probes": n_valid,
            "is_probe": False,
        }
        if self.mode == "probe" and self.schedule.is_probe(step):
            chosen, prob, pool = select_random_probe(view, obs, self.schedule, step)
            idx = view.index_of(chosen)
            return chosen, {
                **common,
                "is_probe": True,
                "probe_selection_probability": prob,
                "probe_eligible_pool": pool,
                "probe_anchor_mean": float(pa.raw_mean()[idx]),
                "probe_anchor_scale": float(pa.raw_scale()[idx]),
                "probe_anchor_df": float(pa.df),
                "probe_cheap_mean": float(pb.raw_mean()[idx]),
                "probe_cheap_scale": float(pb.raw_scale()[idx]),
                "probe_cheap_df": float(pb.df),
            }

        mixture_mean = weight * pa.mean + (1.0 - weight) * pb.mean
        if self.acquisition == "greedy":
            score = mixture_mean
        else:
            y_standardised, _, _ = standardise_targets(y)
            best = float(np.max(y_standardised))
            score = (
                weight * expected_improvement_t(pa.mean, pa.scale, pa.df, best)
                + (1.0 - weight)
                * expected_improvement_t(pb.mean, pb.scale, pb.df, best)
            )
        score = np.where(taken, -np.inf, score)
        idx = int(np.argmax(score))
        raw_mean = weight * pa.raw_mean()[idx] + (1.0 - weight) * pb.raw_mean()[idx]
        return view.variant_ids[idx], {
            **common,
            "pred_mean": float(raw_mean),
            "pred_sd": float(
                weight * pa.raw_scale()[idx] + (1.0 - weight) * pb.raw_scale()[idx]
            ),
            "pred_df": float("nan"),
            "acquisition": self.acquisition,
            "acq_value": float(score[idx]),
        }


class ScheduledProbeControl:
    """Apply the same budget-charged random probe schedule to a baseline."""

    def __init__(self, base_policy, schedule: ProbeSchedule, *, name: str) -> None:
        self.base_policy = base_policy
        self.schedule = schedule
        self.name = name

    def select(self, view, obs, rng):
        step = 1 + max((r.step for r in obs.records if r.source != "init"), default=0)
        if self.schedule.is_probe(step):
            chosen, prob, pool = select_random_probe(view, obs, self.schedule, step)
            return chosen, {
                "is_probe": True,
                "probe_selection_probability": prob,
                "probe_eligible_pool": pool,
            }
        chosen, diag = self.base_policy.select(view, obs, rng)
        return chosen, {**diag, "is_probe": False}


def realised_probe_gap(row: dict) -> tuple[float, float, float] | None:
    """Compute logged prequential scores after the selected probe is revealed."""
    if not row.get("is_probe") or "probe_anchor_mean" not in row:
        return None
    y = float(row["score"])
    la_scale = max(float(row["probe_anchor_scale"]), 1e-300)
    lb_scale = max(float(row["probe_cheap_scale"]), 1e-300)
    la_z = (y - float(row["probe_anchor_mean"])) / la_scale
    lb_z = (y - float(row["probe_cheap_mean"])) / lb_scale
    la = float(
        student_t_logpdf(np.array([la_z]), float(row["probe_anchor_df"]))[0]
        - np.log(la_scale)
    )
    lb = float(
        student_t_logpdf(np.array([lb_z]), float(row["probe_cheap_df"]))[0]
        - np.log(lb_scale)
    )
    return la, lb, la - lb
