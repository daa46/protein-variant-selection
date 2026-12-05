"""Acquisition policies for measured protein-variant panels.

Each policy receives candidate features, revealed outcomes and a seeded random
generator. Model-based policies share a surrogate family while varying the
features or acquisition rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.spatial.distance import cdist

from .oracle import Observations
from .surrogates import (
    TrustMixtureSurrogate,
    expected_improvement_t,
    fit_bayes_linear,
    unit_information_precision,
    upper_confidence_bound,
)


@dataclass(frozen=True)
class CandidateView:
    """Everything a policy may legally know about the candidate panel.

    Deliberately contains no experimental outcome, no ranking derived from
    outcomes, and no summary statistic of outcomes.
    """

    assay_id: str
    variant_ids: tuple[str, ...]
    designs: dict[str, np.ndarray] = field(repr=False)
    prior_score: np.ndarray = field(repr=False)
    embedding: np.ndarray = field(repr=False)
    seq_len: int = 0
    sites: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int), repr=False)

    def __post_init__(self) -> None:
        n = len(self.variant_ids)
        for key, X in self.designs.items():
            if X.shape[0] != n:
                raise ValueError(f"design {key!r} has {X.shape[0]} rows, expected {n}")
        if self.prior_score.shape[0] != n:
            raise ValueError("prior_score length mismatch")

    @property
    def n_candidates(self) -> int:
        return len(self.variant_ids)

    def index_of(self, variant_id: str) -> int:
        return self.variant_ids.index(variant_id)


def observed_mask(view: CandidateView, obs: Observations) -> np.ndarray:
    """Boolean mask of already-measured candidates."""
    lookup = {v: i for i, v in enumerate(view.variant_ids)}
    mask = np.zeros(view.n_candidates, dtype=bool)
    for vid in obs.variant_ids:
        idx = lookup.get(vid)
        if idx is not None:
            mask[idx] = True
    return mask


def observation_indices(view: CandidateView, obs: Observations) -> np.ndarray:
    """Candidate row indices in exactly the same order as ``obs.y``.

    Sorting a boolean observed mask and pairing it with chronologically ordered
    labels silently attaches outcomes to the wrong variants.  Model fits must
    use this ordered mapping; masks remain appropriate only for exclusion.
    """
    lookup = {v: i for i, v in enumerate(view.variant_ids)}
    missing = [v for v in obs.variant_ids if v not in lookup]
    if missing:
        raise ValueError(f"observations are not in candidate view: {missing[:3]}")
    return np.array([lookup[v] for v in obs.variant_ids], dtype=int)


def _argmax_unobserved(
    scores: np.ndarray,
    taken: np.ndarray,
    variant_ids: tuple[str, ...] | None = None,
) -> int:
    """Identifier-stable argmax over unmeasured candidates.

    A row-index tie break makes a scientifically irrelevant input shuffle alter
    the selected experiment.  When identifiers are available, values equal to
    the maximum at numerical precision are broken lexicographically by ID.
    The optional fallback preserves compatibility for external callers.
    """
    masked = np.where(taken, -np.inf, scores)
    if not np.isfinite(masked).any():
        raise RuntimeError("no eligible unmeasured candidate remains")
    if variant_ids is not None:
        best = float(np.max(masked))
        tied = np.flatnonzero(
            (~taken) & np.isclose(masked, best, rtol=1e-12, atol=1e-12)
        )
        return min((int(i) for i in tied), key=lambda i: variant_ids[i])
    return int(np.argmax(masked))


def _standardise_targets(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Centre and scale revealed outcomes using the revealed set only."""
    mu = float(np.mean(y))
    sd = float(np.std(y))
    if not np.isfinite(sd) or sd < 1e-12:
        sd = 1.0
    return (y - mu) / sd, mu, sd


class AcquisitionPolicy(Protocol):
    name: str

    def select(
        self, view: CandidateView, obs: Observations, rng: np.random.Generator
    ) -> tuple[str, dict]:
        """Return the id of one unmeasured candidate, plus diagnostics."""


# ---------------------------------------------------------- model-free rules --
class RandomPolicy:
    """Uniform random acquisition over unmeasured eligible candidates."""

    name = "random"

    def select(self, view, obs, rng):
        taken = observed_mask(view, obs)
        eligible = np.flatnonzero(~taken)
        if eligible.size == 0:
            raise RuntimeError("no eligible candidate")
        idx = int(rng.choice(eligible))
        return view.variant_ids[idx], {}


class PriorRankPolicy:
    """Rank candidates by a frozen model score without fitting revealed outcomes."""

    name = "prior_rank"

    def select(self, view, obs, rng):
        taken = observed_mask(view, obs)
        idx = _argmax_unobserved(view.prior_score, taken, view.variant_ids)
        return view.variant_ids[idx], {"prior_score": float(view.prior_score[idx])}


class KCenterPolicy:
    """Representation-space k-centre (greedy farthest-point) diversity sampling.

    Distances are computed in the frozen, label-free embedding space.  No
    outcome-dependent rescaling is applied.
    """

    name = "kcenter"

    def __init__(self, embedding_key: str = "embedding") -> None:
        self.embedding_key = embedding_key

    def select(self, view, obs, rng):
        Z = view.embedding
        taken = observed_mask(view, obs)
        chosen = np.flatnonzero(taken)
        if chosen.size == 0:
            idx = int(rng.integers(view.n_candidates))
            return view.variant_ids[idx], {}
        # squared Euclidean distance to the nearest measured variant; cdist keeps
        # this a single BLAS call instead of materialising an (N, n_obs, d) array
        mind = cdist(Z, Z[chosen], metric="sqeuclidean").min(axis=1)
        idx = _argmax_unobserved(mind, taken, view.variant_ids)
        return view.variant_ids[idx], {"min_sq_dist": float(mind[idx])}


# -------------------------------------------------------- single-model rules --
class SingleModelPolicy:
    """Greedy / uncertainty / UCB / EI / Thompson on one fixed representation."""

    def __init__(
        self,
        acquisition: str,
        representation: str,
        *,
        prior_precision: float = 1.0,
        a0: float = 2.0,
        b0: float = 1.0,
        beta: float = 2.0,
        name: str | None = None,
    ) -> None:
        if acquisition not in {"greedy", "uncertainty", "ucb", "ei", "thompson"}:
            raise ValueError(f"unknown acquisition {acquisition!r}")
        self.acquisition = acquisition
        self.representation = representation
        self.prior_precision = prior_precision
        self.a0 = a0
        self.b0 = b0
        self.beta = beta
        self.name = name or f"{acquisition}_{representation}"

    def select(self, view, obs, rng):
        X = view.designs[self.representation]
        taken = observed_mask(view, obs)
        y_raw = obs.y
        if y_raw.size == 0:
            idx = int(rng.integers(view.n_candidates))
            return view.variant_ids[idx], {}
        y, mu_y, sd_y = _standardise_targets(y_raw)
        obs_idx = observation_indices(view, obs)
        post = fit_bayes_linear(
            X[obs_idx],
            y,
            prior_precision=unit_information_precision(X.shape[1], self.prior_precision),
            a0=self.a0,
            b0=self.b0,
        )
        mean, scale, epi, df = post.predict(X)

        if self.acquisition == "greedy":
            score = mean
        elif self.acquisition == "uncertainty":
            score = epi
        elif self.acquisition == "ucb":
            score = upper_confidence_bound(mean, epi, self.beta)
        elif self.acquisition == "ei":
            best = float(np.max(y))
            score = expected_improvement_t(mean, scale, df, best)
        else:  # thompson
            score = post.sample_function(X, rng)

        idx = _argmax_unobserved(score, taken, view.variant_ids)
        return view.variant_ids[idx], {
            "pred_mean": float(mean[idx] * sd_y + mu_y),
            "pred_sd": float(scale[idx] * sd_y),
            "pred_df": float(df),
            "acq_value": float(score[idx]),
        }


# --------------------------------------------------------- trust-aware rules --
class TrustMixturePolicy:
    """Expected improvement under a representation-trust mixture.

    Each step fits one surrogate per representation and weights them by
    leave-one-out predictive scores on revealed outcomes. ``fixed_weights``
    keeps the mixture weights constant for comparison.
    """

    def __init__(
        self,
        components: tuple[str, ...],
        *,
        acquisition: str = "ei",
        prior_precision: float = 1.0,
        a0: float = 2.0,
        b0: float = 1.0,
        temperature: float = 0.5,
        min_weight: float = 0.02,
        beta: float = 2.0,
        fixed_weights: bool = False,
        name: str | None = None,
    ) -> None:
        if acquisition not in {"ei", "ucb", "greedy"}:
            raise ValueError(f"unsupported mixture acquisition {acquisition!r}")
        self.components = tuple(components)
        self.acquisition = acquisition
        self.prior_precision = prior_precision
        self.a0 = a0
        self.b0 = b0
        self.temperature = temperature
        self.min_weight = min_weight
        self.beta = beta
        self.fixed_weights = fixed_weights
        self.name = name or ("ei_fixedmix" if fixed_weights else f"{acquisition}_trust")

    def select(self, view, obs, rng):
        taken = observed_mask(view, obs)
        y_raw = obs.y
        if y_raw.size == 0:
            idx = int(rng.integers(view.n_candidates))
            return view.variant_ids[idx], {}
        y, mu_y, sd_y = _standardise_targets(y_raw)
        obs_idx = observation_indices(view, obs)

        temperature = 0.0 if self.fixed_weights else self.temperature
        mixture = TrustMixtureSurrogate(
            self.components,
            prior_precision=self.prior_precision,
            a0=self.a0,
            b0=self.b0,
            temperature=temperature,
            min_weight=self.min_weight,
        )
        train = {k: view.designs[k][obs_idx] for k in self.components}
        full = {k: view.designs[k] for k in self.components}
        mixture.fit(train, y)
        preds = mixture.predict_components(full)
        mean, sd = mixture.predict(full, preds=preds)

        if self.acquisition == "ei":
            best = float(np.max(y))
            score = mixture.expected_improvement(full, best, preds=preds)
        elif self.acquisition == "greedy":
            score = mean
        else:
            score = upper_confidence_bound(
                mean, mixture.epistemic_sd(full, preds=preds), self.beta
            )

        idx = _argmax_unobserved(score, taken, view.variant_ids)
        diag = {
            "pred_mean": float(mean[idx] * sd_y + mu_y),
            "pred_sd": float(sd[idx] * sd_y),
            "pred_df": float("nan"),
            "acq_value": float(score[idx]),
        }
        for comp, w in mixture.trust.as_dict().items():
            diag[f"trust_{comp}"] = w
        return view.variant_ids[idx], diag


# ----------------------------------------------------------- leakage check --
class LeakyOracleRankPolicy:
    """Check that candidate views do not expose hidden outcomes."""

    name = "leaky_oracle_rank"

    def select(self, view, obs, rng):
        for attr in ("scores", "labels", "all_scores", "y_true"):
            if hasattr(view, attr):
                values = np.asarray(getattr(view, attr), dtype=float)
                taken = observed_mask(view, obs)
                idx = _argmax_unobserved(values, taken, view.variant_ids)
                return view.variant_ids[idx], {"leaked": True}
        raise PermissionError(
            "no hidden-outcome handle reachable from CandidateView: leakage guard holds"
        )


def build_policies(cfg: dict) -> dict[str, AcquisitionPolicy]:
    """Instantiate the precommitted comparator ladder from frozen config."""
    s = cfg["surrogate"]
    t = cfg["trust"]
    p = cfg["protocol"]
    kw = dict(prior_precision=s["prior_precision"], a0=s["a0"], b0=s["b0"])
    beta = p["ucb_beta"]
    comps = tuple(t["components"])
    registry: dict[str, AcquisitionPolicy] = {
        "random": RandomPolicy(),
        "prior_rank": PriorRankPolicy(),
        "greedy_plm": SingleModelPolicy("greedy", "plm", **kw),
        "unc_plm": SingleModelPolicy("uncertainty", "plm", **kw),
        "ucb_plm": SingleModelPolicy("ucb", "plm", beta=beta, **kw),
        "ei_plm": SingleModelPolicy("ei", "plm", **kw),
        "ts_plm": SingleModelPolicy("thompson", "plm", **kw),
        "kcenter_plm": KCenterPolicy(),
        "ei_cheap": SingleModelPolicy("ei", "cheap", **kw),
        "ei_anchor": SingleModelPolicy("ei", "anchor", **kw),
        # Greedy acquisition on sequence features is a useful comparator here.
        # A one-dimensional greedy anchor matches prior_rank when its slope is positive.
        "greedy_cheap": SingleModelPolicy("greedy", "cheap", **kw),
        # Single-model comparator that learns the frozen prior's weight.
        "ei_blend": SingleModelPolicy("ei", "blend", **kw),
        "greedy_blend": SingleModelPolicy("greedy", "blend", **kw),
        "ei_fixedmix": TrustMixturePolicy(
            comps, acquisition="ei", fixed_weights=True, min_weight=t["min_weight"], **kw
        ),
        "ei_trust": TrustMixturePolicy(
            comps,
            acquisition="ei",
            temperature=t["temperature"],
            min_weight=t["min_weight"],
            **kw,
        ),
        # Compare adaptive and fixed weights under the same greedy acquisition.
        "greedy_fixedmix": TrustMixturePolicy(
            comps, acquisition="greedy", fixed_weights=True,
            min_weight=t["min_weight"], name="greedy_fixedmix", **kw
        ),
        "greedy_trust": TrustMixturePolicy(
            comps,
            acquisition="greedy",
            temperature=t["temperature"],
            min_weight=t["min_weight"],
            name="greedy_trust",
            **kw,
        ),
    }
    registry["kcenter_plm"].name = "kcenter_plm"
    selected = p["policies"]
    missing = [n for n in selected if n not in registry]
    if missing:
        raise KeyError(f"config requests unknown policies: {missing}")
    return {n: registry[n] for n in selected}
