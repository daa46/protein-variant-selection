"""Replay variant selection on measured panels with outcomes hidden from policies.

Policies share the same starting measurements, candidates and budget. The
oracle reveals one eligible outcome at a time.
"""

from __future__ import annotations

import resource
import time
from dataclasses import dataclass, field

import numpy as np

from .data import AssayDataset, derive_seed
from .oracle import MeasuredOracle, Observation, Observations, OracleViolation
from .policies import CandidateView


def initial_indices(
    assay_id: str, seed: int, pool_size: int, n_init: int, rule: str = "uniform_random_seed_specific"
) -> np.ndarray:
    """Seed-specific initial measured set, shared by every policy.

    Drawn from the candidate index set only; no feature or outcome information
    enters the draw for the primary rule, which keeps the starting conditions
    identical and unbiased across policies.
    """
    if n_init > pool_size:
        raise ValueError(f"n_init={n_init} exceeds pool size {pool_size}")
    rng = np.random.default_rng(derive_seed("init", assay_id, int(seed)))
    if rule == "uniform_random_seed_specific":
        return np.sort(rng.choice(pool_size, size=n_init, replace=False))
    raise ValueError(f"unknown initialisation rule {rule!r}")


def id_invariant_initial_indices(
    view: CandidateView, assay_id: str, seed: int, n_init: int
) -> np.ndarray:
    """Uniform pseudo-random initial IDs independent of candidate row order."""
    if n_init > view.n_candidates:
        raise ValueError(f"n_init={n_init} exceeds pool size {view.n_candidates}")
    ranked = sorted(
        range(view.n_candidates),
        key=lambda i: (
            derive_seed("phase3_init_variant", assay_id, int(seed), view.variant_ids[i]),
            view.variant_ids[i],
        ),
    )
    selected_ids = {view.variant_ids[i] for i in ranked[:n_init]}
    return np.array(
        [i for i, variant_id in enumerate(view.variant_ids) if variant_id in selected_ids],
        dtype=int,
    )


def diverse_initial_indices(
    view: CandidateView, assay_id: str, seed: int, n_init: int
) -> np.ndarray:
    """Secondary initialisation: farthest-point spread in the frozen embedding.

    Used only for the initialisation-sensitivity analysis, never for the primary
    result.  Label-free.
    """
    rng = np.random.default_rng(derive_seed("diverse_init", assay_id, int(seed)))
    Z = view.embedding
    n = Z.shape[0]
    picked = [int(rng.integers(n))]
    mind = ((Z - Z[picked[0]]) ** 2).sum(axis=1)
    while len(picked) < n_init:
        nxt = int(np.argmax(np.where(np.isin(np.arange(n), picked), -np.inf, mind)))
        picked.append(nxt)
        mind = np.minimum(mind, ((Z - Z[nxt]) ** 2).sum(axis=1))
    return np.sort(np.array(picked, dtype=int))


@dataclass
class EpisodeResult:
    assay_id: str
    uniprot_id: str
    split: str
    policy: str
    seed: int
    init_ids: tuple[str, ...]
    rows: list[dict] = field(default_factory=list)
    wall_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    failure: str | None = None


def run_episode(
    dataset: AssayDataset,
    view: CandidateView,
    policy,
    *,
    seed: int,
    split: str,
    init_idx: np.ndarray,
    n_queries: int,
    allow_repeat: bool = False,
) -> EpisodeResult:
    """Run one policy on one assay for one seed."""
    oracle = MeasuredOracle(dataset, candidate_ids=view.variant_ids)
    obs = Observations()
    rng = np.random.default_rng(derive_seed("policy", policy.name, dataset.assay_id, int(seed)))

    result = EpisodeResult(
        assay_id=dataset.assay_id,
        uniprot_id=dataset.uniprot_id,
        split=split,
        policy=policy.name,
        seed=int(seed),
        init_ids=tuple(view.variant_ids[i] for i in init_idx),
    )

    t0 = time.perf_counter()
    try:
        for i in init_idx:
            vid = view.variant_ids[int(i)]
            score = oracle.reveal(vid)
            obs.add(Observation(step=0, variant_id=vid, score=score, source="init"))

        for step in range(1, n_queries + 1):
            chosen, diag = policy.select(view, obs, rng)
            if chosen not in view.variant_ids:
                raise OracleViolation(f"policy {policy.name} returned ineligible id {chosen!r}")
            if chosen in obs and not allow_repeat:
                raise OracleViolation(f"policy {policy.name} returned duplicate id {chosen!r}")
            score = oracle.reveal(chosen, allow_repeat=allow_repeat)
            obs.add(Observation(step=step, variant_id=chosen, score=score, source="query"))
            row = {
                "assay_id": dataset.assay_id,
                "uniprot_id": dataset.uniprot_id,
                "split": split,
                "policy": policy.name,
                "seed": int(seed),
                "step": step,
                "variant_id": chosen,
                "score": score,
                "best_so_far": obs.best(),
                "site": view.sites[view.index_of(chosen)] if view.sites.size else -1,
            }
            row.update({k: v for k, v in diag.items()})
            result.rows.append(row)
    except Exception as exc:  # recorded, never silently swallowed
        result.failure = f"{type(exc).__name__}: {exc}"

    result.wall_seconds = time.perf_counter() - t0
    result.peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return result


class ReplayRunner:
    """Runs the full policy ladder over assays and seeds under one protocol."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        p = cfg["protocol"]
        self.n_init = int(p["n_init"])
        self.n_queries = int(p["n_queries"])
        self.init_rule = p["init_rule"]
        self.allow_repeat = bool(cfg["oracle"]["allow_repeat_queries"])

    def run_assay(
        self,
        dataset: AssayDataset,
        view: CandidateView,
        policies: dict,
        seeds: list[int],
        split: str,
        *,
        init_mode: str = "primary",
        progress=None,
    ) -> list[EpisodeResult]:
        results: list[EpisodeResult] = []
        for seed in seeds:
            if init_mode == "primary":
                if self.init_rule == "uniform_random_id_seed_specific":
                    init_idx = id_invariant_initial_indices(
                        view, dataset.assay_id, seed, self.n_init
                    )
                else:
                    init_idx = initial_indices(
                        dataset.assay_id, seed, view.n_candidates, self.n_init, self.init_rule
                    )
            elif init_mode == "diverse":
                init_idx = diverse_initial_indices(view, dataset.assay_id, seed, self.n_init)
            else:
                raise ValueError(f"unknown init_mode {init_mode!r}")

            for name, policy in policies.items():
                res = run_episode(
                    dataset,
                    view,
                    policy,
                    seed=seed,
                    split=split,
                    init_idx=init_idx,
                    n_queries=self.n_queries,
                    allow_repeat=self.allow_repeat,
                )
                results.append(res)
                if progress is not None:
                    progress(res)
        return results
