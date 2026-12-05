"""Deterministic, budget-charged randomized probe schedules.

Probe steps are fixed before an episode starts.  At a probe step the selected
variant is the first still-unobserved item in a deterministic random priority
ordering.  Conditional on the history, this is uniform over the remaining
pool, so its selection probability is exactly ``1 / n_remaining``.

The priority seed is derived from the assay and the shared initial set, not
from a policy-specific RNG.  Matched probe-control policies therefore use the
same random ordering while retaining their own sequential histories.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import derive_seed
from .oracle import Observations
from .policies import CandidateView, observed_mask


@dataclass(frozen=True)
class ProbeSchedule:
    """Fixed query positions occupied by randomized probes."""

    positions: tuple[int, ...]
    total_queries: int = 40
    name: str = "probe"
    id_invariant: bool = False

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.positions))) != self.positions:
            raise ValueError("probe positions must be unique and increasing")
        if any(p < 1 or p > self.total_queries for p in self.positions):
            raise ValueError("probe position outside the query budget")

    @classmethod
    def evenly_spaced(
        cls, n_probes: int, *, total_queries: int = 40, name: str | None = None
    ) -> "ProbeSchedule":
        if n_probes < 0 or n_probes > total_queries:
            raise ValueError("n_probes must lie in [0, total_queries]")
        if n_probes == 0:
            positions: tuple[int, ...] = ()
        else:
            # Four probes fall at steps 10, 20, 30 and 40; eight fall every five steps.
            if total_queries % n_probes:
                raise ValueError("even schedule requires total_queries divisible by n_probes")
            stride = total_queries // n_probes
            positions = tuple(range(stride, total_queries + 1, stride))
        return cls(positions, total_queries, name or f"probe{n_probes}")

    def is_probe(self, step: int) -> bool:
        return int(step) in self.positions


def episode_fingerprint(obs: Observations) -> tuple[str, ...]:
    """The shared initial IDs, used as a stable episode/seed identifier."""
    return tuple(sorted(r.variant_id for r in obs.records if r.source == "init"))


def select_random_probe(
    view: CandidateView,
    obs: Observations,
    schedule: ProbeSchedule,
    step: int,
) -> tuple[str, float, int]:
    """Select one remaining candidate and return id, probability and pool size."""
    if not schedule.is_probe(step):
        raise ValueError(f"step {step} is not a probe position")
    taken = observed_mask(view, obs)
    eligible = np.flatnonzero(~taken)
    if eligible.size == 0:
        raise RuntimeError("no eligible candidate for probe")
    seed = derive_seed(
        "phase2_probe_priority",
        schedule.name,
        view.assay_id,
        episode_fingerprint(obs),
    )
    if schedule.id_invariant:
        # Hash each identifier independently so a harmless input-row shuffle
        # cannot change which experimental variant a seed denotes.
        priority = sorted(
            eligible,
            key=lambda i: (
                derive_seed(
                    "phase3_probe_variant",
                    seed,
                    view.variant_ids[int(i)],
                ),
                view.variant_ids[int(i)],
            ),
        )
        idx = int(priority[0])
    else:
        # Historical Phase II behavior retained for exact provenance.
        priority = np.random.default_rng(seed).permutation(view.n_candidates)
        idx = next(int(i) for i in priority if not taken[int(i)])
    return view.variant_ids[idx], 1.0 / float(eligible.size), int(eligible.size)
