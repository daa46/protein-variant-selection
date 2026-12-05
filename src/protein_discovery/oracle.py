"""Measured oracle and observation record for replaying variant selection.

The candidate view contains no unrevealed outcomes. The oracle keeps measured
scores inside the reveal function and returns one outcome per eligible query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .data import AssayDataset


class OracleViolation(RuntimeError):
    """Raised on a duplicate query, an ineligible query, or budget exhaustion."""


@dataclass(frozen=True, slots=True)
class Observation:
    """One revealed measurement."""

    step: int
    variant_id: str
    score: float
    source: str  # "init" or "query"


class Observations:
    """The growing revealed set.  This is all a policy is allowed to know."""

    __slots__ = ("_records", "_index")

    def __init__(self) -> None:
        self._records: list[Observation] = []
        self._index: dict[str, int] = {}

    def add(self, obs: Observation) -> None:
        if obs.variant_id in self._index:
            raise OracleViolation(f"variant {obs.variant_id} already observed")
        self._index[obs.variant_id] = len(self._records)
        self._records.append(obs)

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, variant_id: object) -> bool:
        return variant_id in self._index

    @property
    def records(self) -> tuple[Observation, ...]:
        return tuple(self._records)

    @property
    def variant_ids(self) -> tuple[str, ...]:
        return tuple(r.variant_id for r in self._records)

    @property
    def y(self) -> np.ndarray:
        return np.array([r.score for r in self._records], dtype=float)

    def best(self) -> float:
        if not self._records:
            return float("-inf")
        return float(max(r.score for r in self._records))

    def best_trajectory(self) -> np.ndarray:
        """Running maximum over the revealed sequence."""
        return np.maximum.accumulate(self.y) if self._records else np.empty(0)


class MeasuredOracle:
    """Read-only access to one previously measured assay panel.

    Only :meth:`reveal` discloses an outcome, one eligible variant at a time.
    There is deliberately no method that returns the full score vector, a
    sorted ranking, a quantile, or any summary statistic of unrevealed labels.
    """

    __slots__ = ("_reveal_fn", "_candidate_ids", "_id_to_pos", "_revealed", "_assay_id", "_n_calls")

    def __init__(self, dataset: AssayDataset, candidate_ids: tuple[str, ...] | None = None) -> None:
        ids = tuple(dataset.variant_ids) if candidate_ids is None else tuple(candidate_ids)
        full_index = {v: i for i, v in enumerate(dataset.variant_ids)}
        unknown = [v for v in ids if v not in full_index]
        if unknown:
            raise ValueError(f"candidate ids not in assay: {unknown[:3]}")

        # Hidden outcomes live only in this closure's cell.
        scores = np.array(dataset.scores, dtype=float, copy=True)
        positions = {v: full_index[v] for v in ids}

        def _reveal_fn(variant_id: str) -> float:
            return float(scores[positions[variant_id]])

        self._reveal_fn: Callable[[str], float] = _reveal_fn
        self._candidate_ids = ids
        self._id_to_pos = {v: i for i, v in enumerate(ids)}
        self._revealed: set[str] = set()
        self._assay_id = dataset.assay_id
        self._n_calls = 0

    # ------------------------------------------------------------- metadata --
    @property
    def assay_id(self) -> str:
        return self._assay_id

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return self._candidate_ids

    @property
    def n_candidates(self) -> int:
        return len(self._candidate_ids)

    @property
    def n_calls(self) -> int:
        return self._n_calls

    def is_revealed(self, variant_id: str) -> bool:
        return variant_id in self._revealed

    def unobserved_mask(self) -> np.ndarray:
        mask = np.ones(len(self._candidate_ids), dtype=bool)
        for v in self._revealed:
            mask[self._id_to_pos[v]] = False
        return mask

    # ---------------------------------------------------------------- query --
    def reveal(self, variant_id: str, *, allow_repeat: bool = False) -> float:
        """Disclose the measured outcome of one eligible, unobserved variant."""
        if variant_id not in self._id_to_pos:
            raise OracleViolation(
                f"{variant_id!r} is not an eligible candidate in assay {self._assay_id}"
            )
        if variant_id in self._revealed and not allow_repeat:
            raise OracleViolation(
                f"{variant_id!r} already measured; repeat queries are disabled because no "
                "verified independent replicate measurements are available"
            )
        self._revealed.add(variant_id)
        self._n_calls += 1
        return self._reveal_fn(variant_id)


@dataclass
class EvaluationHandle:
    """Full-outcome access, for scoring a *sealed* run only.

    Constructed by :mod:`protein_discovery.metrics` after a run finishes.  Never
    passed to a policy or to feature construction.
    """

    assay_id: str
    uniprot_id: str
    candidate_ids: tuple[str, ...]
    scores: np.ndarray
    extras: dict = field(default_factory=dict)

    @classmethod
    def from_dataset(
        cls, dataset: AssayDataset, candidate_ids: tuple[str, ...] | None = None
    ) -> "EvaluationHandle":
        index = {v: i for i, v in enumerate(dataset.variant_ids)}
        ids = tuple(dataset.variant_ids) if candidate_ids is None else tuple(candidate_ids)
        pos = np.array([index[v] for v in ids], dtype=int)
        return cls(
            assay_id=dataset.assay_id,
            uniprot_id=dataset.uniprot_id,
            candidate_ids=ids,
            scores=np.asarray(dataset.scores, dtype=float)[pos],
        )

    def percentile_of(self, value: float) -> float:
        """Within-assay percentile of ``value`` among the measured candidate pool."""
        return float(100.0 * np.mean(self.scores <= value))

    def top_threshold(self, fraction: float) -> float:
        return float(np.quantile(self.scores, 1.0 - fraction))

    @property
    def pool_max(self) -> float:
        return float(self.scores.max())
