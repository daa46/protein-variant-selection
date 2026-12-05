"""Loading and validation of measured substitution assays.

The only place in the package that ever reads a column of experimental
outcomes off disk.  Everything downstream receives either a
:class:`~protein_discovery.oracle.MeasuredOracle` (which hides the outcomes) or
an explicit evaluation handle.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AMINO_ACIDS)}

_TOKEN_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


class MutationParseError(ValueError):
    """Raised when a mutant token cannot be interpreted."""


@dataclass(frozen=True, slots=True)
class Mutation:
    """A single amino-acid substitution, position is 1-based."""

    wt: str
    pos: int
    mut: str

    def __post_init__(self) -> None:
        if self.wt not in AA_INDEX:
            raise MutationParseError(f"wild-type residue {self.wt!r} is not a standard amino acid")
        if self.mut not in AA_INDEX:
            raise MutationParseError(f"mutant residue {self.mut!r} is not a standard amino acid")
        if self.pos < 1:
            raise MutationParseError(f"position {self.pos} is not 1-based")

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.wt}{self.pos}{self.mut}"


def parse_mutant(token: str) -> tuple[Mutation, ...]:
    """Parse a ProteinGym ``mutant`` token into an ordered tuple of mutations.

    Handles single substitutions (``"A23C"``) and colon-separated multiple
    mutants (``"A23C:D45E"``).  Mutations are returned sorted by position so
    that two spellings of the same variant compare equal.
    """
    if not isinstance(token, str) or not token.strip():
        raise MutationParseError(f"empty mutant token: {token!r}")
    parts = [p.strip() for p in token.strip().split(":") if p.strip()]
    if not parts:
        raise MutationParseError(f"empty mutant token: {token!r}")
    muts = []
    for part in parts:
        m = _TOKEN_RE.match(part)
        if m is None:
            raise MutationParseError(f"malformed substitution {part!r} in {token!r}")
        muts.append(Mutation(m.group(1), int(m.group(2)), m.group(3)))
    positions = [m.pos for m in muts]
    if len(set(positions)) != len(positions):
        raise MutationParseError(f"repeated position in multi-mutant {token!r}")
    return tuple(sorted(muts, key=lambda m: m.pos))


def apply_mutations(reference: str, muts: Iterable[Mutation]) -> str:
    """Apply mutations to ``reference``, checking each wild-type residue."""
    seq = list(reference)
    for mu in muts:
        if mu.pos > len(seq):
            raise MutationParseError(f"position {mu.pos} beyond reference length {len(seq)}")
        if seq[mu.pos - 1] != mu.wt:
            raise MutationParseError(
                f"reference residue at {mu.pos} is {seq[mu.pos - 1]!r}, mutant token claims {mu.wt!r}"
            )
        seq[mu.pos - 1] = mu.mut
    return "".join(seq)


@dataclass(frozen=True)
class AssayDataset:
    """An immutable measured assay panel.

    ``scores`` are present here because something has to read them, but this
    object is only ever handed to :class:`MeasuredOracle` or to the evaluation
    module.  Acquisition policies never see an ``AssayDataset``.
    """

    assay_id: str
    uniprot_id: str
    target_seq: str
    variant_ids: tuple[str, ...]
    mutations: tuple[tuple[Mutation, ...], ...]
    scores: np.ndarray
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.variant_ids)
        if len(self.mutations) != n or len(self.scores) != n:
            raise ValueError("variant_ids, mutations and scores must have equal length")
        if len(set(self.variant_ids)) != n:
            raise ValueError("duplicate variant ids")
        if not np.all(np.isfinite(self.scores)):
            raise ValueError("non-finite experimental score present")

    @property
    def n_variants(self) -> int:
        return len(self.variant_ids)

    @property
    def seq_len(self) -> int:
        return len(self.target_seq)

    def single_mutation_sites(self) -> np.ndarray:
        """1-based position of each variant's first mutation (for diagnostics)."""
        return np.array([m[0].pos for m in self.mutations], dtype=int)


def _canonical_id(muts: Sequence[Mutation]) -> str:
    return ":".join(str(m) for m in muts)


def load_assay_frame(archive: str, filename: str) -> pd.DataFrame:
    """Read a single assay CSV out of the ProteinGym archive without extracting all of it."""
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if n.endswith("/" + filename) or n == filename]
        if not names:
            raise FileNotFoundError(f"{filename} not present in {archive}")
        with zf.open(names[0]) as fh:
            payload = fh.read()
    return pd.read_csv(io.BytesIO(payload))


def build_assay_dataset(
    frame: pd.DataFrame,
    *,
    assay_id: str,
    uniprot_id: str,
    target_seq: str,
    score_column: str = "DMS_score",
    singles_only: bool = True,
    provenance: dict | None = None,
) -> tuple[AssayDataset, dict]:
    """Validate a raw assay frame and build an :class:`AssayDataset`.

    Returns the dataset plus a dictionary of rejection counts, so that data
    losses are reported rather than silently absorbed.
    """
    required = {"mutant", score_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{assay_id}: assay file missing columns {sorted(missing)}")

    report = {
        "rows_in_file": int(len(frame)),
        "dropped_missing_score": 0,
        "dropped_unparseable": 0,
        "dropped_multi_mutant": 0,
        "dropped_reference_mismatch": 0,
        "dropped_duplicate": 0,
        "dropped_sequence_mismatch": 0,
    }

    scores_raw = pd.to_numeric(frame[score_column], errors="coerce")
    keep_finite = np.isfinite(scores_raw.to_numpy(dtype=float))
    report["dropped_missing_score"] = int((~keep_finite).sum())

    seen: set[str] = set()
    ids: list[str] = []
    muts_list: list[tuple[Mutation, ...]] = []
    vals: list[float] = []

    has_seq_col = "mutated_sequence" in frame.columns
    mutant_col = frame["mutant"].to_numpy()
    seq_col = frame["mutated_sequence"].to_numpy() if has_seq_col else None
    score_vals = scores_raw.to_numpy(dtype=float)

    for i in range(len(frame)):
        if not keep_finite[i]:
            continue
        try:
            muts = parse_mutant(mutant_col[i])
        except MutationParseError:
            report["dropped_unparseable"] += 1
            continue
        if singles_only and len(muts) > 1:
            report["dropped_multi_mutant"] += 1
            continue
        try:
            rebuilt = apply_mutations(target_seq, muts)
        except MutationParseError:
            report["dropped_reference_mismatch"] += 1
            continue
        if seq_col is not None:
            given = seq_col[i]
            if isinstance(given, str) and given != rebuilt:
                report["dropped_sequence_mismatch"] += 1
                continue
        vid = _canonical_id(muts)
        if vid in seen:
            report["dropped_duplicate"] += 1
            continue
        seen.add(vid)
        ids.append(vid)
        muts_list.append(muts)
        vals.append(float(score_vals[i]))

    if not ids:
        raise ValueError(f"{assay_id}: no eligible variants survived validation")

    dataset = AssayDataset(
        assay_id=assay_id,
        uniprot_id=uniprot_id,
        target_seq=target_seq,
        variant_ids=tuple(ids),
        mutations=tuple(muts_list),
        scores=np.asarray(vals, dtype=float),
        provenance=dict(provenance or {}),
    )
    report["variants_kept"] = dataset.n_variants
    return dataset, report


def stable_hash(text: str) -> str:
    """SHA-256 hex digest; used for label-free deterministic ordering."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_fraction(text: str) -> float:
    """Map a string deterministically into [0, 1) for pseudo-random ordering."""
    return int(stable_hash(text)[:16], 16) / float(1 << 64)


def derive_seed(*parts: object) -> int:
    """Derive a reproducible 32-bit seed from arbitrary values using SHA-256."""
    joined = "\x1f".join(repr(p) for p in parts)
    return int(stable_hash(joined)[:8], 16)


def validate_sequence(seq: str) -> bool:
    """True when the sequence contains only the 20 standard amino acids."""
    return isinstance(seq, str) and len(seq) > 0 and all(c in AA_INDEX for c in seq)
