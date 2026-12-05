"""Load measured assays and align sequence-derived candidate features."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import AssayDataset, parse_mutant
from .policies import CandidateView

#: Prepared design matrices stored on disk.
STORED_DESIGN_KEYS = ("anchor", "plm", "cheap")

#: The blend joins the frozen prior with label-only features at load time.
#: One model then learns their relative weights, providing a single-model
#: comparator to the separate-model mixture.
DESIGN_KEYS = STORED_DESIGN_KEYS + ("blend",)


def load_assay(assay_dir: str | Path, assay_id: str) -> AssayDataset:
    """Load one validated measured panel, outcomes included."""
    path = Path(assay_dir) / f"{assay_id}.npz"
    with np.load(path, allow_pickle=False) as z:
        variant_ids = tuple(str(v) for v in z["variant_ids"])
        scores = z["scores"].astype(float)
        target_seq = str(z["target_seq"][0])
        uniprot_id = str(z["uniprot_id"][0])
    return AssayDataset(
        assay_id=assay_id,
        uniprot_id=uniprot_id,
        target_seq=target_seq,
        variant_ids=variant_ids,
        mutations=tuple(parse_mutant(v) for v in variant_ids),
        scores=scores,
        provenance={"assay_cache": str(path)},
    )


def load_view(feature_dir: str | Path, assay_id: str, variant_ids: tuple[str, ...]) -> CandidateView:
    """Load the label-free candidate view, aligned to ``variant_ids``."""
    path = Path(feature_dir) / f"{assay_id}.npz"
    with np.load(path, allow_pickle=False) as z:
        feat_ids = [str(v) for v in z["variant_ids"]]
        designs = {k: z[k].astype(float) for k in STORED_DESIGN_KEYS}
        prior_score = z["prior_score"].astype(float)
        embedding = z["embedding"].astype(float)
        sites = z["sites"].astype(int)
        seq_len = int(z["seq_len"][0])

    if tuple(feat_ids) != tuple(variant_ids):
        order = {v: i for i, v in enumerate(feat_ids)}
        missing = [v for v in variant_ids if v not in order]
        if missing:
            raise ValueError(f"{assay_id}: {len(missing)} variants lack features")
        idx = np.array([order[v] for v in variant_ids], dtype=int)
        designs = {k: v[idx] for k, v in designs.items()}
        prior_score = prior_score[idx]
        embedding = embedding[idx]
        sites = sites[idx]

    # Both components are already standardised without using outcomes.
    designs["blend"] = np.column_stack([designs["anchor"], designs["cheap"]])

    return CandidateView(
        assay_id=assay_id,
        variant_ids=tuple(variant_ids),
        designs=designs,
        prior_score=prior_score,
        embedding=embedding,
        seq_len=seq_len,
        sites=sites,
    )


def load_pair(
    assay_dir: str | Path, feature_dir: str | Path, assay_id: str
) -> tuple[AssayDataset, CandidateView]:
    dataset = load_assay(assay_dir, assay_id)
    view = load_view(feature_dir, assay_id, dataset.variant_ids)
    return dataset, view
