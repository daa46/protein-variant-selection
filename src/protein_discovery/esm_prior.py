"""Compute frozen ESM-2 scores and representations from protein sequences.

The model uses masked-marginal substitution scores and final-layer site
representations. Its weights remain fixed during this analysis.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .data import AMINO_ACIDS

DEFAULT_MODEL = "esm2_t6_8M_UR50D"


def _load_model(model_name: str, torch_home: str | os.PathLike | None):
    if torch_home is not None:
        os.environ["TORCH_HOME"] = str(torch_home)
        Path(torch_home).mkdir(parents=True, exist_ok=True)
    import torch
    import esm

    torch.set_num_threads(max(1, min(12, os.cpu_count() or 1)))
    if not hasattr(esm.pretrained, model_name):
        raise ValueError(f"unknown ESM model {model_name!r}")
    model, alphabet = getattr(esm.pretrained, model_name)()
    model.eval()
    for p in model.parameters():  # frozen: no gradient, no training
        p.requires_grad_(False)
    return torch, model, alphabet


def compute_site_quantities(
    sequence: str,
    *,
    model_name: str = DEFAULT_MODEL,
    n_pca: int = 24,
    batch_size: int = 8,
    torch_home: str | os.PathLike | None = None,
) -> dict[str, np.ndarray]:
    """Compute masked log-probabilities, site entropy and PCA site embeddings.

    Returns a dict with ``logp`` ``(L, 20)``, ``entropy`` ``(L,)``,
    ``emb_pca`` ``(L, n_pca)`` and ``pca_explained`` ``(n_pca,)``.
    """
    torch, model, alphabet = _load_model(model_name, torch_home)
    converter = alphabet.get_batch_converter()
    L = len(sequence)
    aa_tokens = [alphabet.get_idx(a) for a in AMINO_ACIDS]

    _, _, tokens = converter([("reference", sequence)])
    if tokens.shape[1] != L + int(alphabet.prepend_bos) + int(alphabet.append_eos):
        raise RuntimeError("unexpected tokenisation length")
    offset = int(alphabet.prepend_bos)

    # unmasked pass -> per-site representations
    with torch.no_grad():
        out = model(tokens, repr_layers=[model.num_layers], return_contacts=False)
    reps = out["representations"][model.num_layers][0, offset : offset + L, :].cpu().numpy()

    # masked passes -> masked marginals
    logp = np.zeros((L, 20), dtype=np.float64)
    for start in range(0, L, batch_size):
        positions = list(range(start, min(start + batch_size, L)))
        batch = tokens.repeat(len(positions), 1).clone()
        for row, p in enumerate(positions):
            batch[row, p + offset] = alphabet.mask_idx
        with torch.no_grad():
            logits = model(batch, return_contacts=False)["logits"]
            log_probs = torch.log_softmax(logits, dim=-1)
        for row, p in enumerate(positions):
            logp[p] = log_probs[row, p + offset, aa_tokens].cpu().numpy()

    # entropy of the masked distribution renormalised over the 20 standard residues
    shifted = logp - logp.max(axis=1, keepdims=True)
    q = np.exp(shifted)
    q /= q.sum(axis=1, keepdims=True)
    entropy = -(q * np.log(np.clip(q, 1e-30, None))).sum(axis=1)

    from sklearn.decomposition import PCA

    k = int(min(n_pca, reps.shape[0], reps.shape[1]))
    pca = PCA(n_components=k, random_state=0)
    emb_pca = pca.fit_transform(reps)
    explained = pca.explained_variance_ratio_

    return {
        "logp": logp,
        "entropy": entropy,
        "emb_pca": emb_pca.astype(np.float64),
        "pca_explained": np.asarray(explained, dtype=np.float64),
        "embedding_dim": np.array([reps.shape[1]], dtype=int),
    }


def cache_path(cache_dir: str | os.PathLike, assay_id: str, model_name: str) -> Path:
    return Path(cache_dir) / f"{assay_id}__{model_name}.npz"


def load_or_compute(
    sequence: str,
    assay_id: str,
    cache_dir: str | os.PathLike,
    *,
    model_name: str = DEFAULT_MODEL,
    n_pca: int = 24,
    batch_size: int = 8,
    torch_home: str | os.PathLike | None = None,
) -> dict[str, np.ndarray]:
    """Load cached site quantities, computing and caching them on first use."""
    path = cache_path(cache_dir, assay_id, model_name)
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    out = compute_site_quantities(
        sequence,
        model_name=model_name,
        n_pca=n_pca,
        batch_size=batch_size,
        torch_home=torch_home,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out
