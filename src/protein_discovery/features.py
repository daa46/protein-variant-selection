"""Construct sequence-derived features for variant-selection policies.

The cheap representation uses amino-acid identity, BLOSUM62, physicochemical
scales and position. The PLM representation uses frozen ESM-2 features. Both
are built from sequence information without experimental outcomes.
"""

from __future__ import annotations

import numpy as np

from .data import AMINO_ACIDS, AA_INDEX, Mutation

# ----------------------------------------------------------------- BLOSUM62 ---
_BLOSUM_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""


def _build_blosum62() -> np.ndarray:
    rows = [r.split() for r in _BLOSUM62_ROWS.strip().splitlines()]
    raw = np.array([[float(v) for v in r] for r in rows])
    assert raw.shape == (20, 20)
    assert np.allclose(raw, raw.T), "BLOSUM62 must be symmetric"
    # re-index from BLOSUM order into alphabetical AMINO_ACIDS order
    perm = [_BLOSUM_ORDER.index(a) for a in AMINO_ACIDS]
    return raw[np.ix_(perm, perm)]


BLOSUM62 = _build_blosum62()

# --------------------------------------------------- physicochemical scales ---
# Published scales, keyed by amino acid.  Each is z-scored across the 20 residues
# so that no single scale dominates the design matrix.
_SCALES_RAW: dict[str, dict[str, float]] = {
    # Kyte & Doolittle hydropathy
    "hydropathy": dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
                       H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
                       T=-0.7, W=-0.9, Y=-1.3, V=4.2),
    # Zamyatnin residue volume (A^3)
    "volume": dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4,
                   G=60.1, H=153.2, I=166.7, L=166.7, K=168.6, M=162.9, F=189.9,
                   P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0),
    # net charge at pH 7
    "charge": dict(A=0.0, R=1.0, N=0.0, D=-1.0, C=0.0, Q=0.0, E=-1.0, G=0.0, H=0.1,
                   I=0.0, L=0.0, K=1.0, M=0.0, F=0.0, P=0.0, S=0.0, T=0.0, W=0.0,
                   Y=0.0, V=0.0),
    # Grantham polarity
    "polarity": dict(A=8.1, R=10.5, N=11.6, D=13.0, C=5.5, Q=10.5, E=12.3, G=9.0,
                     H=10.4, I=5.2, L=4.9, K=11.3, M=5.7, F=5.2, P=8.0, S=9.2,
                     T=8.6, W=5.4, Y=6.2, V=5.9),
    # residue molecular weight
    "mol_weight": dict(A=89.1, R=174.2, N=132.1, D=133.1, C=121.2, Q=146.2, E=147.1,
                       G=75.1, H=155.2, I=131.2, L=131.2, K=146.2, M=149.2, F=165.2,
                       P=115.1, S=105.1, T=119.1, W=204.2, Y=181.2, V=117.1),
    # Pace & Scholtz helix propensity (kcal/mol; higher = worse helix former)
    "helix_penalty": dict(A=0.0, L=0.21, R=0.21, M=0.24, K=0.26, Q=0.39, E=0.40,
                          I=0.41, W=0.49, S=0.50, Y=0.53, F=0.54, H=0.61, V=0.61,
                          N=0.65, T=0.66, C=0.68, D=0.69, G=1.0, P=3.16),
    # Chou & Fasman beta-sheet propensity
    "sheet_propensity": dict(A=0.83, R=0.93, N=0.89, D=0.54, C=1.19, Q=1.10, E=0.37,
                             G=0.75, H=0.87, I=1.60, L=1.30, K=0.74, M=1.05, F=1.38,
                             P=0.55, S=0.75, T=1.19, W=1.37, Y=1.47, V=1.70),
    # Vihinen average residue flexibility
    "flexibility": dict(A=0.984, C=0.906, D=1.068, E=1.094, F=0.915, G=1.031,
                        H=0.950, I=0.927, K=1.102, L=0.935, M=0.952, N=1.048,
                        P=1.049, Q=1.037, R=1.008, S=1.046, T=0.997, V=0.931,
                        W=0.904, Y=0.929),
}

SCALE_NAMES = tuple(sorted(_SCALES_RAW))


def _build_scale_matrix() -> np.ndarray:
    mat = np.zeros((20, len(SCALE_NAMES)))
    for j, name in enumerate(SCALE_NAMES):
        vals = np.array([_SCALES_RAW[name][a] for a in AMINO_ACIDS], dtype=float)
        mat[:, j] = (vals - vals.mean()) / vals.std()
    return mat


SCALE_MATRIX = _build_scale_matrix()  # (20, n_scales), z-scored


def cheap_feature_names() -> list[str]:
    names = [f"wt_{a}" for a in AMINO_ACIDS]
    names += [f"mut_{a}" for a in AMINO_ACIDS]
    names += ["blosum62"]
    names += [f"d_{s}" for s in SCALE_NAMES]
    names += [f"wt_{s}" for s in SCALE_NAMES]
    names += ["rel_pos", "rel_pos_sq", "terminal_dist"]
    return names


def build_cheap_features(
    mutations: tuple[tuple[Mutation, ...], ...], seq_len: int
) -> np.ndarray:
    """Build the no-pretrained-model feature matrix for single substitutions.

    For a multi-mutant the per-mutation contributions are averaged and the
    positional terms use the first mutated site; the pilot's candidate pools are
    singles-only, so this path exists for completeness and is unit tested.
    """
    n = len(mutations)
    n_scale = len(SCALE_NAMES)
    dim = 20 + 20 + 1 + n_scale + n_scale + 3
    X = np.zeros((n, dim), dtype=float)
    denom = max(seq_len - 1, 1)
    for i, muts in enumerate(mutations):
        k = len(muts)
        off = 0
        for mu in muts:
            wi, mi = AA_INDEX[mu.wt], AA_INDEX[mu.mut]
            X[i, wi] += 1.0 / k
            X[i, 20 + mi] += 1.0 / k
            X[i, 40] += BLOSUM62[wi, mi] / k
            X[i, 41 : 41 + n_scale] += (SCALE_MATRIX[mi] - SCALE_MATRIX[wi]) / k
            X[i, 41 + n_scale : 41 + 2 * n_scale] += SCALE_MATRIX[wi] / k
        off = 41 + 2 * n_scale
        pos = muts[0].pos
        rel = (pos - 1) / denom
        X[i, off] = rel
        X[i, off + 1] = rel * rel
        X[i, off + 2] = min(pos - 1, seq_len - pos) / max(seq_len, 1)
    return X


def plm_feature_names(n_pca: int) -> list[str]:
    return ["llr", "logp_mut", "logp_wt", "site_entropy"] + [f"emb_pc{j}" for j in range(n_pca)]


def build_plm_features(
    mutations: tuple[tuple[Mutation, ...], ...],
    logp: np.ndarray,
    entropy: np.ndarray,
    emb_pca: np.ndarray,
) -> np.ndarray:
    """Assemble PLM features from cached per-position quantities.

    Parameters
    ----------
    logp
        ``(L, 20)`` masked log-probabilities over the standard amino acids.
    entropy
        ``(L,)`` entropy of the masked distribution at each site.
    emb_pca
        ``(L, n_pca)`` PCA-reduced per-residue representation of the reference
        sequence.  The PCA is fitted on this protein's own ``L`` site
        representations, which involves no outcomes.
    """
    n = len(mutations)
    n_pca = emb_pca.shape[1]
    X = np.zeros((n, 4 + n_pca), dtype=float)
    for i, muts in enumerate(mutations):
        k = len(muts)
        llr = logp_mut = logp_wt = ent = 0.0
        pca_acc = np.zeros(n_pca)
        for mu in muts:
            p = mu.pos - 1
            wi, mi = AA_INDEX[mu.wt], AA_INDEX[mu.mut]
            llr += (logp[p, mi] - logp[p, wi]) / k
            logp_mut += logp[p, mi] / k
            logp_wt += logp[p, wi] / k
            ent += entropy[p] / k
            pca_acc += emb_pca[p] / k
        X[i, 0] = llr
        X[i, 1] = logp_mut
        X[i, 2] = logp_wt
        X[i, 3] = ent
        X[i, 4:] = pca_acc
    return X


def standardise(X: np.ndarray) -> np.ndarray:
    """Centre and scale columns using the candidate pool itself (label-free)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd
