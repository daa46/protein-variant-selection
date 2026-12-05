"""Evaluation.

This module is the only consumer of full measured outcomes, and it runs after a
set of episodes is finished.  Nothing here feeds back into feature
construction, hyperparameter choice or acquisition.

The unit of independent inference is the protein, not the seed and not the
variant.  Seeds are repeated runs of a stochastic algorithm on the same
landscape; variants within a protein are dependent.  Every aggregate therefore
collapses seeds within an assay first, then treats proteins as the sampling
unit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .oracle import EvaluationHandle


def expected_random_best_percentile(n_draws: int, pool_size: int) -> float:
    """Expected within-assay percentile of the best of ``n_draws`` uniform draws.

    Exact for sampling without replacement from ``pool_size`` distinct ranks:
    ``E[max rank] = n (N + 1) / (n + 1)``.  Used as an analytic sanity reference
    for the random policy; it is an evaluation-side quantity only.
    """
    if n_draws <= 0 or pool_size <= 0:
        return float("nan")
    n, N = float(n_draws), float(pool_size)
    return float(100.0 * (n * (N + 1.0) / (n + 1.0)) / N)


def _best_rank_distribution(n_draws: int, pool_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact distribution of the best rank when drawing without replacement.

    ``P(R = r) = C(N - r, m - 1) / C(N, m)`` for ``r = 1 .. N - m + 1``.
    """
    from scipy.special import gammaln

    m, N = int(n_draws), int(pool_size)
    r = np.arange(1, N - m + 2, dtype=float)

    def log_choose(a, b):
        return gammaln(a + 1.0) - gammaln(b + 1.0) - gammaln(a - b + 1.0)

    log_p = log_choose(N - r, m - 1) - log_choose(float(N), float(m))
    p = np.exp(log_p)
    return r, p / p.sum()


def expected_random_tail_depth(n_draws: int, pool_size: int) -> float:
    """Expected ``-log10`` tail fraction of the best of ``n_draws`` uniform draws.

    The analytic reference for the revised primary endpoint.  Computed exactly
    from the best-rank distribution rather than by plugging the mean rank into
    the logarithm, which would be wrong by Jensen's inequality.  Evaluation-side
    only: no policy sees it.
    """
    if n_draws <= 0 or pool_size <= 0 or n_draws > pool_size:
        return float("nan")
    r, p = _best_rank_distribution(n_draws, pool_size)
    return float(np.sum(p * -np.log10(r / float(pool_size))))


#: The 5% threshold was set in advance. Development added 1% and 0.2% to
#: resolve the upper tail, and 10% for comparison with ProteinGym studies.
TOP_FRACTIONS = (0.10, 0.05, 0.01, 0.002)

#: Number of best revealed variants averaged by the robust co-primary endpoint.
TOP_K_ROBUST = 5


class AssayEvaluator:
    """Scores sealed episodes for one assay against its full measured panel."""

    def __init__(self, handle: EvaluationHandle, top_fraction: float = 0.05) -> None:
        self.handle = handle
        self.top_fraction = top_fraction
        self._sorted = np.sort(handle.scores)
        self._pool_size = handle.scores.size
        self._top_threshold = handle.top_threshold(top_fraction)
        self._thresholds = {f: handle.top_threshold(f) for f in TOP_FRACTIONS}
        self._pool_max = float(handle.scores.max())
        self._pool_median = float(np.median(handle.scores))

    # ------------------------------------------------------------- helpers --
    def percentile(self, value: float) -> float:
        """Fraction of the measured pool at or below ``value``, in percent."""
        return float(100.0 * np.searchsorted(self._sorted, value, side="right") / self._pool_size)

    def rank_from_top(self, value: float) -> int:
        """How many measured variants are at least as fit as ``value`` (1 = best)."""
        n_at_least = self._pool_size - int(np.searchsorted(self._sorted, value, side="left"))
        return int(max(n_at_least, 1))

    def tail_fraction(self, value: float) -> float:
        """Fraction of the panel at least as fit as ``value``; smaller is better."""
        return self.rank_from_top(value) / self._pool_size

    def tail_depth(self, value: float) -> float:
        """``-log10`` of the tail fraction: how deep into the good tail we reached.

        This is the revised primary endpoint.  It is a monotone transform of the
        best measured fitness found, so it ranks policies identically within an
        assay, but unlike the raw percentile it does not saturate: uniform random
        sampling of ``m`` variants sits at ``log10(m + 1)`` regardless of panel
        size, while reaching the panel optimum sits at ``log10(N)``.  That keeps
        the quantity comparable across assays of different size and leaves the
        extreme tail - the part an engineering campaign cares about - resolvable.
        """
        return float(-np.log10(self.tail_fraction(value)))

    @property
    def pool_size(self) -> int:
        return int(self._pool_size)

    @property
    def pool_max(self) -> float:
        return self._pool_max

    # -------------------------------------------------------------- scoring --
    def score_episode(
        self, episode, budgets: tuple[int, ...], n_init: int
    ) -> list[dict]:
        """One row per (episode, budget)."""
        if episode.failure is not None:
            return [
                {
                    "assay_id": episode.assay_id,
                    "uniprot_id": episode.uniprot_id,
                    "split": episode.split,
                    "policy": episode.policy,
                    "seed": episode.seed,
                    "budget": b,
                    "failure": episode.failure,
                }
                for b in budgets
            ]

        rows = pd.DataFrame(episode.rows)
        init_scores = np.array(
            [self.handle.scores[self.handle.candidate_ids.index(v)] for v in episode.init_ids]
        )
        init_best = float(init_scores.max())
        query_scores = rows["score"].to_numpy(dtype=float)
        query_sites = rows["site"].to_numpy() if "site" in rows else np.array([])

        out = []
        for b in budgets:
            if b > len(query_scores):
                continue
            seen = np.concatenate([init_scores, query_scores[:b]])
            best = float(seen.max())
            best_pct = self.percentile(best)
            traj = np.maximum.accumulate(np.concatenate([[init_best], query_scores[:b]]))
            auc = float(np.mean([self.percentile(v) for v in traj[1:]]))
            auc_depth = float(np.mean([self.tail_depth(v) for v in traj[1:]]))
            n_top = int(np.sum(seen >= self._top_threshold))
            denom = max(self._pool_max - self._pool_median, 1e-12)
            tail_counts = {
                f: int(np.sum(seen >= thr)) for f, thr in self._thresholds.items()
            }
            # Average the best few variants so one noisy measurement has less
            # influence on the co-primary endpoint.
            k = int(min(TOP_K_ROBUST, seen.size))
            top_k = np.sort(seen)[::-1][:k]
            top_k_depth = float(np.mean([self.tail_depth(v) for v in top_k]))
            # Top-K recall, as used by the existing ProteinGym AL work: what
            # share of the attainable top-decile hits were actually acquired.
            k10 = max(int(round(0.10 * self._pool_size)), 1)
            recall_top10 = tail_counts[0.10] / float(min(n_init + b, k10))
            row = {
                "assay_id": episode.assay_id,
                "uniprot_id": episode.uniprot_id,
                "split": episode.split,
                "policy": episode.policy,
                "seed": episode.seed,
                "budget": b,
                "pool_size": self.pool_size,
                "n_measured": int(n_init + b),
                "best_score": best,
                "best_percentile": best_pct,
                "best_rank": self.rank_from_top(best),
                "tail_depth": self.tail_depth(best),
                "top_k_tail_depth": top_k_depth,
                "top_k_used": k,
                "recall_top10pct": recall_top10,
                "n_top_10pct_found": tail_counts[0.10],
                "init_best_score": init_best,
                "init_best_percentile": self.percentile(init_best),
                "init_tail_depth": self.tail_depth(init_best),
                "regret_raw": float(self._pool_max - best),
                "regret_normalised": float((self._pool_max - best) / denom),
                "regret_percentile": float(100.0 - best_pct),
                "auc_best_percentile": auc,
                "auc_tail_depth": auc_depth,
                "hit_top_fraction": int(n_top > 0),
                "n_top_found": n_top,
                "hit_top_5pct": int(tail_counts[0.05] > 0),
                "n_top_5pct_found": tail_counts[0.05],
                "hit_top_1pct": int(tail_counts[0.01] > 0),
                "n_top_1pct_found": tail_counts[0.01],
                "hit_top_02pct": int(tail_counts[0.002] > 0),
                "n_top_02pct_found": tail_counts[0.002],
                "found_pool_max": int(best >= self._pool_max),
                "distinct_sites": int(len(set(query_sites[:b].tolist()))) if query_sites.size else -1,
                "random_reference_percentile": expected_random_best_percentile(
                    n_init + b, self.pool_size
                ),
                "random_reference_tail_depth": expected_random_tail_depth(
                    n_init + b, self.pool_size
                ),
                "wall_seconds": float(episode.wall_seconds),
                "peak_rss_mb": float(episode.peak_rss_mb),
                "failure": None,
            }
            out.append(row)
        return out

    def calibration_rows(self, episode) -> list[dict]:
        """One-step-ahead predictive calibration along a trajectory.

        For policies that report a predictive mean and scale, compare the
        prediction made *before* the measurement with the measurement itself.
        This is the only way to say whether the model's intervals mean anything;
        a conjugate posterior is exact under its own assumptions and that is not
        the same as being empirically calibrated.
        """
        if episode.failure is not None or not episode.rows:
            return []
        rows = pd.DataFrame(episode.rows)
        if "pred_mean" not in rows or "pred_sd" not in rows:
            return []
        sub = rows.dropna(subset=["pred_mean", "pred_sd"])
        if sub.empty:
            return []
        z = (sub["score"].to_numpy(float) - sub["pred_mean"].to_numpy(float)) / np.maximum(
            sub["pred_sd"].to_numpy(float), 1e-12
        )
        return [
            {
                "assay_id": episode.assay_id,
                "uniprot_id": episode.uniprot_id,
                "split": episode.split,
                "policy": episode.policy,
                "seed": episode.seed,
                "n_pred": int(z.size),
                "mean_z": float(np.mean(z)),
                "rmse_z": float(np.sqrt(np.mean(z**2))),
                "coverage_90": float(np.mean(np.abs(z) <= 1.645)),
                "coverage_50": float(np.mean(np.abs(z) <= 0.674)),
            }
        ]


# ---------------------------------------------------------------- aggregation --
def collapse_seeds(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds within each (assay, policy, budget).

    Seeds are repeated runs of one algorithm on one landscape, so they are
    averaged away before any cross-protein statement is made.
    """
    keys = ["split", "uniprot_id", "assay_id", "policy", "budget"]
    numeric = [
        "n_measured",
        "best_score",
        "best_percentile",
        "best_rank",
        "tail_depth",
        "top_k_tail_depth",
        "recall_top10pct",
        "n_top_10pct_found",
        "init_best_percentile",
        "init_tail_depth",
        "regret_raw",
        "regret_normalised",
        "regret_percentile",
        "auc_best_percentile",
        "auc_tail_depth",
        "hit_top_fraction",
        "n_top_found",
        "hit_top_5pct",
        "n_top_5pct_found",
        "hit_top_1pct",
        "n_top_1pct_found",
        "hit_top_02pct",
        "n_top_02pct_found",
        "found_pool_max",
        "distinct_sites",
        "random_reference_percentile",
        "random_reference_tail_depth",
        "wall_seconds",
        "pool_size",
    ]
    present = [c for c in numeric if c in scores.columns]
    agg = scores.groupby(keys, dropna=False)[present].mean().reset_index()
    agg["n_seeds"] = (
        scores.groupby(keys, dropna=False)["seed"].nunique().reset_index(drop=True).to_numpy()
    )
    return agg


def paired_differences(
    per_assay: pd.DataFrame, candidate: str, metric: str = "best_percentile"
) -> pd.DataFrame:
    """Per-protein paired differences of ``candidate`` against every other policy."""
    rows = []
    for (split, budget), block in per_assay.groupby(["split", "budget"]):
        wide = block.pivot_table(
            index=["uniprot_id", "assay_id"], columns="policy", values=metric
        )
        if candidate not in wide.columns:
            continue
        for other in wide.columns:
            if other == candidate:
                continue
            diff = (wide[candidate] - wide[other]).dropna()
            if diff.empty:
                continue
            boot = _bootstrap_mean(diff.to_numpy(), n_boot=10000, seed=12345)
            rows.append(
                {
                    "split": split,
                    "budget": budget,
                    "metric": metric,
                    "candidate": candidate,
                    "comparator": other,
                    "n_proteins": int(diff.size),
                    "mean_diff": float(diff.mean()),
                    "median_diff": float(diff.median()),
                    "min_diff": float(diff.min()),
                    "max_diff": float(diff.max()),
                    "n_wins": int((diff > 0).sum()),
                    "n_losses": int((diff < 0).sum()),
                    "n_ties": int((diff == 0).sum()),
                    "boot_lo95": boot[0],
                    "boot_hi95": boot[1],
                    "sign_test_p": _sign_test_p(diff.to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_mean(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap over the *protein* axis.

    With a handful of independent proteins this interval is wide and should be
    read as such; it is reported instead of a p-value dressed up as precision.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def _sign_test_p(diff: np.ndarray) -> float:
    """Two-sided exact sign test; ties dropped. Reported for transparency only."""
    from scipy.stats import binomtest

    d = diff[diff != 0]
    if d.size == 0:
        return float("nan")
    wins = int((d > 0).sum())
    return float(binomtest(wins, d.size, 0.5, alternative="two-sided").pvalue)


def hindsight_best_fixed(per_assay: pd.DataFrame, arms: list[str], metric: str = "best_percentile"):
    """Per-protein maximum over a set of fixed-representation arms.

    This is an *evaluation-only* reference: it asks what an analyst would have
    achieved by committing to the single best representation for each protein
    with hindsight.  No policy can realise it, and it is never used to select or
    tune anything.  It exists to bound how much an adaptive rule could possibly
    gain.
    """
    rows = []
    for (split, budget), block in per_assay.groupby(["split", "budget"]):
        wide = block.pivot_table(
            index=["uniprot_id", "assay_id"], columns="policy", values=metric
        )
        present = [a for a in arms if a in wide.columns]
        if not present:
            continue
        best = wide[present].max(axis=1)
        for (uni, assay), val in best.items():
            rows.append(
                {
                    "split": split,
                    "budget": budget,
                    "uniprot_id": uni,
                    "assay_id": assay,
                    "policy": "hindsight_best_fixed",
                    "metric": metric,
                    metric: float(val),
                    "arms": "|".join(present),
                }
            )
    return pd.DataFrame(rows)
