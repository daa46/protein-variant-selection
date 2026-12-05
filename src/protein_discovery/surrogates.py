"""Conjugate Bayesian linear surrogates and Student-t acquisition scores.

The model has a closed-form posterior predictive distribution and efficient
leave-one-out scores for repeated decisions over a measured candidate panel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.special import gammaln, logsumexp, stdtr


def student_t_logpdf(z: np.ndarray, df: float) -> np.ndarray:
    """Standard Student-t log density, evaluated directly.

    Equivalent to ``scipy.stats.t.logpdf`` (verified in the tests) but without
    the distribution-object overhead, which matters because this is called on
    every candidate at every acquisition step.
    """
    z = np.asarray(z, dtype=float)
    half = 0.5 * df
    norm = gammaln(half + 0.5) - gammaln(half) - 0.5 * np.log(df * np.pi)
    return norm - (half + 0.5) * np.log1p(z * z / df)


def student_t_pdf(z: np.ndarray, df: float) -> np.ndarray:
    return np.exp(student_t_logpdf(z, df))


def student_t_cdf(z: np.ndarray, df: float) -> np.ndarray:
    """Standard Student-t CDF via the regularised incomplete beta routine."""
    return stdtr(df, np.asarray(z, dtype=float))


@dataclass(frozen=True)
class BayesLinearPosterior:
    """Posterior of a conjugate Bayesian linear model fitted on revealed data."""

    w_mean: np.ndarray       # (d,) posterior mean of the weights
    chol_A: tuple            # cho_factor of A = X'X + lambda I
    a_n: float               # posterior shape of sigma^2
    b_n: float               # posterior scale of sigma^2
    n_obs: int

    @property
    def sigma2_hat(self) -> float:
        """Posterior mean of the noise variance."""
        return float(self.b_n / (self.a_n - 1.0)) if self.a_n > 1.0 else float(self.b_n / self.a_n)

    @property
    def df(self) -> float:
        return 2.0 * self.a_n

    def _solve(self, B: np.ndarray) -> np.ndarray:
        return linalg.cho_solve(self.chol_A, B)

    def _quadratic_form(self, X: np.ndarray) -> np.ndarray:
        """Row-wise ``x' A^{-1} x`` via one triangular solve.

        ``A = L L'`` so ``x' A^{-1} x = ||L^{-1} x||^2``.  One forward solve
        instead of the two of a full Cholesky solve, and no transposed copy of
        the candidate design, which matters because this runs over the whole
        candidate pool at every acquisition step.
        """
        c, lower = self.chol_A
        V = linalg.solve_triangular(c, X.T, lower=lower, trans="N", check_finite=False)
        return np.einsum("ij,ij->j", V, V)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Posterior predictive.

        Returns ``(mean, predictive_scale, epistemic_sd, df)``.  ``epistemic_sd``
        excludes observation noise and is what uncertainty sampling targets.
        """
        mean = X @ self.w_mean
        quad = np.maximum(self._quadratic_form(X), 0.0)
        s2 = self.b_n / self.a_n
        epistemic_var = s2 * quad
        predictive_var = s2 * (1.0 + quad)
        return mean, np.sqrt(predictive_var), np.sqrt(epistemic_var), self.df

    def sample_function(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One Thompson draw of the latent function at ``X``.

        Draws ``sigma^2`` from its Inverse-Gamma posterior, then ``w`` from the
        conditional Gaussian, then evaluates ``X w``.  Observation noise is not
        added, which is the usual convention for Thompson sampling on the latent
        objective.
        """
        d = self.w_mean.shape[0]
        sigma2 = float(self.b_n / rng.gamma(shape=self.a_n, scale=1.0))
        z = rng.standard_normal(d)
        # w = w_mean + sqrt(sigma2) * A^{-1/2} z, with A^{-1} = R^{-1} R^{-T}
        c, lower = self.chol_A
        if lower:
            perturb = linalg.solve_triangular(c, z, lower=True, trans="T")
        else:
            perturb = linalg.solve_triangular(c, z, lower=False, trans="N")
        w = self.w_mean + np.sqrt(sigma2) * perturb
        return X @ w

    def loo_log_density(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact leave-one-out predictive log densities on the training set.

        Uses the Sherman-Morrison identities for the ridge hat matrix, so no
        refitting is required.
        """
        n = X.shape[0]
        if n < 2:
            return np.zeros(n)
        resid = y - X @ self.w_mean
        h = np.clip(self._quadratic_form(X), 0.0, 1.0 - 1e-9)
        one_minus_h = 1.0 - h
        # penalised residual sum of squares of the full fit
        Q = float(y @ y - self.w_mean @ (X.T @ y))
        Q = max(Q, 0.0)
        a0 = self.a_n - n / 2.0
        b0 = self.b_n - 0.5 * Q
        loo_resid = resid / one_minus_h
        Q_loo = np.maximum(Q - resid**2 / one_minus_h, 0.0)
        a_loo = a0 + (n - 1) / 2.0
        b_loo = b0 + 0.5 * Q_loo
        s2_loo = b_loo / a_loo
        scale = np.sqrt(np.maximum(s2_loo / one_minus_h, 1e-300))
        df = 2.0 * a_loo
        return student_t_logpdf(loo_resid / scale, df) - np.log(scale)


def unit_information_precision(n_features: int, scale: float = 1.0) -> float:
    """Prior precision scaled by feature dimension: ``lambda = scale * d``.

    Without this, a fixed precision means something different for every
    representation.  For standardised features ``x'x`` is about ``d``, so the
    prior predictive variance of the latent function is ``sigma^2 d / lambda``;
    holding ``lambda`` fixed therefore makes a 60-dimensional representation
    assert a far more diffuse prior over outcomes than a 1-dimensional one, and
    its posterior predictive variance explodes in the directions the data have
    not explored.  Two consequences matter here:

    * expected improvement and UCB stop exploiting and spend the budget on
      feature-space corners, which measurably costs discovery performance;
    * the trust mixture would be comparing representations partly on prior
      scale rather than on how well each explains the revealed outcomes.

    Setting ``lambda = d`` fixes the prior predictive variance at roughly
    ``sigma^2`` for every representation, which is the unit-information
    convention and makes the comparison scale-free.
    """
    if n_features < 1:
        raise ValueError("n_features must be positive")
    return float(scale) * float(n_features)


def fit_bayes_linear(
    X: np.ndarray,
    y: np.ndarray,
    *,
    prior_precision: float = 1.0,
    a0: float = 2.0,
    b0: float = 1.0,
) -> BayesLinearPosterior:
    """Fit the conjugate Bayesian linear model.

    ``X`` is expected to be already standardised (label-free, from the candidate
    pool) and ``y`` already centred on the revealed observations only.
    ``prior_precision`` is the absolute precision; callers that want the
    dimension-scaled convention pass :func:`unit_information_precision`.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    n, d = X.shape
    if y.shape[0] != n:
        raise ValueError("X and y have inconsistent lengths")
    A = X.T @ X + prior_precision * np.eye(d)
    chol = linalg.cho_factor(A, lower=True, check_finite=False)
    Xty = X.T @ y
    w = linalg.cho_solve(chol, Xty)
    Q = float(y @ y - w @ Xty)
    a_n = a0 + n / 2.0
    b_n = b0 + 0.5 * max(Q, 0.0)
    return BayesLinearPosterior(w_mean=w, chol_A=chol, a_n=a_n, b_n=b_n, n_obs=n)


# ------------------------------------------------------------- acquisitions ---
def expected_improvement_t(
    mean: np.ndarray, scale: np.ndarray, df: float, best: float
) -> np.ndarray:
    """Expected improvement under a Student-t posterior predictive.

    ``EI = (mu - f*) T_nu(z) + scale * (nu + z^2)/(nu - 1) * t_nu(z)``, with
    ``z = (mu - f*)/scale``.  Requires ``nu > 1``, which holds because the
    prior shape ``a0 >= 1`` and ``nu = 2 a_n``.
    """
    scale = np.maximum(np.asarray(scale, dtype=float), 1e-12)
    if df <= 1.0:
        raise ValueError("Student-t expected improvement requires df > 1")
    z = (mean - best) / scale
    cdf = student_t_cdf(z, df)
    pdf = student_t_pdf(z, df)
    return (mean - best) * cdf + scale * ((df + z**2) / (df - 1.0)) * pdf


def upper_confidence_bound(mean: np.ndarray, epistemic_sd: np.ndarray, beta: float) -> np.ndarray:
    return mean + beta * epistemic_sd


def t_variance(scale: np.ndarray, df: float) -> np.ndarray:
    """Variance of a Student-t with the given scale; infinite for df <= 2."""
    if df <= 2.0:
        return np.full_like(np.asarray(scale, dtype=float), np.inf)
    return np.asarray(scale, dtype=float) ** 2 * df / (df - 2.0)


# ------------------------------------------------------- trust-aware mixture --
@dataclass(frozen=True)
class TrustWeights:
    """Posterior-style weights over competing representations."""

    names: tuple[str, ...]
    weights: np.ndarray
    loo_scores: np.ndarray

    def as_dict(self) -> dict[str, float]:
        return {n: float(w) for n, w in zip(self.names, self.weights)}


class TrustMixtureSurrogate:
    """A mixture over surrogates built on different representations.

    Each component is the *same* model family fitted to the same revealed
    outcomes, differing only in which representation it is given:

    ``anchor``
        a one-dimensional model on the frozen pretrained log-likelihood-ratio
        score, i.e. "trust the pretrained prior's ordering, learn only its
        scale and sign from data";
    ``plm``
        a model on the full pretrained representation;
    ``cheap``
        a model on physicochemical/identity features with no pretrained input.

    Weights come from tempered leave-one-out pseudo-BMA on the revealed
    observations only.  This is the quantity intended to separate "the
    surrogate is uncertain" from "the pretrained prior is misspecified for this
    assay": a prior that keeps mispredicting held-out revealed points loses
    weight regardless of how confident it is.
    """

    def __init__(
        self,
        names: tuple[str, ...],
        *,
        prior_precision: float = 1.0,
        a0: float = 2.0,
        b0: float = 1.0,
        temperature: float = 0.5,
        min_weight: float = 0.02,
    ) -> None:
        if not names:
            raise ValueError("at least one component required")
        self.names = tuple(names)
        self.prior_precision = prior_precision
        self.a0 = a0
        self.b0 = b0
        self.temperature = temperature
        self.min_weight = min_weight
        self._posteriors: dict[str, BayesLinearPosterior] = {}
        self._trust: TrustWeights | None = None

    def fit(self, design: dict[str, np.ndarray], y: np.ndarray) -> "TrustMixtureSurrogate":
        """Fit every component to the same targets and compute trust weights."""
        loo = np.zeros(len(self.names))
        for j, name in enumerate(self.names):
            X = design[name]
            post = fit_bayes_linear(
                X,
                y,
                prior_precision=unit_information_precision(X.shape[1], self.prior_precision),
                a0=self.a0,
                b0=self.b0,
            )
            self._posteriors[name] = post
            loo[j] = float(post.loo_log_density(X, y).sum())
        log_w = self.temperature * loo
        log_w -= logsumexp(log_w)
        w = np.exp(log_w)
        if self.min_weight > 0.0 and len(w) > 1:
            w = np.maximum(w, self.min_weight)
            w /= w.sum()
        self._trust = TrustWeights(self.names, w, loo)
        return self

    @property
    def trust(self) -> TrustWeights:
        if self._trust is None:
            raise RuntimeError("surrogate not fitted")
        return self._trust

    def component(self, name: str) -> BayesLinearPosterior:
        return self._posteriors[name]

    def predict_components(
        self, design: dict[str, np.ndarray]
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
        """Per-component posterior predictive over the candidate pool.

        Computed once and passed to the acquisition and moment helpers.  Each
        call touches the whole candidate pool, so recomputing it per helper was
        the dominant cost of the adaptive policies.
        """
        return [self._posteriors[name].predict(design[name]) for name in self.names]

    def predict(
        self, design: dict[str, np.ndarray], preds: list | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Moment-matched mixture mean and standard deviation."""
        w = self.trust.weights
        preds = preds if preds is not None else self.predict_components(design)
        means_arr = np.stack([p[0] for p in preds])
        var_arr = np.stack([t_variance(p[1], p[3]) for p in preds])
        mix_mean = np.einsum("j,ji->i", w, means_arr)
        second = np.einsum("j,ji->i", w, var_arr + means_arr**2)
        mix_var = np.maximum(second - mix_mean**2, 0.0)
        return mix_mean, np.sqrt(mix_var)

    def expected_improvement(
        self, design: dict[str, np.ndarray], best: float, preds: list | None = None
    ) -> np.ndarray:
        """Exact mixture expected improvement.

        EI is a linear functional of the predictive density, so the mixture's EI
        is the weighted sum of component EIs - no moment matching needed.
        """
        preds = preds if preds is not None else self.predict_components(design)
        total = None
        for w, (mean, scale, _, df) in zip(self.trust.weights, preds):
            ei = w * expected_improvement_t(mean, scale, df, best)
            total = ei if total is None else total + ei
        return total

    def epistemic_sd(
        self, design: dict[str, np.ndarray], preds: list | None = None
    ) -> np.ndarray:
        preds = preds if preds is not None else self.predict_components(design)
        out = None
        for wj, (_, _, epi, _) in zip(self.trust.weights, preds):
            term = wj * epi**2
            out = term if out is None else out + term
        return np.sqrt(out)
