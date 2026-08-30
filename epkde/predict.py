"""
bayeskde.predict
~~~~~~~~~~~~~~~~
KDE density evaluation and model-comparison utilities.
"""

import numpy as np
from ._utils import sq_dist_cross, as_data_matrix, log_sum_exp


def kde_predict(x_test, x_train, precision_matrix, log_scale: bool = False):
    """Evaluate the Bayesian KDE at test points.

    Computes the kernel density estimate

    .. math::
        \\hat{p}(\\mathbf{x}) = \\frac{1}{n} \\sum_{j=1}^n
        \\mathcal{N}(\\mathbf{x}\\,;\\,\\mathbf{x}_j,\\,\\Lambda^{-1})

    at each row of *x_test*, where Lambda is the supplied precision matrix.

    Parameters
    ----------
    x_test : array-like, shape (m,) or (m, d)
        Test locations at which to evaluate the density.
    x_train : array-like, shape (n,) or (n, d)
        Training data that defines the KDE centres.
    precision_matrix : array-like, shape (d, d) or scalar
        Kernel precision matrix Lambda.

        * Isotropic fit  : ``fit.post_mean_precision * np.eye(d)``
        * Diagonal fit   : ``np.diag(fit.post_mean_precision)``
        * Full fit       : ``fit.post_mean``

    log_scale : bool
        If True return log-densities.  Default False.

    Returns
    -------
    ndarray, shape (m,)
        (Log-)density values at *x_test*.

    Examples
    --------
    >>> import numpy as np
    >>> from bayeskde import ep_kde_isotropic, kde_predict
    >>> rng = np.random.default_rng(0)
    >>> x_train = rng.standard_normal((100, 2))
    >>> fit = ep_kde_isotropic(x_train, prior_shape=1.0, prior_rate=1.0)
    >>> Lambda = fit.post_mean_precision * np.eye(2)
    >>> p = kde_predict(rng.standard_normal((5, 2)), x_train, Lambda)
    >>> print(p)
    """
    x_test  = as_data_matrix(x_test)
    x_train = as_data_matrix(x_train)
    n, d    = x_train.shape
    m       = x_test.shape[0]

    Lambda = np.atleast_2d(np.asarray(precision_matrix, dtype=float))
    if Lambda.shape == (1, 1):
        Lambda = Lambda[0, 0] * np.eye(d)
    if Lambda.shape != (d, d):
        raise ValueError(
            f"precision_matrix must be ({d}, {d}), got {Lambda.shape}."
        )

    # Log normalization constant of N(0, Lambda^{-1}):
    #   0.5 * (log|Lambda| - d * log(2*pi))
    sign, log_det = np.linalg.slogdet(Lambda)
    log_kernel_norm = 0.5 * (log_det - d * np.log(2 * np.pi))

    # Cholesky factor for efficient Mahalanobis distances:
    #   ||x_i - x_j||^2_Lambda = ||L'(x_i - x_j)||^2
    #   where L = chol(Lambda)
    L = np.linalg.cholesky(Lambda)   # Lambda = L @ L.T

    # Squared Mahalanobis distances (m x n)
    sq_maha = sq_dist_cross(x_test @ L, x_train @ L)

    # log p(x_test[i]) = log(1/n) + logsumexp_j(log_kernel_norm - sq_maha[i,j]/2)
    log_contribs = log_kernel_norm - sq_maha / 2   # (m, n)
    log_density  = np.array([log_sum_exp(row) for row in log_contribs]) - np.log(n)

    return log_density if log_scale else np.exp(log_density)


def model_evidence(fit) -> float:
    """Return the approximate log model evidence from an EP fit.

    A convenience wrapper around the ``log_evidence`` attribute common to all
    EP result objects.  Use the difference between two log evidences as a
    log Bayes factor for model comparison.

    Parameters
    ----------
    fit : IsotropicEPResult | DiagonalEPResult | FullEPResult
        Any result object returned by an ``ep_kde_*`` function.

    Returns
    -------
    float
        Approximate log model evidence.

    Examples
    --------
    >>> import numpy as np
    >>> from bayeskde import ep_kde_isotropic, ep_kde_full, model_evidence
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal((80, 2))
    >>> fit_iso  = ep_kde_isotropic(x, prior_shape=1.0, prior_rate=1.0)
    >>> fit_full = ep_kde_full(x)
    >>> log_bf = model_evidence(fit_full) - model_evidence(fit_iso)
    >>> print(f"Log Bayes factor (full vs. iso): {log_bf:.2f}")
    """
    if not hasattr(fit, "log_evidence"):
        raise AttributeError(
            "The supplied object has no 'log_evidence' attribute. "
            "Pass a result from ep_kde_isotropic, ep_kde_diagonal, or ep_kde_full."
        )
    return float(fit.log_evidence)
