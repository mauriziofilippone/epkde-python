"""
BayesKDE
========
Approximate Bayesian bandwidth selection for multivariate kernel density
estimation via Expectation Propagation.

Reference
---------
Filippone, M. & Sanguinetti, G. (2011). Approximate inference of the
bandwidth in multivariate kernel density estimation.
Computational Statistics & Data Analysis, 55(12), 3104-3122.
https://doi.org/10.1016/j.csda.2011.05.023

Quickstart
----------
>>> import numpy as np
>>> from bayeskde import ep_kde_isotropic, kde_predict, model_evidence
>>> rng = np.random.default_rng(0)
>>> x = rng.standard_normal((200, 2))
>>> fit = ep_kde_isotropic(x, prior_shape=1.0, prior_rate=1.0)
>>> print(fit.post_mean_precision)   # posterior mean precision (bandwidth^{-2})
>>> print(model_evidence(fit))       # log model evidence
"""

from .isotropic import ep_kde_isotropic, ep_kde_online, IsotropicEPResult
from .diagonal  import ep_kde_diagonal, DiagonalEPResult
from .full       import ep_kde_full, FullEPResult
from .predict    import kde_predict, model_evidence

__all__ = [
    # Main EP functions
    "ep_kde_isotropic",
    "ep_kde_diagonal",
    "ep_kde_full",
    "ep_kde_online",
    # Prediction and model comparison
    "kde_predict",
    "model_evidence",
    # Result types
    "IsotropicEPResult",
    "DiagonalEPResult",
    "FullEPResult",
]

__version__ = "0.1.0"
__author__  = "Maurizio Filippone, Guido Sanguinetti"
