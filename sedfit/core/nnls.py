"""
nnls.py

Non-Negative Template Amplitudes
---------------------------------------------------------

One weighted NNLS solve against a design matrix, with eazy's internal
per-template renormalization applied for conditioning and divided back out.

Shared by every backend that fits a non-negative combination of templates. The
solve is indifferent to how a design row was built -- a filter integral or a
resampled spectral pixel -- so it lives here rather than under either backend.

Requirements:
    numpy, scipy
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear, nnls


def nnls_fit(design: np.ndarray, data: np.ndarray, var: np.ndarray,
             ok: np.ndarray, *,
             bounds: tuple[np.ndarray, np.ndarray] | None = None
             ) -> tuple[float, np.ndarray, np.ndarray]:
    """One bounded least-squares solve, non-negative unless told otherwise.

    Applies eazy's internal per-template renormalization
    (RENORM_TEMPLATES=y) for conditioning and divides it back out, so the
    returned coefficients are raw template amplitudes.

    `bounds` is None -- every amplitude non-negative, solved by
    `scipy.optimize.nnls` -- or a (lower, upper) pair of arrays, one entry
    per row of `design`, solved by `lsq_linear`'s bounded variable least
    squares. **BVLS is the same algorithm generalized**: Lawson-Hanson NNLS
    is its special case with every lower bound at 0 and every upper at
    infinity. Nothing dispatches to it unless a caller passes bounds.

    `trf`, the other method `lsq_linear` offers, is NOT interchangeable here:
    it never drives a variable exactly onto a bound, so there is no exact
    active set, and the conditional covariance in
    `LinearFit.amplitude_errors` has nothing to condition on.

    The bounds are scaled by the renormalization before they are handed
    over. The solver works on `design / anorm` and therefore solves for
    `a * anorm`, so a bound on the raw amplitude is a bound on `a * anorm`
    for the solver. Every `anorm` is positive, so the scaling never reverses
    an inequality, and it leaves 0 and +-inf where they were -- which is why
    the all-non-negative case is the same problem either way.

    Parameters
    ----------
    design : np.ndarray
        (NTEMP, N) template rows on the data's own sampling.
    data : np.ndarray
        (N,) observed values.
    var : np.ndarray
        (N,) variances.
    ok : np.ndarray
        (N,) boolean mask of the elements to fit.
    bounds : tuple of np.ndarray or None
        (lower, upper) on the raw amplitudes, one entry per template. None
        means non-negative and takes the unbounded-above NNLS path.
        [default: None]

    Returns
    -------
    chi2 : float
        Sum over the fitted elements.
    coeffs : np.ndarray
        (NTEMP,) raw template amplitudes, renormalization removed.
    model : np.ndarray
        (N,) model over all elements, fitted or not.
    """
    rms = np.sqrt(var)
    anorm = np.linalg.norm((design / rms)[:, ok], axis=1)
    ok_temp = anorm > 0
    anorm[~ok_temp] = 1.0
    normed = design / anorm[:, None]
    coeffs = np.zeros(design.shape[0])
    if bounds is not None:
        lower, upper = (np.asarray(b, float) for b in bounds)
        if lower.shape != (design.shape[0],) or upper.shape != lower.shape:
            raise ValueError(
                f"bounds must be two arrays of length {design.shape[0]}, got "
                f"{lower.shape} and {upper.shape}")
        if np.any(lower > upper):
            raise ValueError("every lower bound must not exceed its upper")
    if ok_temp.any():
        weighted = (normed / rms).T[ok, :]
        if bounds is None:
            solution, _ = nnls(weighted[:, ok_temp], (data / rms)[ok])
        else:
            solution = lsq_linear(
                weighted[:, ok_temp], (data / rms)[ok],
                bounds=(lower[ok_temp] * anorm[ok_temp],
                        upper[ok_temp] * anorm[ok_temp]),
                method="bvls").x
        coeffs[ok_temp] = solution
    model = coeffs @ normed
    chi2 = float((((data - model) ** 2 / var)[ok]).sum())
    return chi2, coeffs / anorm, model
