"""Bit-level regression guard on `fit_spectrum`.

Every other linear test is a tolerance check: `abs=2e-5` on redshift is 3 km/s
at z = 0.27, and a change that size passes green while moving a survey's
answers. This module pins the engine to the bit instead, on fixtures that
between them exercise both convolution branches, the gas columns, the
Chebyshev fixed point, the sigma clip and the Hessian.

TWO TIERS, AND THE SPLIT IS A PROPERTY OF THE ARITHMETIC. The SEARCH outputs
-- redshift, sigma_kms, dof, n_clipped, sigma_pinned, i.e. where the grid and
the Nelder-Mead polish land -- are bit-stable across numpy and scipy patch
releases, and BIT_EXACT holds them exactly. Everything DERIVED from chi2
carries ulp propagation instead: ULP_RTOL holds those two to three orders
above that noise and about ten orders below the `atol=5e-3` an ordinary
amplitude test allows.

The two Hessian errors belong in the second tier and that is not obvious:
`_hessian_errors` takes second differences of chi2 and divides by dz^2 = 4e-10,
which amplifies chi2's last-bit noise by nine orders before it reaches the
reported error. A decimal comparison printed to six significant figures reads
them as identical, so the tier has to be decided on the relative residual.

WHEN IT FAILS. A BIT_EXACT field moving means `fitting.py`, `basis.py`,
`gas.py`, `lsf.py` or `core/nnls.py` changed -- the stack does not move these.
A ULP_RTOL field moving by more than its tolerance means the same. Check
`GOLDEN_STACK` only if a major numpy or scipy version has landed, since
`scipy.optimize.nnls` and `scipy.ndimage.gaussian_filter1d` are free to change
across those; re-mint with `tools/mint_linear_golden.py` and record the new
versions.
"""
from __future__ import annotations

import numpy as np
import pytest

from sedfit.backends.linear import TemplateBasis, fit_spectrum
from sedfit.backends.linear.gas import GasBasis
from sedfit.backends.linear.lsf import LineSpread, Resolution
from sedfit.core.nnls import nnls_fit

# The stack the constants below were minted against.
GOLDEN_STACK = {"numpy": "2.0.2", "scipy": "1.16.3"}

SEED = 20260830
DV_KMS = 15.0
WAVE_RANGE = (3600.0, 7400.0)
NORMALIZE = (3750.0, 7350.0)
TRUTH_Z, TRUTH_SIGMA = 0.2690, 250.0
WEIGHTS = (0.5, 0.0, 0.3, 0.2)
LINES = {"Hbeta": 4862.683, "[OIII]4959": 4960.295, "[OIII]5007": 5008.240,
         "Halpha": 6564.608}
LOCKED = ({"name": "[OIII]", "lines": ("[OIII]4959", "[OIII]5007"),
           "ratios": (1.0, 2.98)},)


def _templates(directory) -> list:
    """Four templates with distinguishable absorption, written to disk."""
    wave = np.arange(3400.0, 7600.0, 0.9)
    paths = []
    for k in range(4):
        flux = np.ones_like(wave) * (1.0 + 0.1 * k)
        for center in (4200.0 + 300.0 * k, 5100.0 + 200.0 * k, 6400.0):
            flux -= (0.3 + 0.05 * k) * np.exp(
                -0.5 * ((wave - center) / 6.0) ** 2)
        path = directory / f"ssp_test_t{k:02d}.dat"
        np.savetxt(path, np.c_[wave, flux], fmt="%14.4f %.6e")
        paths.append(path)
    return paths


def _basis(directory) -> TemplateBasis:
    return TemplateBasis(_templates(directory), wave_range=WAVE_RANGE,
                         dv_kms=DV_KMS, normalize_range=NORMALIZE)


def build_case(name: str, directory):
    """One fully specified fit: the arrays in, the keyword arguments with it.

    All cases carry gas columns, a multiplicative transmission curve, the
    sigma clip and the Hessian errors. They differ in the LSF:
    'gas_clip_errors' has none, so the broadening is the cached rest-frame
    convolution alone; 'per_pixel_lsf' has a constant-FWHM instrument curve
    against a constant-R library, whose quadrature difference varies across
    the band and takes the observed-frame `smear` path instead.

    'additive_continuum' is the same data as 'gas_clip_errors' through the
    other continuum model, so a diff between their goldens is the model and
    nothing else. It pins the +T/-T ray construction, which has no analog
    on the multiplicative path and would otherwise be guarded by tolerance
    tests alone.
    """
    basis = _basis(directory)
    gas = GasBasis(LINES, sigma_kms=90.0, ratio_locked=LOCKED)
    wave = np.arange(4800.0, 9300.0, 1.25)

    rows = basis.design(wave, TRUTH_Z, TRUTH_SIGMA)
    flux = np.asarray(WEIGHTS) @ rows
    flux = flux + 0.08 * flux.mean() * gas.design(wave, TRUTH_Z).sum(axis=0) \
        / max(gas.design(wave, TRUTH_Z).max(), 1e-300)
    transmission = 1.0 - 0.25 * np.exp(-0.5 * ((wave - 7600.0) / 40.0) ** 2)
    flux = flux * transmission

    rng = np.random.default_rng(SEED)
    error = np.full_like(flux, flux.mean() * 4e-3)
    flux = flux + rng.normal(0.0, 1.0, flux.size) * error
    # Two hard outliers, so the clip has something to remove and its refit
    # enters the golden.
    flux[[300, 1200]] += 40.0 * error[[300, 1200]]

    lsf = None
    if name == "additive_continuum":
        pass
    elif name == "per_pixel_lsf":
        lsf = LineSpread(
            wave,
            Resolution(unit="fwhm_A", constant=2.5),
            Resolution(unit="R", constant=3000.0),
            on_undersampled="ignore")

    return dict(
        wave_vac=wave, flux=flux, error=error,
        fitted=np.ones_like(flux, bool), basis=basis,
        redshift_grid=np.arange(0.264, 0.2741, 4e-4),
        sigma_grid=np.arange(150.0, 401.0, 50.0),
        poly_order=8, poly_domain=(4750.0, 9350.2),
        transmission=transmission, n_poly_iter=4, clip_sigma=4.0,
        errors=True, gas=gas, lsf=lsf,
        sigma_bounds=(150.0, 400.0),
        continuum_model=("additive" if name == "additive_continuum"
                         else "multiplicative"))


def run_case(name: str, directory):
    """The fit a golden was minted from, and the one the test re-runs."""
    case = build_case(name, directory)
    data = (case.pop("wave_vac"), case.pop("flux"), case.pop("error"),
            case.pop("fitted"), case.pop("basis"))
    return fit_spectrum(*data, **case)


# Minted by tools/mint_linear_golden.py. Every value is an exact float64 bit
# pattern; none of it is a tolerance.
GOLDEN = {
    "additive_continuum": {
        "redshift": '0x1.13757be791043p-2',
        "sigma_kms": '0x1.f28d000d73e42p+7',
        "redshift_error": '0x1.995498ae131e2p-18',
        "sigma_error": '0x1.4055744823fc1p+1',
        "dof": 3579,
        "n_clipped": 3,
        "sigma_pinned": False,
        "n_fitted": 3597,
        "chi2": '0x1.b8124a77dec3bp+11',
        "amplitudes": ['0x1.fde093cb43115p-2', '0x1.cd7a4be633ec4p-10', '0x1.30bfe6411095dp-2', '0x1.9b71b980776e2p-3', '0x1.8b02017591b8ep-2', '0x1.805fd329235e4p-2', '0x1.8542eb1bd7f86p-2'],
        "chebyshev": ['0x1.cc0e5d160baf8p-10', '0x1.5cb9afbfa51f6p-14', '-0x1.edb58b8f4f3a1p-14', '0x1.2563f2db95263p-14', '-0x1.239ca9bda440fp-12', '0x1.3b771b571b62dp-16', '-0x1.184d0a53a7a41p-14', '-0x1.a9b23b7cd6ed1p-15', '-0x1.27c33cd479b76p-13'],
        "model_sum": '0x1.bf978a469063ap+11',
    },
    "gas_clip_errors": {
        "redshift": '0x1.137579d122ac9p-2',
        "sigma_kms": '0x1.f3f9963a36b40p+7',
        "redshift_error": '0x1.9958151ab5ed0p-18',
        "sigma_error": '0x1.2ee5a65913d5ap+1',
        "dof": 3579,
        "n_clipped": 3,
        "sigma_pinned": False,
        "n_fitted": 3597,
        "chi2": '0x1.b82bb056c957ap+11',
        "amplitudes": ['0x1.fe5b43ec2a018p-2', '0x1.1a8bd2c2c6640p-9', '0x1.314d8875e15a3p-2', '0x1.9c54cc901df58p-3', '0x1.8b0d638cc4d5ep-2', '0x1.80544d3f22172p-2', '0x1.85381d42d8fbbp-2'],
        "chebyshev": ['0x1.fff52f9d6bdf4p-1', '0x1.3c865c60917d9p-14', '-0x1.2a6d37cb35724p-13', '0x1.b9d6acf4e699dp-15', '-0x1.2303853f54cddp-12', '0x1.9e679d778d11dp-16', '-0x1.3ae1ecbb04d66p-14', '-0x1.321b9becbf745p-14', '-0x1.3d6c811220088p-13'],
        "model_sum": '0x1.bf9752c632ea6p+11',
    },
    "per_pixel_lsf": {
        "redshift": '0x1.137572416ad73p-2',
        "sigma_kms": '0x1.f3313d583a690p+7',
        "redshift_error": '0x1.a34de0c9e790bp-18',
        "sigma_error": '0x1.2ea6ef1d67c40p+1',
        "dof": 3579,
        "n_clipped": 3,
        "sigma_pinned": False,
        "n_fitted": 3597,
        "chi2": '0x1.bb7236464a114p+11',
        "amplitudes": ['0x1.feefddbbe78c5p-2', '0x1.08f7f88c72cfep-9', '0x1.312ed25a1be9bp-2', '0x1.9ba7718d74253p-3', '0x1.a50e5ce57fbfap-2', '0x1.99bc10baf6d04p-2', '0x1.95c9260516ee3p-2'],
        "chebyshev": ['0x1.fff64fcf66225p-1', '0x1.2e759d120f58fp-14', '-0x1.fb27f0981b9d5p-14', '0x1.5f127f95125cdp-15', '-0x1.1c82488118242p-12', '0x1.25a07ac44ccf8p-15', '-0x1.57e1f4c30af04p-14', '-0x1.7829097b1e6b9p-14', '-0x1.153bcb0ea9437p-13'],
        "model_sum": '0x1.bf97548bca59dp+11',
    },
}


# Reported quantities, held to the bit: the stack does not move these.
BIT_EXACT = ("redshift", "sigma_kms", "dof", "n_clipped", "sigma_pinned",
             "n_fitted")
# Everything derived from chi2, held just above its ulp propagation.
ULP_RTOL = {"chi2": 1e-12, "amplitudes": 1e-10, "chebyshev": 1e-10,
            "model_sum": 1e-10, "redshift_error": 1e-10,
            "sigma_error": 1e-10}


def measure(fit) -> dict:
    """The golden's fields for one fit, hex so nothing rounds on the way out."""
    def bits(value):
        return None if value is None else float(value).hex()
    return {
        "redshift": bits(fit.redshift), "sigma_kms": bits(fit.sigma_kms),
        "redshift_error": bits(fit.redshift_error),
        "sigma_error": bits(fit.sigma_error),
        "dof": fit.dof, "n_clipped": fit.n_clipped,
        "sigma_pinned": fit.sigma_pinned,
        "n_fitted": int(np.asarray(fit.fitted, bool).sum()),
        "chi2": bits(fit.chi2),
        "amplitudes": [float(a).hex() for a in fit.amplitudes],
        "chebyshev": [float(c).hex() for c in fit.chebyshev_coefficients],
        "model_sum": bits(float(np.sum(fit.model))),
    }


def _decode(value):
    if isinstance(value, list):
        return np.array([float.fromhex(v) for v in value])
    return float.fromhex(value)


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_fit_spectrum_reproduces_its_golden(name, tmp_path) -> None:
    """The engine reproduces its minted numbers, and says what moved if not."""
    expected = GOLDEN[name]
    if not expected:
        pytest.skip(f"{name}: golden not minted")
    got = measure(run_case(name, tmp_path))

    moved = [k for k in BIT_EXACT if got[k] != expected[k]]
    assert not moved, (
        f"{name}: {moved} moved from the minted golden. These are bit-stable "
        f"across the numeric stack, so this is a change in fitting.py, "
        f"basis.py, gas.py, lsf.py or core/nnls.py -- not a library upgrade. "
        + " ".join(f"{k}: {_decode(expected[k]) if isinstance(expected[k], str) else expected[k]!r}"
                   f" -> {_decode(got[k]) if isinstance(got[k], str) else got[k]!r}"
                   for k in moved))

    for field, rtol in ULP_RTOL.items():
        want, have = _decode(expected[field]), _decode(got[field])
        worst = float(np.max(np.abs(have - want)
                             / np.maximum(np.abs(want), 1e-300)))
        assert worst <= rtol, (
            f"{name}: {field} moved by {worst:.2e} relative, over its {rtol:.0e} "
            f"tolerance. That tolerance sits two to three orders above the ulp "
            f"propagation measured across numpy/scipy releases, so this is a "
            f"code change rather than a stack change. Minted against "
            f"{GOLDEN_STACK}.")


# ----------------------------------------------------------------------
# The bounded solver beside NNLS: at non-negative bounds they are one
# algorithm, and the renormalization a bound has to survive.
# ----------------------------------------------------------------------

BVLS_RTOL = 1e-9


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_bvls_reproduces_nnls_on_the_golden_matrices(name, tmp_path) -> None:
    """At non-negative bounds the two solvers must be the same solver.

    Lawson-Hanson NNLS is bounded variable least squares with every lower
    bound at 0 and every upper at infinity, and the identity has to hold on
    the matrices a real fit solves rather than on a synthetic benchmark.

    The matrix here is `fit.design * fit.poly`, which is exactly what the
    final `nnls_fit` call inside `fit_at` is handed, so this exercises the
    real conditioning: correlated templates, gas columns on a handful of
    pixels each, a transmission trough and a clipped mask.
    """
    case = build_case(name, tmp_path)
    data = (case.pop("wave_vac"), case.pop("flux"), case.pop("error"),
            case.pop("fitted"), case.pop("basis"))
    wave, flux, error = data[0], data[1], data[2]
    fit = fit_spectrum(*data, **case)

    design = fit.design * fit.poly
    var = np.asarray(error, float) ** 2
    plain = nnls_fit(design, flux, var, fit.fitted)
    lower = np.zeros(design.shape[0])
    upper = np.full(design.shape[0], np.inf)
    bounded = nnls_fit(design, flux, var, fit.fitted, bounds=(lower, upper))

    scale = np.abs(plain[1]).max()
    assert np.abs(bounded[1] - plain[1]).max() / scale < BVLS_RTOL
    assert bounded[0] == pytest.approx(plain[0], rel=BVLS_RTOL)
    # The active set is the object the conditional covariance conditions on,
    # so it has to agree exactly, not nearly.
    assert np.array_equal(bounded[1] > 0, plain[1] > 0)


def test_bounds_are_scaled_by_the_renormalization() -> None:
    """A bound constrains the RAW amplitude, not the renormalized one.

    `nnls_fit` divides each row by its own weighted norm for conditioning,
    so the solver's variable is `amplitude * anorm`. A bound handed straight
    through would constrain that product instead, which is a different and
    silently wrong constraint whenever anorm is not 1.
    """
    rng = np.random.default_rng(4)
    design = np.abs(rng.normal(size=(3, 400))) * np.array([[1.0], [50.0],
                                                           [0.02]])
    truth = np.array([2.0, 0.5, 7.0])
    data = truth @ design
    var = np.full(400, 0.01)
    ok = np.ones(400, bool)

    lower = np.zeros(3)
    upper = np.full(3, np.inf)
    upper[1] = 0.2                      # a raw-amplitude ceiling below truth
    amps = nnls_fit(design, data, var, ok, bounds=(lower, upper))[1]
    assert amps[1] <= 0.2 + 1e-9, "the ceiling must hold in RAW units"
    assert amps[1] == pytest.approx(0.2, rel=1e-6), "and must bind"


def test_bounds_are_validated() -> None:
    design = np.ones((2, 10))
    data, var, ok = np.ones(10), np.ones(10), np.ones(10, bool)
    with pytest.raises(ValueError, match="two arrays of length 2"):
        nnls_fit(design, data, var, ok,
                 bounds=(np.zeros(3), np.full(3, np.inf)))
    with pytest.raises(ValueError, match="must not exceed its upper"):
        nnls_fit(design, data, var, ok,
                 bounds=(np.ones(2), np.zeros(2)))
