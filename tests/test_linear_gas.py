"""Emission-line columns: what the basis is, and what it changes downstream.

The lines are built analytically at observed wavelength rather than resampled
from files, so these pin the column construction itself -- unit integrated
flux, locked ratios in one column, zero outside the band -- and then the two
things gas changes about a fit: dof, and which basin a blind scan lands in.
"""
from __future__ import annotations

import numpy as np
import pytest

from sedfit.backends.linear import (
    TemplateBasis,
    coarse_step,
    fit_spectrum,
    scan_spectrum,
)
from sedfit.backends.linear.basis import C_KMS
from sedfit.backends.linear.gas import (
    GasBasis,
    packaged_line_lists,
    read_line_list,
    resolve_line_list,
)
from sedfit.core.fitconfig import LINEAR_GAS_RATIO_LOCKED
from test_linear_backend import (
    DV_KMS,
    NORMALIZE,
    WAVE_RANGE,
    _write_templates,
)

WAVE = np.arange(5500.0, 7000.0, 1.25)
TRUTH_Z, TRUTH_SIGMA, GAS_SIGMA = 0.3100, 250.0, 100.0
WEIGHTS = np.array([0.5, 0.0, 0.3, 0.2])
FLUXES = {"[OIII]": 30.0, "Hbeta": 10.0, "Hgamma": 4.0}


@pytest.fixture(scope="module")
def lines():
    return read_line_list(resolve_line_list("optical"))


@pytest.fixture(scope="module")
def gas(lines):
    return GasBasis(lines, sigma_kms=GAS_SIGMA)


@pytest.fixture(scope="module")
def basis(tmp_path_factory):
    directory = tmp_path_factory.mktemp("gas_templates")
    return TemplateBasis(_write_templates(directory), wave_range=WAVE_RANGE,
                         dv_kms=DV_KMS, normalize_range=NORMALIZE)


@pytest.fixture(scope="module")
def spectrum(basis, lines):
    """Continuum plus emission lines at the truth redshift."""
    truth = GasBasis(lines, sigma_kms=GAS_SIGMA)
    amplitudes = np.array([FLUXES.get(name, 0.0) for name in truth.names])
    flux = (WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
            + amplitudes @ truth.design(WAVE, TRUTH_Z))
    error = np.full_like(flux, flux.mean() * 0.03)
    return flux + np.random.default_rng(0).normal(0.0, error), error


# ------------------------------------
# The line list
# ------------------------------------

def test_the_packaged_list_resolves_by_bare_name() -> None:
    assert "optical" in packaged_line_lists()
    assert resolve_line_list("optical").name == "optical.txt"


def test_an_unknown_list_names_what_is_available() -> None:
    with pytest.raises(ValueError, match="packaged lists are"):
        resolve_line_list("no_such_list")


def test_the_list_is_rest_vacuum(lines) -> None:
    # Hbeta air 4861.33 -> vacuum 4862.68; a list in air would fit 83 km/s off
    assert lines["Hbeta"] == pytest.approx(4862.683, abs=0.01)
    assert lines["Halpha"] == pytest.approx(6564.608, abs=0.01)
    assert all(value > 0 for value in lines.values())


@pytest.mark.parametrize("text,message", [
    ("Hbeta 4862.683\nHbeta 4862.683\n", "listed twice"),
    ("Hbeta\n", "expected 'name wavelength'"),
    ("Hbeta -1.0\n", "wavelength"),
    ("# only a comment\n", "no lines"),
])
def test_a_malformed_list_is_refused(tmp_path, text: str, message: str) -> None:
    path = tmp_path / "bad.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_line_list(path)


# ------------------------------------
# The columns
# ------------------------------------

def test_locked_pairs_are_one_column(lines, gas) -> None:
    locked = sum(len(group["lines"]) for group in LINEAR_GAS_RATIO_LOCKED)
    assert gas.n_columns == len(lines) - locked + len(LINEAR_GAS_RATIO_LOCKED)
    assert "[OIII]" in gas.names and "[OIII]5007" not in gas.names


# Every locked ratio and the source it came from. The source is attributed
# per group rather than by one label for the table, which is what keeps a
# table mixing origins visible once the ratios stop sharing one.
EXPECTED_RATIOS = {"[OIII]": (1.0, 2.98), "[NII]": (1.0, 2.94),
                   "[OI]": (3.0, 1.0), "[SIII]": (1.0, 2.47)}
# Both members of each pair share an upper level, which is the whole warrant
# for locking them at all.
UPPER_LEVEL_PAIRS = {"[OIII]": ("[OIII]4959", "[OIII]5007"),
                     "[NII]": ("[NII]6548", "[NII]6584"),
                     "[OI]": ("[OI]6300", "[OI]6364"),
                     "[SIII]": ("[SIII]9069", "[SIII]9531")}


def test_locked_ratios_match_their_sources() -> None:
    from sedfit.core.fitconfig import RATIO_SOURCES
    got = {group["name"]: tuple(group["ratios"])
           for group in LINEAR_GAS_RATIO_LOCKED}
    assert got == EXPECTED_RATIOS
    assert set(RATIO_SOURCES) == set(EXPECTED_RATIOS)
    assert all(RATIO_SOURCES[name].strip() for name in EXPECTED_RATIOS)


def test_every_locked_group_names_its_pair() -> None:
    got = {group["name"]: tuple(group["lines"])
           for group in LINEAR_GAS_RATIO_LOCKED}
    assert got == UPPER_LEVEL_PAIRS


def test_locked_lines_are_all_in_the_packaged_list() -> None:
    from sedfit.backends.linear.gas import read_line_list, resolve_line_list
    packaged = read_line_list(resolve_line_list("optical"))
    for group in LINEAR_GAS_RATIO_LOCKED:
        for member in group["lines"]:
            assert member in packaged, f"{member} missing from optical.txt"


def test_a_locked_pair_holds_its_ratio(lines) -> None:
    """One column, both members, at the ratio atomic physics fixes."""
    gas = GasBasis(lines, sigma_kms=GAS_SIGMA, ratio_locked=[
        {"name": "[OIII]", "lines": ["[OIII]4959", "[OIII]5007"],
         "ratios": [1.0, 2.98]}])
    wave = np.arange(4900.0, 5100.0, 0.2)
    row = gas.design(wave, 0.0)[gas.names.index("[OIII]")]

    def flux(center: float) -> float:
        near = np.abs(wave - center) < 10.0
        return float(np.trapezoid(row[near], wave[near]))

    # a flux ratio, not a peak ratio: a constant-velocity width makes the
    # redder line broader in Angstroms and therefore shallower
    assert (flux(lines["[OIII]5007"]) / flux(lines["[OIII]4959"])
            == pytest.approx(2.98, rel=1e-3))


def test_each_column_carries_unit_integrated_flux(gas) -> None:
    """So an amplitude reads as a line flux rather than an arbitrary scale."""
    wave = np.arange(3000.0, 10000.0, 0.5)
    integrals = np.trapezoid(gas.design(wave, 0.0), wave, axis=1)
    assert np.allclose(integrals, 1.0, atol=1e-4)


def test_support_separates_never_observable_from_measured_zero() -> None:
    """Zero support is the presence check's 'in band' predicate.

    A flux of 0.0 means both "the line was not there" and "the line could not
    have been there", and a presence check reading the flux cannot tell them
    apart -- it would report a violation for a line nothing could have seen.
    """
    gas = GasBasis({"A": 3727.092}, sigma_kms=60.0, ratio_locked=[])
    wave = np.arange(4750.0, 9350.0, 1.25)

    n_pixels, retained = gas.support(wave, 0.30)      # comfortably in band
    assert n_pixels[0] > 5
    # 1.0 to the SAMPLING's accuracy, not exactly: `retained` is a discrete
    # sum, and a 60 km/s line at MUSE's 1.25 A pixel is undersampled (sigma_A
    # 0.97 A, 0.78 samples per sigma), which leaves a Poisson aliasing term of
    # order 2*exp(-2 pi^2 sigma^2/dx^2) ~ 1e-5, phase-dependent in where the
    # center falls on the grid.
    assert retained[0] == pytest.approx(1.0, abs=1e-4)

    n_pixels, retained = gas.support(wave, 0.20)      # off the blue edge
    assert n_pixels[0] == 0
    assert retained[0] == 0.0


def test_retained_fraction_is_the_amplitude_inflation() -> None:
    """A whole column integrates to 1.0, so 1/retained IS the inflation.

    This is why a pixel COUNT is not enough: one pixel of difference separates
    a 22% bias from a 780% one, because the count does not know where in the
    Gaussian its pixels sit.
    """
    gas = GasBasis({"A": 3727.092}, sigma_kms=60.0, ratio_locked=[])
    wave = np.arange(4750.0, 9350.0, 1.25)
    got = {}
    for z in (0.2745, 0.2740, 0.2730):
        n_pixels, retained = gas.support(wave, z)
        got[int(n_pixels[0])] = float(retained[0])
    assert got[5] == pytest.approx(0.82, abs=0.02)     # 1.2x inflation
    assert got[4] == pytest.approx(0.11, abs=0.02)     # 8.8x
    assert got[1] < 1e-5                               # 1e5x and worse
    # monotone in support, which a threshold on it relies on
    assert got[1] < got[4] < got[5]


def test_support_counts_fitted_pixels_not_merely_nonzero_design() -> None:
    """A masked line is UNCONSTRAINED, not extrapolated -- a different state.

    It has full design support and no fitted support, so counting design alone
    would call it well-measured.
    """
    gas = GasBasis({"A": 3727.092}, sigma_kms=60.0, ratio_locked=[])
    wave = np.arange(4750.0, 9350.0, 1.25)
    center = 3727.092 * 1.30
    masked = np.abs(wave - center) > 8.0
    assert gas.support(wave, 0.30)[0][0] > 5                       # unmasked
    assert gas.support(wave, 0.30, fitted=masked)[0][0] == 0       # masked


def test_a_line_outside_the_band_is_a_zero_column(gas) -> None:
    rows = gas.design(WAVE, TRUTH_Z)
    empty = [name for name, row in zip(gas.names, rows) if not row.any()]
    assert "Halpha" in empty
    # the column stays in the matrix so dof and chi2 do not step with z
    assert rows.shape[0] == gas.n_columns


def test_the_width_is_the_quadrature_sum_with_the_lsf(lines) -> None:
    gas = GasBasis({"Hbeta": lines["Hbeta"]}, sigma_kms=GAS_SIGMA)
    wave = np.arange(4700.0, 5000.0, 0.1)
    lsf = np.full_like(wave, 150.0)
    peaks = [gas.design(wave, 0.0, lsf_sigma_kms=arg).max()
             for arg in (None, lsf)]
    # a normalized Gaussian's peak falls as 1 / sigma
    assert peaks[0] / peaks[1] == pytest.approx(
        np.hypot(GAS_SIGMA, 150.0) / GAS_SIGMA, rel=1e-3)


@pytest.mark.parametrize("groups,message", [
    ([{"name": "X", "lines": ["Hbeta", "nope"], "ratios": [1.0, 2.0]}],
     "not in the line list"),
    ([{"name": "X", "lines": ["Hbeta"], "ratios": [1.0, 2.0]}], "against"),
    ([{"name": "X", "lines": ["Hbeta"], "ratios": [-1.0]}], "positive"),
    ([{"name": "A", "lines": ["Hbeta"], "ratios": [1.0]},
      {"name": "B", "lines": ["Hbeta"], "ratios": [1.0]}], "in both"),
    ([{"name": "Hbeta", "lines": ["Halpha"], "ratios": [1.0]}],
     "both a line and a group"),
])
def test_a_malformed_group_is_refused(lines, groups, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GasBasis(lines, ratio_locked=groups)


def test_a_group_no_line_in_the_list_belongs_to_is_skipped(lines) -> None:
    """A short list missing a species is a choice; half a locked pair is not."""
    without = {k: v for k, v in lines.items() if not k.startswith("[OIII]4")
               and not k.startswith("[OIII]5")}
    gas = GasBasis(without, sigma_kms=GAS_SIGMA)
    assert "[OIII]" not in gas.names
    assert "[NII]" in gas.names


# ------------------------------------
# What gas changes about a fit
# ------------------------------------

def _fit(basis, spectrum, gas, **overrides):
    flux, error = spectrum
    kwargs = dict(redshift_grid=np.array([TRUTH_Z]),
                  sigma_grid=np.array([TRUTH_SIGMA]), poly_order=4,
                  poly_domain=(5500.0, 7000.0), gas=gas, clip_sigma=None,
                  errors=False)
    kwargs.update(overrides)
    return fit_spectrum(WAVE, flux, error, np.ones_like(flux, bool), basis,
                        **kwargs)


def test_gas_recovers_the_line_fluxes(basis, spectrum, gas) -> None:
    fit = _fit(basis, spectrum, gas)
    assert fit.chi2 / fit.dof == pytest.approx(1.0, abs=0.15)
    for name, truth in FLUXES.items():
        assert fit.gas_fluxes[name] == pytest.approx(truth, rel=0.05)


def test_a_wrong_gas_width_costs_flux_and_not_redshift(basis, lines) -> None:
    """Why gas.sigma_kms is fixed by config rather than freed.

    A symmetric kernel does not move a line centroid, so the redshift
    survives a wrong width to first order while the amplitude does not.
    """
    truth = GasBasis(lines, sigma_kms=180.0)
    amplitudes = np.array([FLUXES.get(name, 0.0) for name in truth.names])
    flux = (WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
            + amplitudes @ truth.design(WAVE, TRUTH_Z))
    error = np.full_like(flux, flux.mean() * 0.03)
    flux = flux + np.random.default_rng(0).normal(0.0, error)

    narrow = _fit(basis, (flux, error), GasBasis(lines, sigma_kms=GAS_SIGMA),
                  redshift_grid=np.arange(TRUTH_Z - 2e-3, TRUTH_Z + 2e-3, 2e-4))
    matched = _fit(basis, (flux, error), truth,
                   redshift_grid=np.arange(TRUTH_Z - 2e-3, TRUTH_Z + 2e-3, 2e-4))
    assert narrow.redshift == pytest.approx(matched.redshift, abs=1e-4)
    assert narrow.gas_fluxes["[OIII]"] < 0.95 * matched.gas_fluxes["[OIII]"]


def test_light_fractions_stay_stellar(basis, spectrum, gas) -> None:
    """A line flux is not a share of a continuum, so it is reported apart."""
    fit = _fit(basis, spectrum, gas)
    assert set(fit.light_fractions) <= set(basis.names)
    assert sum(fit.light_fractions.values()) == pytest.approx(1.0)
    assert set(fit.gas_fluxes) == set(gas.names)
    assert fit.stellar_amplitudes.size == basis.n_templates


def test_gas_columns_cost_degrees_of_freedom(basis, spectrum, gas) -> None:
    """Every amplitude counts, not the active ones -- so dof falls always."""
    assert (_fit(basis, spectrum, None).dof - _fit(basis, spectrum, gas).dof
            == gas.n_columns)


def test_the_coarse_step_tightens_when_gas_is_present(gas) -> None:
    assert coarse_step(None, 0.15) == pytest.approx(1.5e-3)
    tight = coarse_step(gas, 0.15)
    assert tight == pytest.approx(2.0 * 1.15 * GAS_SIGMA / C_KMS)
    assert tight < coarse_step(None, 0.15)


def test_a_blind_scan_finds_an_emission_line_redshift(basis, spectrum, gas
                                                      ) -> None:
    """The step has to resolve the narrowest feature, which gas now sets."""
    flux, error = spectrum
    scan = scan_spectrum(WAVE, flux, error, np.ones_like(flux, bool), basis,
                         gas=gas, redshift_grid=np.arange(0.15, 0.45, 4e-4),
                         sigma_grid=np.array([200.0, 300.0]), poly_order=4,
                         poly_domain=(5500.0, 7000.0), window_steps=10,
                         errors=False)
    assert scan.z_step == pytest.approx(coarse_step(gas, 0.15))
    assert scan.fit.redshift == pytest.approx(TRUTH_Z, abs=1e-3)


BOUND_OII = [{"name": "[OII]", "lines": ["[OII]3727", "[OII]3730"],
              "bounds": [0.35, 1.50]}]
BOUND_WAVE = np.arange(4800.0, 4900.0, 1.25)
BOUND_Z = 0.30


def _cone_pair(lines):
    sub = {k: v for k, v in lines.items() if k.startswith("[OII]37")}
    return (GasBasis(sub, sigma_kms=GAS_SIGMA, ratio_locked=()),
            GasBasis(sub, sigma_kms=GAS_SIGMA, ratio_locked=(),
                     ratio_bounded=BOUND_OII))


def test_a_bounded_pair_spans_its_cone_and_nothing_outside(lines) -> None:
    gas = GasBasis(lines, sigma_kms=GAS_SIGMA, ratio_bounded=BOUND_OII)
    rays = [gas.names.index(f"[OII]|{tag}") for tag in ("lo", "hi")]
    rng = np.random.default_rng(0)
    for _ in range(2000):
        amps = np.zeros(gas.n_columns)
        amps[rays] = rng.random(2) * rng.choice([1e-6, 1.0, 1e3])
        got = gas.line_fluxes(amps)
        assert 0.35 <= got["[OII]3730"] / got["[OII]3727"] <= 1.50 + 1e-12
    for ray, ratio in zip(rays, (0.35, 1.50)):
        amps = np.zeros(gas.n_columns)
        amps[ray] = 1.0
        got = gas.line_fluxes(amps)
        assert got["[OII]3730"] / got["[OII]3727"] == pytest.approx(ratio)
        assert got["[OII]3727"] + got["[OII]3730"] == pytest.approx(1.0)


def test_a_bound_spends_no_degrees_of_freedom(lines) -> None:
    """The cone is a change of basis in the same dimension, not a column."""
    assert (GasBasis(lines, sigma_kms=GAS_SIGMA).n_columns
            == GasBasis(lines, sigma_kms=GAS_SIGMA,
                        ratio_bounded=BOUND_OII).n_columns)


def test_a_bounded_pair_costs_chi2_for_a_ratio_physics_forbids(lines) -> None:
    """A single line where a doublet member sits is a misidentification: the
    free basis reaches it exactly and the cone cannot."""
    from scipy.optimize import nnls

    free, cone = _cone_pair(lines)
    design = {"free": free.design(BOUND_WAVE, BOUND_Z),
              "cone": cone.design(BOUND_WAVE, BOUND_Z)}
    truth = design["free"][free.names.index("[OII]3727")] * 100.0
    residual = {}
    for name, rows in design.items():
        amps, _ = nnls(rows.T, truth)
        residual[name] = float(((truth - rows.T @ amps) ** 2).sum())
    signal = float((truth ** 2).sum())
    assert residual["free"] / signal < 1e-20
    assert residual["cone"] / signal > 0.05
    amps, _ = nnls(design["cone"].T, truth)
    got = cone.line_fluxes(amps)
    assert got["[OII]3730"] / got["[OII]3727"] == pytest.approx(0.35)


def test_a_bounded_pair_is_free_inside_its_bounds(lines) -> None:
    from scipy.optimize import nnls

    free, cone = _cone_pair(lines)
    rows = free.design(BOUND_WAVE, BOUND_Z)
    truth = (rows[free.names.index("[OII]3727")] * 100.0
             + rows[free.names.index("[OII]3730")] * 80.0)
    amps, _ = nnls(cone.design(BOUND_WAVE, BOUND_Z).T, truth)
    got = cone.line_fluxes(amps)
    assert got["[OII]3730"] / got["[OII]3727"] == pytest.approx(0.80, rel=1e-6)
    assert got["[OII]3727"] == pytest.approx(100.0, rel=1e-6)


def test_bounded_members_report_their_own_fluxes(lines) -> None:
    """A lock collapses its members into the group; a bound does not, because
    the two rays determine each member separately."""
    gas = GasBasis(lines, sigma_kms=GAS_SIGMA, ratio_bounded=BOUND_OII)
    assert gas.column_of["[OII]3727"] == "[OII]3727"
    assert gas.column_of["[OII]3730"] == "[OII]3730"
    assert gas.column_of["[OIII]5007"] == "[OIII]"
    reported = [name for name, _ in gas.report]
    assert {"[OII]3727", "[OII]3730", "[OIII]"} <= set(reported)
    assert not any("|" in name for name in reported)


def test_bounding_nothing_leaves_the_basis_alone(lines) -> None:
    plain = GasBasis(lines, sigma_kms=GAS_SIGMA)
    empty = GasBasis(lines, sigma_kms=GAS_SIGMA, ratio_bounded=())
    assert plain.names == empty.names
    assert np.array_equal(plain.design(WAVE, TRUTH_Z),
                          empty.design(WAVE, TRUTH_Z))


@pytest.mark.parametrize("groups,message", [
    ([{"name": "X", "lines": ["[OII]3727"], "bounds": [0.35, 1.5]}],
     "exactly two"),
    ([{"name": "X", "lines": ["[OII]3727", "nope"], "bounds": [0.35, 1.5]}],
     "not in the line list"),
    ([{"name": "X", "lines": ["[OII]3727", "[OII]3730"],
       "bounds": [1.5, 0.35]}], "0 < low < high"),
    ([{"name": "X", "lines": ["[OII]3727", "[OII]3730"],
       "bounds": [0.0, 1.5]}], "0 < low < high"),
])
def test_a_malformed_bound_is_refused(lines, groups, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GasBasis(lines, ratio_bounded=groups)


def test_a_line_cannot_be_both_locked_and_bounded(lines) -> None:
    with pytest.raises(ValueError, match="in both"):
        GasBasis(lines, ratio_bounded=[
            {"name": "X", "lines": ["[OIII]4959", "[OIII]5007"],
             "bounds": [0.35, 1.5]}])


def test_the_cone_and_the_reported_check_share_one_limit_table() -> None:
    """A cone at the bare limit would reject the sources that sit ON it, so
    the margin is applied once and both readers take it from there."""
    from sedfit.backends.linear.physics import DENSITY_DOUBLETS
    from sedfit.core.fitconfig import (LINEAR_GAS_RATIO_BOUNDED,
                                       LINEAR_GAS_RATIO_MARGIN)

    assert len(LINEAR_GAS_RATIO_BOUNDED) == len(DENSITY_DOUBLETS)
    for group, (num, den, low, high) in zip(LINEAR_GAS_RATIO_BOUNDED,
                                            DENSITY_DOUBLETS):
        assert list(group["lines"]) == [den, num]
        assert group["bounds"][0] == pytest.approx(
            low * (1.0 - LINEAR_GAS_RATIO_MARGIN))
        assert group["bounds"][1] == pytest.approx(
            high * (1.0 + LINEAR_GAS_RATIO_MARGIN))


# Positions inside the test basis's own rest range; the machinery is what is
# under test, not the atomic data.
ABS_LINES = {"ISM4000": 4000.0, "ISM4020": 4020.0}
ABS_LOCK = [{"name": "ISM", "lines": list(ABS_LINES),
             "ratios": [4000.0, 4020.0]}]
ABS_Z = 0.30


def _abs_setup(basis):
    from sedfit.backends.linear.fitting import _chebyshev_domain

    wave = np.arange(5000.0, 5400.0, 1.25)
    absb = GasBasis(ABS_LINES, sigma_kms=150.0, ratio_locked=ABS_LOCK)
    profiles = absb.design(wave, ABS_Z)
    profiles = profiles / profiles.max(axis=1, keepdims=True)
    return (wave, absb, profiles[0],
            _chebyshev_domain(wave, (wave[0], wave[-1])))


@pytest.mark.parametrize("depth", [0.0, 0.25, 0.80])
def test_an_absorption_column_recovers_the_depth_it_removed(basis,
                                                            depth) -> None:
    """Unit-PEAK columns, so the amplitude is the fraction of the continuum
    taken out at line center rather than an equivalent width."""
    from sedfit.backends.linear.fitting import fit_at

    wave, absb, profile, cheb_x = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    cont = basis.design(wave, ABS_Z, 150.0)[0] * 4.0
    truth = cont * (1.0 - depth * profile)
    var = np.full(wave.size, (0.01 * cont.mean()) ** 2)
    got = fit_at(ABS_Z, 150.0, wave, truth, var, fitted, basis,
                 np.ones_like(wave), cheb_x, 4, 6, absorption=absb)
    assert got[1][basis.n_templates] == pytest.approx(depth, abs=0.05)


def test_an_absorption_column_cannot_fire_without_a_continuum(basis) -> None:
    """The column IS the fitted continuum times the profile, so an object
    whose stellar amplitudes are all zero offers it nothing to remove. A free
    additive negative column has no such floor and would fit the noise below
    zero instead."""
    from sedfit.backends.linear.fitting import fit_at

    wave, absb, profile, cheb_x = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    rng = np.random.default_rng(0)
    # Over-subtracted: no non-negative combination of positive templates has
    # a negative mean, so every stellar amplitude goes to exactly zero.
    flux = rng.normal(-5.0, 1.0, wave.size)
    var = np.ones(wave.size)
    chi2, amps, _, _ = fit_at(ABS_Z, 150.0, wave, flux, var, fitted, basis,
                              np.ones_like(wave), cheb_x, 4, 6,
                              absorption=absb)
    assert not (amps[:basis.n_templates] > 0).any()
    assert amps[basis.n_templates] == 0.0


def test_absorption_keeps_the_design_shape_off_the_lines(basis) -> None:
    """Reserved rows, not conditional ones: the shape must not depend on the
    trial redshift or chi-square stops comparing like with like."""
    from sedfit.backends.linear.fitting import design_rows

    wave, absb, _, _ = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    shapes = {design_rows(z, 150.0, wave, fitted, basis, np.ones_like(wave),
                          n_absorption=absb.n_columns).shape[0]
              # 0.30 puts both lines in the window; 0.20 and 0.22 put
              # them outside it entirely.
              for z in (ABS_Z, 0.20, 0.22)}
    assert len(shapes) == 1
    assert shapes.pop() == basis.n_templates + absb.n_columns


def test_a_pedestal_still_reports_itself_beside_absorption() -> None:
    """`has_pedestal` counts the tail after the named columns, so a new block
    between them silently makes it wrong unless it is subtracted too."""
    from sedfit.backends.linear.fitting import LinearFit

    def make(n):
        return LinearFit(redshift=0.3, sigma_kms=100.0, chi2=1.0, dof=1,
                         amplitudes=np.arange(float(n)), model=np.zeros(3),
                         chebyshev_coefficients=np.zeros(1),
                         fitted=np.ones(3, bool),
                         names=["a", "b", "c", "d"], gas_names=["g1", "g2"],
                         absorption_names=["FeII", "MgII"])

    fit = make(8)
    assert not fit.has_pedestal
    assert list(fit.absorption_depths) == ["FeII", "MgII"]
    assert fit.absorption_depths["FeII"] == 6.0
    assert make(9).has_pedestal


def test_the_stored_design_is_the_one_the_fit_solved_against(basis) -> None:
    """`design_rows` RESERVES the absorption rows and leaves them ZERO -- they
    are filled inside the fixed point from the stellar solution. A stored
    design built by calling `design_rows` alone therefore cannot reconstruct
    the model, and the failure is silent whenever the row counts happen to
    broadcast rather than raising as a shape error.
    """
    from sedfit.backends.linear.fitting import (converged_design, design_rows,
                                                fit_at)

    wave, absb, profile, cheb_x = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    cont = basis.design(wave, ABS_Z, 150.0)[0] * 4.0
    truth = cont * (1.0 - 0.3 * profile)
    var = np.full(wave.size, (0.01 * cont.mean()) ** 2)
    _, amps, _, _ = fit_at(ABS_Z, 150.0, wave, truth, var, fitted, basis,
                           np.ones_like(wave), cheb_x, 4, 6, absorption=absb,
                           continuum_model="multiplicative")

    n_abs = absb.n_columns
    reserved = design_rows(ABS_Z, 150.0, wave, fitted, basis,
                           np.ones_like(wave), n_absorption=n_abs)
    solved = converged_design(ABS_Z, 150.0, wave, fitted, basis,
                              np.ones_like(wave), amps, absorption=absb)

    # same shape, and it must include the absorption rows at all
    assert reserved.shape == solved.shape
    assert solved.shape[0] == basis.n_templates + n_abs
    # the reserved rows are empty; the solved ones are not
    assert not reserved[basis.n_templates:].any()
    assert solved[basis.n_templates:].any()
    # absorption REMOVES continuum, so those rows are non-positive
    assert solved[basis.n_templates:].max() <= 0.0
    # and the stellar block is untouched by the fill
    assert np.array_equal(reserved[:basis.n_templates],
                          solved[:basis.n_templates])


def test_measure_absorption_separates_depth_from_significance(basis) -> None:
    """`depth` is a FRACTION OF THE CONTINUUM and `significance` is evidence.
    They part company exactly where the continuum does: a depth above 1.0 on
    an object whose continuum sits at zero is arithmetic on a vanishing
    denominator, not a detection.
    """
    from sedfit.backends.linear.fitting import (fit_spectrum,
                                                measure_absorption)

    wave, absb, profile, cheb_x = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    cont = basis.design(wave, ABS_Z, 150.0)[0] * 4.0
    rng = np.random.default_rng(11)
    sig = 0.01 * cont.mean()
    truth = cont * (1.0 - 0.4 * profile) + rng.normal(0.0, sig, wave.size)
    err = np.full(wave.size, sig)

    fit = fit_spectrum(wave, truth, err, fitted, basis,
                       redshift_grid=np.array([ABS_Z]),
                       sigma_grid=np.array([150.0]),
                       poly_order=4, n_poly_iter=6,
                       poly_domain=(float(wave.min()), float(wave.max())),
                       clip_sigma=None, absorption=absb, errors=False)
    got = measure_absorption(fit, truth, err)

    assert set(got) == set(fit.absorption_names)
    one = got[fit.absorption_names[0]]
    # a real, deep trough on a real continuum: both agree it is there
    assert one["depth"] > 0.2
    assert one["significance"] > 3.0
    # flux_matched is SIGNED where depth cannot be
    assert one["flux_matched"] > 0
    # and the inflation is inert at rho = 0
    assert one["channel_inflation"] == 1.0


def test_measure_absorption_reports_nothing_without_a_fitted_block(basis) -> None:
    """No absorption block is not an error, it is an empty answer."""
    from sedfit.backends.linear.fitting import fit_spectrum, measure_absorption

    wave, absb, profile, cheb_x = _abs_setup(basis)
    cont = basis.design(wave, ABS_Z, 150.0)[0] * 4.0
    err = np.full(wave.size, 0.01 * cont.mean())
    fit = fit_spectrum(wave, cont, err, np.ones(wave.size, bool), basis,
                       redshift_grid=np.array([ABS_Z]),
                       sigma_grid=np.array([150.0]),
                       poly_order=4, n_poly_iter=6,
                       poly_domain=(float(wave.min()), float(wave.max())),
                       clip_sigma=None, errors=False)
    assert measure_absorption(fit, cont, err) == {}


def test_template_depth_separates_absent_from_already_modeled(basis) -> None:
    """A column can only DEEPEN, so where the basis already carries the
    transition there is no headroom and the column reports nothing. `depth`
    alone cannot tell that from the line being absent -- both give 0.0.

    A scaled-solar SSP basis carries a deep Mg II trough and almost no Fe II,
    so one fit can clamp a species at zero for want of headroom while
    measuring another species on the same spectrum.
    """
    from sedfit.backends.linear.fitting import (fit_spectrum,
                                                measure_absorption)

    wave, absb, profile, cheb_x = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    cont = basis.design(wave, ABS_Z, 150.0)[0] * 4.0
    rng = np.random.default_rng(5)
    sig = 0.01 * cont.mean()
    truth = cont * (1.0 - 0.4 * profile) + rng.normal(0.0, sig, wave.size)
    err = np.full(wave.size, sig)
    fit = fit_spectrum(wave, truth, err, fitted, basis,
                       redshift_grid=np.array([ABS_Z]),
                       sigma_grid=np.array([150.0]),
                       poly_order=4, n_poly_iter=6,
                       poly_domain=(float(wave.min()), float(wave.max())),
                       clip_sigma=None, absorption=absb, errors=False)
    got = measure_absorption(fit, truth, err)
    one = got[fit.absorption_names[0]]

    # the field is present and is a number for a fit with a real continuum
    assert one["template_depth"] is not None
    # this basis does NOT carry the line, so the column had its full headroom
    # and the depth it reports is the line rather than a leftover
    assert abs(one["template_depth"]) < 0.15
    assert one["depth"] > 0.2

    # and it survives a column with no support rather than raising
    from sedfit.backends.linear.fitting import _template_trough
    assert _template_trough(np.zeros(wave.size), np.ones(wave.size)) is None
    # a stellar model that is flat at zero has no continuum to measure against
    assert _template_trough(np.abs(fit.design[len(fit.names)]),
                            np.zeros(wave.size)) is None


def test_the_bounds_and_dof_column_count_matches_the_design(basis) -> None:
    """`fit_spectrum` computes a column count by arithmetic and `design_rows`
    builds the matrix. They must agree, and when they do not the two
    consumers fail DIFFERENTLY: the bounds array raises out of lsq_linear,
    while dof does not -- it silently overstates the degrees of freedom and
    understates every error that scales by chi2/dof.

    So a block missing from the arithmetic is loud only when the pedestal is
    on, and both arms are asserted here for that reason.
    """
    from sedfit.backends.linear.fitting import design_rows

    wave, absb, profile, cheb_x = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    trans = np.ones_like(wave)
    gasb = GasBasis({"Halpha": 6564.608, "Hbeta": 4862.683}, sigma_kms=100.0)

    for use_gas in (False, True):
        for use_abs in (False, True):
            for ped in (False, True):
                g = gasb if use_gas else None
                a = absb if use_abs else None
                n_abs = 0 if a is None else a.n_columns
                n_gas = 0 if g is None else g.n_columns
                want = basis.n_templates + n_gas + n_abs + int(ped)
                rows = design_rows(ABS_Z, 150.0, wave, fitted, basis, trans,
                                   gas=g, pedestal=ped, n_absorption=n_abs)
                assert rows.shape[0] == want, (use_gas, use_abs, ped)

    # and the pedestal is LAST, which is what makes `lower[-1] = -inf` target
    # it rather than an absorption column
    rows = design_rows(ABS_Z, 150.0, wave, fitted, basis, trans, gas=gasb,
                       pedestal=True, n_absorption=absb.n_columns)
    assert np.allclose(rows[-1], 1.0)


def test_all_three_pedestal_numbers_reach_the_payload(basis) -> None:
    """All three offsets reach the payload, so the total a spectrum carried
    is readable without holding the fit object.

    A consumer reading `amplitudes[-1]` gets `pedestal`, which equals
    `pedestal_total` only while `pedestal_estimate` is null. The error is
    INVISIBLE to the obvious check: the pre-subtracted part is missing from
    the DATA too, so `stellar + gas + pedestal == total` balances either way.
    """
    from sedfit.backends.linear.fitting import fit_spectrum

    wave, absb, profile, cheb_x = _abs_setup(basis)
    fitted = np.ones(wave.size, bool)
    cont = basis.design(wave, ABS_Z, 150.0)[0] * 4.0
    err = np.full(wave.size, 0.01 * cont.mean())
    offset = 0.7

    def run(fixed):
        return fit_spectrum(wave, cont + offset - (fixed or 0.0), err, fitted,
                            basis, redshift_grid=np.array([ABS_Z]),
                            sigma_grid=np.array([150.0]), poly_order=4,
                            n_poly_iter=6,
                            poly_domain=(float(wave.min()), float(wave.max())),
                            clip_sigma=None, errors=False, pedestal=True,
                            pedestal_fixed=fixed,
                            continuum_model="multiplicative")

    free = run(None)
    assert free.pedestal_fixed == 0.0
    assert free.pedestal_total == free.pedestal          # the equal case

    split = run(0.5)
    assert split.pedestal_fixed == 0.5
    # the free column finds only what is LEFT, so the two now differ and
    # only the sum describes the spectrum
    assert split.pedestal != split.pedestal_total
    assert split.pedestal_total == pytest.approx(
        split.pedestal_fixed + split.pedestal)
    # THE TWO ARMS DO NOT AGREE ON THE TOTAL, which is a property of the
    # pedestal and not of this test. The offset is degenerate with the stellar
    # amplitude and the Chebyshev, both of which absorb a constant, so ON AN
    # OBJECT WITH A CONTINUUM the split is not conserved and `pedestal_total`
    # describes the fit rather than the spectrum. It is still the right
    # property to READ -- a consumer taking `amplitudes[-1]` gets a number
    # that is wrong in a second way on top of this one.
    assert abs(split.pedestal_total - free.pedestal_total) > 0.5
