"""Physical coherence of a fitted line set, and the bounds it is judged by.

Nothing here changes a fitted value: the checks derive from `gas_fluxes`, so
a fit's numbers are identical whether or not they run.
"""
from __future__ import annotations

import numpy as np
import pytest

from sedfit.backends.linear.gas import GasBasis, read_line_list, resolve_line_list
from sedfit.backends.linear.physics import (
    AURORAL_MAXIMUM, BALMER_MINIMUM, REST_FLOOR_KMS, check_presence,
    check_ratios,
    velocity_floor_kms)
from sedfit.backends.linear.runner import band_coverage

MUSE = np.arange(4750.0, 9350.0, 1.25)


def _kinds(violations) -> set:
    return {v.kind for v in violations}


def test_a_clean_set_passes() -> None:
    assert check_ratios({"Halpha": 300.0, "Hbeta": 100.0, "Hgamma": 46.0,
                         "[OIII]4959": 100.0, "[OIII]5007": 298.0}) == []


def test_an_inverted_balmer_decrement_is_caught() -> None:
    got = check_ratios({"Halpha": 100.0, "Hbeta": 100.0})
    assert _kinds(got) == {"balmer"}
    assert got[0].observed == pytest.approx(1.0)


def test_dust_can_only_raise_the_decrement_so_the_bound_is_one_sided() -> None:
    # Every case B ratio is a floor: an arbitrarily reddened set stays legal.
    for reddening in (1.0, 3.0, 10.0):
        assert check_ratios({"Halpha": 2.86 * reddening * 100.0,
                             "Hbeta": 100.0}) == []


def test_a_source_at_the_low_density_limit_is_not_flagged() -> None:
    # A diffuse source sits AT the low-density asymptote, so a bound placed
    # exactly there rejects half of everything genuinely on it at any S/N.
    assert check_ratios({"[OII]3727": 325.3, "[OII]3730": 491.4}) == []


def test_a_grossly_broken_doublet_is_still_caught() -> None:
    assert _kinds(check_ratios({"[SII]6716": 3.0,
                                "[SII]6731": 1.0})) == {"density"}


def test_the_auroral_ceiling_is_retired_and_stays_retired() -> None:
    """The family is empty, and the two reasons it cannot simply be filled.

    At n_e <~ 1e4 the auroral/nebular ratio SATURATES at 0.169 as T rises, so
    a 0.20 ceiling is unreachable at any photoionized temperature -- it needs
    n_e >~ 1e6. Separately, the [OIII] ratio lock means `[OIII]5007` is not a
    key in `gas_fluxes` at all, so the check cannot have both terms.
    Reinstating it means answering both, not just the second.
    """
    assert AURORAL_MAXIMUM == ()
    assert check_ratios({"[OIII]4363": 50.0, "[OIII]5007": 100.0}) == []
    # And even a ratio of 1.0 -- physically impossible in any gas -- is silent,
    # which is the point: this is not a check that is merely hard to trip.
    assert check_ratios({"[OIII]4363": 100.0, "[OIII]5007": 100.0}) == []


def test_the_balmer_floors_clear_exact_case_b() -> None:
    """The floors must sit BELOW dust-free Case B, not on top of it.

    A floor placed at the 1e4 K decrements fires on exact Case B with no dust
    at all: Storey & Hummer give Hgamma/Hdelta = 1.8088 there, against a
    2.86 / 2.13 / 1.81 triple. The shipped floors are the values at the hot
    end of the tabulated range, where each decrement is smallest.
    """
    for red, blue, floor in BALMER_MINIMUM:
        assert floor < {"Halpha": 2.863, "Hbeta": 2.135,
                        "Hgamma": 1.8088}[red], f"{red}/{blue} floor {floor}"
    # exact Case B at 1e4 K must now pass
    assert check_ratios({"Halpha": 2.863, "Hbeta": 1.0}) == []
    assert check_ratios({"Hgamma": 1.8088, "Hdelta": 1.0}) == []
    # and an inverted decrement must still fail
    assert _kinds(check_ratios({"Halpha": 1.0, "Hbeta": 1.0})) == {"balmer"}


def test_absent_and_negligible_lines_are_skipped_not_failed() -> None:
    # A line that was not measured cannot violate anything.
    assert check_ratios({"Halpha": 100.0}) == []
    assert check_ratios({"Halpha": 100.0, "Hbeta": 1e-9}) == []


def test_presence_catches_the_auroral_line_without_its_nebular_partner() -> None:
    """The live sky-locked pattern: [OIII]4363 with flux, [OIII]5007 with none.

    The RATIO check cannot see this -- `_usable` needs both lines to carry
    flux before any ratio exists, and a line that was not measured cannot
    violate a bound. Only the flux-free presence check reaches it.
    """
    from sedfit.backends.linear.physics import check_presence
    got = check_presence(["[OIII]4363", "Hbeta"], ["[OIII]4363", "Hbeta"],
                         ["[OIII]4363", "[OIII]5007", "Hbeta"])
    assert [v.kind for v in got] == ["absence"]
    assert got[0].lines == ("[OIII]5007", "[OIII]4363")

    # the ratio check, for contrast: silent on the same set
    assert check_ratios({"[OIII]4363": 5.0, "[OIII]5007": 0.0}) == []


def test_presence_needs_in_band_from_support_not_from_a_zero_flux() -> None:
    """A line that was never observable is not a measured absence."""
    from sedfit.backends.linear.physics import check_presence
    # 5007 not in band at all: nothing to conclude
    assert check_presence(["[OIII]4363"], ["[OIII]4363"],
                          ["[OIII]4363"]) == []
    # HeII4686 without Hbeta, both reachable
    got = check_presence(["HeII4686"], ["HeII4686"],
                         ["HeII4686", "Hbeta"])
    assert [v.lines for v in got] == [("Hbeta", "HeII4686")]


def test_presence_check_is_flux_free() -> None:
    # Hbeta is at least 2.13x Hgamma for ANY reddening, so detecting the
    # fainter without the brighter is incoherent whatever the fluxes were.
    got = check_presence(["Hdelta", "Hgamma"], ["Hdelta", "Hgamma"],
                         ["Hdelta", "Hgamma", "Hbeta", "Halpha"])
    assert _kinds(got) == {"absence"}
    assert any("Hbeta" in v.lines for v in got)


def test_presence_check_forgives_a_line_out_of_band() -> None:
    assert check_presence(["Hgamma"], ["Hgamma"],
                          ["Hgamma", "Hdelta"]) == []


def test_every_balmer_bound_exceeds_unity() -> None:
    # The redder member is always the brighter one; a bound below 1 would
    # make the ordering unenforceable.
    assert all(floor > 1.0 for _, _, floor in BALMER_MINIMUM)


def test_the_velocity_floor_is_the_worst_line_not_the_mean() -> None:
    assert velocity_floor_kms(["[OIII]4959", "[OIII]5007"]) == pytest.approx(0.2)
    assert velocity_floor_kms(["Halpha", "[NII]6584"]) == pytest.approx(2.9)
    assert velocity_floor_kms(["nothing_known"]) is None


def test_every_packaged_optical_line_has_a_floor() -> None:
    packaged = read_line_list(resolve_line_list("optical"))
    assert set(packaged) <= set(REST_FLOOR_KMS)


def test_band_coverage_finds_the_inert_lock_on_muse() -> None:
    gas = GasBasis(read_line_list(resolve_line_list("optical")))
    got = band_coverage(gas, MUSE, 0.0, 1.6)
    # [SIII]9531 sits past MUSE's red edge at z = 0 and only moves redder.
    assert got["[SIII]"]["inert"] is True
    assert got["[SIII]"]["members_ever_in_band"] == 1
    for name in ("[OIII]", "[NII]", "[OI]"):
        assert got[name]["inert"] is False
        assert got[name]["both_in_band_over"][0] == 0.0


def test_band_coverage_is_a_property_of_the_band_not_the_package() -> None:
    # The same lock is live on an instrument that reaches redder.
    gas = GasBasis(read_line_list(resolve_line_list("optical")))
    redder = np.arange(4750.0, 11000.0, 1.25)
    assert band_coverage(gas, redder, 0.0, 1.6)["[SIII]"]["inert"] is False


def test_band_coverage_is_silent_without_gas() -> None:
    assert band_coverage(None, MUSE, 0.0, 1.6) == {}


# ---------------------------------------------------------------------
# An empty stellar basis. Reported as a state, not raised as an error.
# ---------------------------------------------------------------------

def _flat(level, seed=3, npix=1800):
    from sedfit.backends.linear import fitting as F
    wave = np.arange(4800.0, 4800.0 + 2.5 * npix, 2.5)
    rng = np.random.default_rng(seed)
    return wave, np.full_like(wave, level) + rng.normal(0, 1.0, wave.size)


@pytest.fixture(scope="module")
def small_basis(tmp_path_factory):
    from pathlib import Path
    from sedfit.backends.linear import TemplateBasis
    paths = sorted(Path("sedfit/data/templates/ssp_c3k_a").glob("ssp_*.dat"))[::8]
    return TemplateBasis(paths, wave_range=(3400.0, 9410.0), dv_kms=60.0,
                         normalize_range=(4000.0, 7000.0))


@pytest.mark.parametrize("level", [0.0, -0.06, -0.80])
def test_a_non_positive_continuum_does_not_crash_the_fit(small_basis,
                                                         level) -> None:
    from sedfit.backends.linear import fitting as F
    wave, flux = _flat(level)
    var = np.ones_like(wave)
    m = np.ones_like(flux, bool)
    cheb_x = F._chebyshev_domain(wave, (wave[0], wave[-1]))
    chi2, amps, _, _ = F.fit_at(0.269, 250.0, wave, flux, var, m, small_basis,
                                np.ones_like(wave), cheb_x, 8, 4)
    assert np.isfinite(chi2)


@pytest.mark.parametrize("level", [-0.06, -0.80])
def test_a_negative_continuum_zeroes_the_whole_basis(small_basis,
                                                     level) -> None:
    # No non-negative combination of positive templates has a negative mean,
    # so this is robust rather than marginal -- noise does not rescue it.
    # At EXACTLY zero it is a coin flip on the noise draw, which is why the
    # no-crash test above covers 0.0 and this one does not.
    from sedfit.backends.linear import fitting as F
    wave, flux = _flat(level)
    var = np.ones_like(wave)
    m = np.ones_like(flux, bool)
    cheb_x = F._chebyshev_domain(wave, (wave[0], wave[-1]))
    _, amps, _, _ = F.fit_at(0.269, 250.0, wave, flux, var, m, small_basis,
                             np.ones_like(wave), cheb_x, 8, 4)
    assert not (amps > 0).any()


def test_an_empty_stellar_basis_is_reported(small_basis) -> None:
    from sedfit.backends.linear import fitting as F
    wave, flux = _flat(-0.80)
    err = np.ones_like(wave)
    fit = F.fit_spectrum(wave, flux, err, np.ones_like(flux, bool), small_basis,
                         redshift_grid=np.arange(0.264, 0.2721, 4e-4),
                         sigma_grid=np.array([250.0]), poly_order=8,
                         poly_domain=(wave[0], wave[-1]), errors=False,
                         clip_sigma=None,
                         continuum_model="multiplicative")
    assert fit.stellar_basis_empty is True
    assert fit.light_fractions == {}


def test_a_real_continuum_is_not_reported_as_empty(small_basis) -> None:
    from sedfit.backends.linear import fitting as F
    wave = np.arange(4800.0, 9300.0, 2.5)
    rng = np.random.default_rng(5)
    w = np.zeros(small_basis.n_templates)
    w[[0, 2, 4]] = [0.5, 0.3, 0.2]
    flux = w @ small_basis.design(wave, 0.2689, 250.0)
    err = np.full_like(flux, flux.mean() / 40.0)
    fit = F.fit_spectrum(wave, flux + rng.normal(0, err), err,
                         np.ones_like(flux, bool), small_basis,
                         redshift_grid=np.arange(0.264, 0.2741, 4e-4),
                         sigma_grid=np.array([250.0]), poly_order=8,
                         poly_domain=(wave[0], wave[-1]), errors=False,
                         clip_sigma=None)
    assert fit.stellar_basis_empty is False
    assert fit.light_fractions


def test_lines_on_a_negative_continuum_still_get_a_redshift(small_basis) -> None:
    """The guard must RECOVER the science, not merely avoid the crash.

    An emission-line object with an over-subtracted background is the case
    the guard exists for: a blind survey of a lensing field is enriched in
    exactly these, since lensed background sources are the faint high-EW
    objects that have lines and no continuum.
    """
    from sedfit.backends.linear import fitting as F
    from sedfit.backends.linear.gas import (
        GasBasis, read_line_list, resolve_line_list)
    lines = read_line_list(resolve_line_list("optical"))
    gas = GasBasis(lines, sigma_kms=60.0)
    wave = np.arange(4750.0, 9350.0, 1.25)
    rng = np.random.default_rng(9)
    truth = 0.1840
    flux = np.full_like(wave, -0.06)
    for name in ("Hbeta", "[OIII]4959", "[OIII]5007"):
        center = lines[name] * (1 + truth)
        flux += 7.0 * np.exp(-0.5 * ((wave - center) / 1.4) ** 2)
    err = np.ones_like(wave)
    fit = F.fit_spectrum(wave, flux + rng.normal(0, 1.0, wave.size), err,
                         np.ones_like(flux, bool), small_basis,
                         redshift_grid=np.arange(0.10, 0.30, 4e-4),
                         sigma_grid=np.array([150.0]), poly_order=8,
                         poly_domain=(wave[0], wave[-1]), gas=gas,
                         errors=False, clip_sigma=None,
                         continuum_model="multiplicative")
    assert abs(fit.redshift - truth) / (1 + truth) * 299792.458 < 50.0
    assert fit.stellar_basis_empty is True
    # And the polynomial was left alone rather than fitted to the line
    # pixels: order 8 on a few clustered windows of a wide domain
    # extrapolates by four orders of magnitude everywhere else.
    assert abs(fit.chebyshev_coefficients).max() == pytest.approx(1.0)


def test_an_empty_basis_does_not_take_the_error_estimator_down(
        small_basis) -> None:
    """sigma has nothing to act on, so the 2x2 is singular, not merely ill-
    conditioned.

    `sigma_kms` broadens the STELLAR templates; the gas columns carry their
    own fixed width and never see the fitted value. With every stellar
    amplitude at zero, chi2 is bit-identical at every dispersion, so `fss`
    and `fzs` are exactly zero and `np.linalg.inv` raises. The redshift is
    still measured, and its error is a 1x1 problem.
    """
    from sedfit.backends.linear import fitting as F
    from sedfit.backends.linear.gas import (
        GasBasis, read_line_list, resolve_line_list)
    lines = read_line_list(resolve_line_list("optical"))
    gas = GasBasis(lines, sigma_kms=60.0)
    wave = np.arange(4750.0, 9350.0, 1.25)
    rng = np.random.default_rng(9)
    truth = 0.1840
    flux = np.full_like(wave, -0.19)
    for name in ("Hbeta", "[OIII]4959", "[OIII]5007"):
        center = lines[name] * (1 + truth)
        flux += 7.0 * np.exp(-0.5 * ((wave - center) / 1.4) ** 2)
    err = np.ones_like(wave)
    # errors ON: the Hessian path on an empty stellar basis.
    fit = F.fit_spectrum(wave, flux + rng.normal(0, 1.0, wave.size), err,
                         np.ones_like(flux, bool), small_basis,
                         redshift_grid=np.arange(0.10, 0.30, 4e-4),
                         sigma_grid=np.array([250.0]), poly_order=8,
                         poly_domain=(wave[0], wave[-1]), gas=gas,
                         clip_sigma=None, continuum_model="multiplicative")
    assert fit.stellar_basis_empty is True
    assert fit.redshift_error is not None and np.isfinite(fit.redshift_error)
    assert fit.sigma_error is None
    assert abs(fit.redshift - truth) / (1 + truth) * 299792.458 < 50.0


def test_the_one_by_one_branch_guards_like_the_two_by_two() -> None:
    """`sigma_free=False` needs the same two guards the 2x2 path has.

    The 2x2 path gets them for free from `np.linalg.inv` raising and from its
    positive-diagonal check. The 1x1 path has neither, so both are explicit:
    without them a negative curvature returns nan and a zero one divides by
    zero.
    """
    from sedfit.backends.linear.fitting import _hessian_errors

    # concave in z: not a minimum, so the curvature describes no extremum
    def concave(z, s):
        return 100.0 - 1e6 * (z - 0.2) ** 2

    z_err, s_err = _hessian_errors(0.2, 250.0, 100.0, 50, concave,
                                   sigma_free=False)
    assert z_err is None and s_err is None

    # flat in z: fzz is exactly 0.0, so the curvature is not invertible
    z_err, s_err = _hessian_errors(0.2, 250.0, 100.0, 50,
                                   lambda z, s: 100.0, sigma_free=False)
    assert z_err is None and s_err is None

    # and a genuine minimum still reports a number
    def convex(z, s):
        return 100.0 + 1e6 * (z - 0.2) ** 2

    z_err, s_err = _hessian_errors(0.2, 250.0, 100.0, 50, convex,
                                   sigma_free=False)
    assert z_err is not None and np.isfinite(z_err) and z_err > 0
    assert s_err is None


def test_a_line_free_negative_continuum_does_not_crash(small_basis) -> None:
    """The corner the other empty-basis tests miss: no lines either.

    Every existing test of this path gives the object emission lines, so the
    gas columns keep chi2 curved in z and the 1x1 branch is well conditioned.
    With the stellar basis empty AND no line in band the model is identically
    zero, chi2 is the same at every trial redshift, and the second difference
    is exactly 0.0. An over-subtracted, line-free spectrum is that case, and a
    continuum-free population puts a large fraction of itself there.
    """
    from sedfit.backends.linear import fitting as F
    wave = np.arange(4800.0, 9300.0, 1.25)
    fit = F.fit_spectrum(
        wave, np.full_like(wave, -0.02), np.full_like(wave, 0.01),
        np.ones_like(wave, bool), small_basis,
        redshift_grid=np.arange(0.264, 0.2741, 4e-4),
        sigma_grid=np.arange(150.0, 401.0, 50.0), poly_order=8,
        poly_domain=(4750.0, 9350.2), clip_sigma=None, errors=True,
        continuum_model="multiplicative")
    assert fit.stellar_basis_empty is True
    assert fit.redshift_error is None      # not nan, and not a crash
    assert fit.sigma_error is None
    assert fit.light_fractions == {}


def test_a_singular_hessian_returns_none_rather_than_raising() -> None:
    from sedfit.backends.linear.fitting import _hessian_errors
    # A cost surface flat in both directions: nothing to invert.
    z_err, s_err = _hessian_errors(0.2, 250.0, 100.0, 50, lambda z, s: 100.0)
    assert z_err is None and s_err is None


def test_a_negative_curvature_reports_none_not_nan() -> None:
    from sedfit.backends.linear.fitting import _hessian_errors
    # Concave along sigma: the point is not a minimum on that axis, so its
    # curvature describes no extremum. nan would reach fit.json as a bare
    # NaN token, which is not valid JSON.
    def cost(z, s):
        return 100.0 + 1e10 * (z - 0.2) ** 2 - 1e-3 * (s - 250.0) ** 2
    z_err, s_err = _hessian_errors(0.2, 250.0, 100.0, 50, cost)
    assert z_err is not None and np.isfinite(z_err)
    assert s_err is None


def test_a_pinned_dispersion_gets_a_conditional_redshift_error(
        small_basis) -> None:
    """A dispersion at a bound is not free, so z_err is conditional on it.

    chi2 is still descending in sigma when the bound stops it, so `fss` is a
    second difference at a NON-extremum and the marginalized error it feeds
    is `conditional / sqrt(1 - fzs^2/(fzz*fss))` -- unbounded as that
    fraction approaches 1, and too tight whenever `fss` comes back negative.
    The conditional error asks the question that does have an answer: given
    this dispersion, how well is the redshift determined?
    """
    from sedfit.backends.linear import fitting as F

    wave = np.linspace(4800.0, 8800.0, 900)
    rng = np.random.default_rng(11)
    # nearly featureless: broadening keeps helping, so sigma runs to a bound
    flux = 40.0 + 2.5 * np.sin(wave / 1500.0) + rng.normal(0, 1.2, wave.size)
    error = np.full_like(flux, 1.2)
    fitted = np.ones(wave.size, bool)
    fit = F.fit_spectrum(wave, flux, error, fitted, small_basis,
                         redshift_grid=np.arange(0.20, 0.2401, 4e-4),
                         sigma_grid=np.array([250.0, 325.0, 400.0]),
                         poly_order=4, poly_domain=(wave.min(), wave.max()),
                         clip_sigma=None, errors=True,
                         sigma_bounds=(250.0, 400.0))
    assert fit.sigma_pinned
    assert fit.sigma_error is None
    assert fit.redshift_error is not None

    cheb_x = np.linspace(-1.0, 1.0, wave.size)

    def cost(z: float, s: float) -> float:
        return F.fit_at(z, s, wave, flux, error ** 2, fitted, small_basis,
                        np.ones_like(wave), cheb_x, 4, 4)[0]

    conditional, none = F._hessian_errors(fit.redshift, fit.sigma_kms,
                                          fit.chi2, fit.dof, cost,
                                          sigma_free=False)
    marginalized, _ = F._hessian_errors(fit.redshift, fit.sigma_kms, fit.chi2,
                                        fit.dof, cost, sigma_free=True)
    assert none is None
    assert fit.redshift_error == pytest.approx(conditional, rel=1e-12)
    # and the two really do differ here, so matching one of them is a result
    assert marginalized != pytest.approx(conditional, rel=1e-6)


def test_a_runaway_column_does_not_switch_every_bound_off() -> None:
    """`_usable`'s floor is relative to the PAIR, not to the brightest column
    in the set. Scaling it globally inverts the guard: one runaway line
    pushes the others below the floor, so the more extreme the ratio the more
    certainly the check is skipped."""
    from sedfit.backends.linear.physics import _usable

    # Halpha/Hbeta = 1.5, below the case B floor, and both are minute beside
    # the runaway column.
    fluxes = {"[OI]": 5153.0, "Halpha": 3.0, "Hbeta": 2.0}
    assert _usable(fluxes, "Halpha", "Hbeta")
    assert any(v.kind == "balmer" for v in check_ratios(fluxes))
    # A pair whose fainter member really is unmeasurable stays skipped.
    assert not _usable({"Halpha": 1.0, "Hbeta": 1e-9}, "Halpha", "Hbeta")


def test_the_ionization_ceiling_catches_airglow_read_as_a_line() -> None:
    """[OI] 6300 sits on a bright airglow line, so a fit at z ~ 0 puts the
    column straight onto the sky. No temperature or density bound sees it --
    the ratio it breaks is where the emission can come from at all."""
    from sedfit.backends.linear.physics import IONIZATION_MAXIMUM

    assert IONIZATION_MAXIMUM, "the ceiling is what catches the sky alias"
    got = check_ratios({"[OI]": 5152.97, "Halpha": 51.92, "[NII]": 97.46,
                        "Hbeta": 1.58})
    kinds = [v.kind for v in got]
    assert "ionization" in kinds
    bad = next(v for v in got if v.kind == "ionization")
    assert bad.observed == pytest.approx(5152.97 / 51.92)
    # Ordinary gas is nowhere near it.
    assert not [v for v in check_ratios({"[OI]": 4.0, "Halpha": 100.0})
                if v.kind == "ionization"]


def test_the_ionization_ceiling_survives_a_ratio_lock() -> None:
    """A lock renames [OI]6300 to the group name [OI]. A bound naming only
    one of them is disarmed by the config that locks the other, so this one
    resolves through both names."""
    locked = check_ratios({"[OI]": 500.0, "Halpha": 10.0})
    unlocked = check_ratios({"[OI]6300": 500.0, "Halpha": 10.0})
    assert [v.kind for v in locked] == ["ionization"]
    assert [v.kind for v in unlocked] == ["ionization"]
    assert locked[0].observed == pytest.approx(unlocked[0].observed)


def test_presence_catches_what_a_ratio_bound_structurally_cannot() -> None:
    """A ratio needs both lines measurable, so a denominator NNLS clamped to
    zero makes the ratio unbounded and the bound unusable at exactly the
    point it is most certainly broken. Presence has no such floor."""
    from sedfit.backends.linear.physics import check_presence

    # [OI] identified, Halpha in band and not identified.
    got = check_presence(["[OI]"], ["[OI]"], ["[OI]", "Halpha"])
    assert [v.kind for v in got] == ["absence"]
    assert got[0].lines == ("Halpha", "[OI]")
    # Unlocked line lists keep the bare column name, and the bound holds.
    assert [v.kind for v in
            check_presence(["[OI]6300"], ["[OI]6300"],
                           ["[OI]6300", "Halpha"])] == ["absence"]
    # Both identified: nothing to say, whatever the fluxes were.
    assert check_presence(["[OI]", "Halpha"], ["[OI]", "Halpha"],
                          ["[OI]", "Halpha"]) == []
    # Halpha out of band: absence is not evidence.
    assert check_presence(["[OI]"], ["[OI]"], ["[OI]"]) == []


def test_presence_needs_a_detection_not_a_positive_amplitude() -> None:
    """NNLS cannot return a negative amplitude, so a column fed pure noise
    comes back positive every time. Building the CLAIM half of a pair from
    "amplitude > 0" therefore makes the check fire on noise, which is why a
    claim takes a significance floor and an absence does not."""
    from sedfit.backends.linear.physics import check_presence

    in_band = ["[OI]", "Halpha"]
    # [OI] carries a positive amplitude but does not clear the floor.
    assert check_presence([], ["[OI]"], in_band) == []
    # Clearing it restores the report.
    got = check_presence(["[OI]"], ["[OI]"], in_band)
    assert [v.lines for v in got] == [("Halpha", "[OI]")]


def test_presence_absence_takes_the_lower_bar() -> None:
    """The two roles take different sets on purpose. A claim is a strong
    statement and takes the significance floor; so is an absence, which takes
    a hard zero. One set at the high bar would call a faint-but-real line
    missing, which is the same error in the other direction."""
    from sedfit.backends.linear.physics import check_presence

    # Halpha is faint -- present but under the floor. It is NOT absent, so
    # there is nothing incoherent about a detected [OI] beside it.
    assert check_presence(["[OI]"], ["[OI]", "Halpha"],
                          ["[OI]", "Halpha"]) == []
    # Drop Halpha to a hard zero and the report returns.
    assert [v.lines for v in
            check_presence(["[OI]"], ["[OI]"], ["[OI]", "Halpha"])] \
        == [("Halpha", "[OI]")]


def test_presence_floor_is_configurable_and_does_not_move_run_id() -> None:
    """The floor gates a REPORT and no fitted value, so a fit carrying a
    different one is the same fit. Asserted on the hash, not on the table:
    membership in EXECUTION_ONLY is the mechanism, and the identity is the
    property that has to hold.
    """
    import pytest
    from sedfit.core.fitconfig import (EXECUTION_ONLY, LINEAR_GAS_DEFAULTS,
                                       LINEAR_GAS_KEYS, hash_projection,
                                       parse_fit_config, resolve_config)
    from sedfit.core.provenance import run_id

    assert "presence_min_significance" in LINEAR_GAS_KEYS
    assert LINEAR_GAS_DEFAULTS["presence_min_significance"] == 3.0
    assert "presence_min_significance" in EXECUTION_ONLY[("linear", "gas")]

    def built(**gas):
        block = {"templates": "ssp_c3k_a", "template_pattern": "*.dat",
                 "template_wave_range": [3000.0, 10000.0],
                 "template_dv_kms": 30.0,
                 "normalize_range": [5000.0, 6000.0],
                 "z_min": 0.2, "z_max": 0.3, "z_step": 1e-3,
                 "sigma_min": 50.0, "sigma_max": 400.0, "sigma_step": 50.0,
                 "poly_order": 8, "poly_domain": [4750.0, 9350.2],
                 "poly_wave_frame": "air", "clip_sigma": None,
                 "spectrum": {"file": "s.csv"},
                 "gas": {"lines": "optical", **gas}}
        return resolve_config(
            parse_fit_config({"schema_version": 2, "backend": "linear",
                              "name": "x", "linear": block}),
            target_z_ref=None)

    assert built()["linear"]["gas"]["presence_min_significance"] == 3.0
    ids = {run_id(hash_projection(built(presence_min_significance=v)))
           for v in (1.0, 3.0, 25.0)}
    assert ids == {run_id(hash_projection(built()))}

    with pytest.raises(ValueError, match="must be positive"):
        built(presence_min_significance=-1.0)


def test_every_reported_line_maps_to_a_real_design_column() -> None:
    """`column_of` is not always a design column and `columns_of` always is.

    A ratio-BOUNDED pair spans the cone's two rays (`[OII]|lo`, `[OII]|hi`)
    while `column_of` maps each member to itself, so anything indexing a
    per-column product by `column_of` misses and the line drops out of the
    set without a word.
    """
    from sedfit.backends.linear.gas import (GasBasis, read_line_list,
                                            resolve_line_list)
    from sedfit.core.fitconfig import (LINEAR_GAS_RATIO_BOUNDED,
                                       LINEAR_GAS_RATIO_LOCKED)

    lines = read_line_list(resolve_line_list("optical"))
    basis = GasBasis(lines, sigma_kms=100.0,
                     ratio_locked=[dict(g) for g in LINEAR_GAS_RATIO_LOCKED],
                     ratio_bounded=[dict(g) for g in LINEAR_GAS_RATIO_BOUNDED])
    design = set(basis.names)

    # The trap itself: column_of does NOT always name a design column.
    assert set(basis.column_of.values()) - design

    # columns_of always does, for every line the block reports.
    for line, carriers in basis.columns_of.items():
        assert carriers, line
        assert not set(carriers) - design, (line, carriers)

    # and a bounded member resolves to BOTH rays, not to itself
    assert basis.columns_of["[OII]3727"] == ("[OII]|lo", "[OII]|hi")
    assert basis.column_of["[OII]3727"] == "[OII]3727"


def test_an_absence_is_evidence_only_where_the_line_could_have_been_seen() -> None:
    """A bound needs the brighter line at `bound` times the fainter's flux. If
    that sits under the noise at its own position, not seeing it says nothing.

    On a faint object most reports fail exactly there: the absence is real,
    and the data had no power to see the line either way.
    """
    from sedfit.backends.linear.physics import check_presence

    args = (["[OI]"], ["[OI]"], ["[OI]", "Halpha"])

    # flux-free: unchanged, and this is what every other test exercises
    assert [v.lines for v in check_presence(*args)] == [("Halpha", "[OI]")]

    # [OI] at 10 against a Halpha limit of 1: the bound needs Halpha >= 10,
    # which is 10 sigma. The data could have seen that, so absence is evidence.
    got = check_presence(*args, fluxes={"[OI]": 10.0},
                         limits={"Halpha": 1.0})
    assert [v.lines for v in got] == [("Halpha", "[OI]")]

    # the same [OI] against a limit of 5: the bound needs 10, which is 2 sigma.
    # The data could not have excluded it, so no report is made.
    assert check_presence(*args, fluxes={"[OI]": 10.0},
                          limits={"Halpha": 5.0}) == []

    # a missing limit is not an excuse to report
    assert check_presence(*args, fluxes={"[OI]": 10.0}, limits={}) == []

    # n_sigma is the knob, and it moves the boundary the way you expect
    assert check_presence(*args, fluxes={"[OI]": 10.0}, limits={"Halpha": 5.0},
                          n_sigma=1.0) != []


def test_detectability_needs_both_fluxes_and_limits_to_engage() -> None:
    """Half the information is not enough, and silently ignoring the half that
    was supplied would be worse than refusing to use it."""
    from sedfit.backends.linear.physics import check_presence

    args = (["[OI]"], ["[OI]"], ["[OI]", "Halpha"])
    # only fluxes, or only limits -> flux-free behavior, report stands
    assert check_presence(*args, fluxes={"[OI]": 10.0}) != []
    assert check_presence(*args, limits={"Halpha": 5.0}) != []


def test_channel_correlation_is_configurable_and_does_not_move_run_id() -> None:
    """rho is a property of ONE instrument and ONE reduction, so there is no
    numeric default -- a package constant would apply this cube's measurement
    to someone else's data. And it scales a reported error, not a fitted
    value, so the identity must not move.
    """
    import pytest
    from sedfit.core.fitconfig import (EXECUTION_ONLY, LINEAR_GAS_DEFAULTS,
                                       hash_projection, parse_fit_config,
                                       resolve_config)
    from sedfit.core.provenance import run_id

    assert LINEAR_GAS_DEFAULTS["channel_correlation"] is None
    assert "channel_correlation" in EXECUTION_ONLY[("linear", "gas")]

    def built(**gas):
        block = {"templates": "ssp_c3k_a", "template_pattern": "*.dat",
                 "template_wave_range": [3000.0, 10000.0],
                 "template_dv_kms": 30.0, "normalize_range": [5000.0, 6000.0],
                 "z_min": 0.2, "z_max": 0.3, "z_step": 1e-3,
                 "sigma_min": 50.0, "sigma_max": 400.0, "sigma_step": 50.0,
                 "poly_order": 8, "poly_domain": [4750.0, 9350.2],
                 "poly_wave_frame": "air", "clip_sigma": None,
                 "spectrum": {"file": "s.csv"},
                 "gas": {"lines": "optical", **gas}}
        return resolve_config(
            parse_fit_config({"schema_version": 2, "backend": "linear",
                              "name": "x", "linear": block}),
            target_z_ref=None)

    ids = {run_id(hash_projection(built(channel_correlation=v)))
           for v in (0.19, 0.209, 0.38)}
    assert ids == {run_id(hash_projection(built()))}

    # it is a correlation coefficient, and the bound is what says so
    for bad in (1.0, -1.0, 2.5):
        with pytest.raises(ValueError, match="correlation coefficient"):
            built(channel_correlation=bad)


def test_errchan_is_read_from_the_spectrum_and_never_assumed() -> None:
    """The producer declares whether the term is already in its errors.

    ERRCHAN False means the spectrum does NOT carry channel correlation and
    the term is owed by whoever combines channels -- this package. A producer
    that folds it in writes ERRCHAN True, and code hard-coding False applies
    it a second time and reports F^2, a smooth ~20% that makes nothing look
    wrong. So branch on the keyword rather than assuming either answer.
    """
    import types
    import pytest
    from sedfit.backends.linear.runner import channel_correlation_state

    def spec(errchan):
        prov = {} if errchan is None else {
            "container_error_treatment": {"err_contract": {"ERRCHAN": errchan}}}
        return types.SimpleNamespace(provenance=prov)

    def cfg(rho):
        return {"linear": {"gas": {"channel_correlation": rho}}}

    # unset -> loud, and NOT conditional on any producer's key: this fires
    # for a spectrum that declares nothing at all
    with pytest.warns(RuntimeWarning, match="not accounted for"):
        channel_correlation_state(cfg(None), spec(None))
    with pytest.warns(RuntimeWarning, match="not accounted for"):
        channel_correlation_state(cfg(None), spec(False))

    # 0.0 is a DECLARATION that it is negligible, and silences it; null is not
    channel_correlation_state(cfg(0.0), spec(None))
    channel_correlation_state(cfg(0.209), spec(False))

    # ALREADY carried upstream and supplied here too -> refuse, do not square
    with pytest.raises(ValueError, match="square of the inflation"):
        channel_correlation_state(cfg(0.209), spec(True))

    # no gas block at all is simply not this check's business
    assert channel_correlation_state({"linear": {"gas": None}}, spec(False)) is None


def test_a_moved_error_contract_key_is_loud_rather_than_silent() -> None:
    """The one producer-specific path in the package. If the block is there
    but the key has moved, the double-application guard is off -- and a guard
    that switches itself off in silence is worse than no guard, so a block
    present with an unrecognized key is loud.
    """
    import types
    import pytest
    from sedfit.backends.linear.runner import channel_correlation_state

    cfg = {"linear": {"gas": {"channel_correlation": 0.209}}}
    moved = types.SimpleNamespace(provenance={
        "container_error_treatment": {"err_contract": {"ERR_CHAN": False}}})
    with pytest.warns(RuntimeWarning, match="schema has moved"):
        channel_correlation_state(cfg, moved)

    # a spectrum that declares NOTHING is not a moved schema, and must not
    # borrow that warning -- most producers will never write the block
    silent = types.SimpleNamespace(provenance={})
    channel_correlation_state(cfg, silent)


def test_the_absorption_block_does_not_inherit_emission_ratio_locks() -> None:
    """The shipped locks are emission doublets sharing an upper level. None of
    them says anything about interstellar or wind absorption, and an
    absorption block that omits `ratio_locked` must not acquire them.

    Silent rather than wrong today -- GasBasis ignores a group naming lines
    the list does not contain -- but they enter the RESOLVED config and so
    `run_id`, which makes two identical fits carry different identities and
    the resolved config describe a fit that never happened.
    """
    from sedfit.core.fitconfig import parse_fit_config, resolve_config

    def built(**over):
        block = {"templates": "ssp_c3k_a", "template_pattern": "*.dat",
                 "template_wave_range": [3000.0, 10000.0],
                 "template_dv_kms": 30.0,
                 "normalize_range": [5000.0, 6000.0],
                 "z_min": 1.4, "z_max": 1.5, "z_step": 1e-3,
                 "sigma_min": 50.0, "sigma_max": 400.0, "sigma_step": 50.0,
                 "poly_order": 8, "poly_domain": [4750.0, 9350.2],
                 "poly_wave_frame": "air", "clip_sigma": None,
                 "spectrum": {"file": "s.csv"}}
        block.update(over)
        return resolve_config(
            parse_fit_config({"schema_version": 2, "backend": "linear",
                              "name": "x", "linear": block}),
            target_z_ref=None)["linear"]

    r = built(absorption={"lines": "interstellar_uv"}, gas={"lines": "optical"})
    assert r["absorption"]["ratio_locked"] == []
    # the GAS block keeps them -- this is an asymmetry, not a removal
    assert [g["name"] for g in r["gas"]["ratio_locked"]] == \
        ["[OIII]", "[NII]", "[OI]", "[SIII]"]
    # and omitting the key is identical to writing [], which is the whole point
    assert built(absorption={"lines": "interstellar_uv"})["absorption"] == \
        built(absorption={"lines": "interstellar_uv",
                          "ratio_locked": []})["absorption"]


def test_presence_coverage_says_whether_anything_was_testable() -> None:
    """An empty violation list means "every pair passed" and "no pair could
    be tested" identically, and nothing in it distinguishes them.

    An object with every list line out of band or short of clean channels has
    no measurable line at all and returns that same empty list, so the
    coverage has to be reported beside it.
    """
    from sedfit.backends.linear.physics import (check_presence,
                                                presence_coverage)

    # nothing detected: no pair can be tested, and no violation is possible
    cov = presence_coverage([], ["[OI]", "Halpha"], ["[OI]", "Halpha"])
    assert cov["checkable"] == 0
    assert cov["defined"] > 0
    assert check_presence([], ["[OI]", "Halpha"], ["[OI]", "Halpha"]) == []

    # a detected fainter member with its partner in band IS testable, and
    # here it passes -- same empty list, different meaning
    args = (["[OI]"], ["[OI]", "Halpha"], ["[OI]", "Halpha"])
    assert presence_coverage(*args)["checkable"] == 1
    assert check_presence(*args) == []

    # the partner out of band makes it untestable again
    assert presence_coverage(["[OI]"], ["[OI]"], ["[OI]"])["checkable"] == 0

    # and the checkable pair is named, not just counted
    assert presence_coverage(*args)["pairs"] == ["Halpha/[OI]"]


def test_an_unmeasurable_line_is_not_checkable() -> None:
    """`gas_fluxes` returns None where a column had no support, and a bound
    cannot be tested against a quantity that was not measured. Presence in
    the dict is not enough: None passes `name in fluxes` and then raises on
    comparison."""
    from sedfit.backends.linear.physics import check_ratios, check_presence

    # Both members unmeasurable, then one of each -- none of these may raise.
    for fluxes in ({"Halpha": None, "Hbeta": None},
                   {"Halpha": 10.0, "Hbeta": None},
                   {"Halpha": None, "Hbeta": 10.0},
                   {"[OIII]": None, "[OIII]4363": 5.0}):
        assert check_ratios(fluxes) == []

    # and the presence side, where a None flux is an absent measurement
    # rather than an absent line
    got = check_presence({"[OI]"}, {"[OI]"}, {"[OI]", "Halpha"},
                         fluxes={"[OI]": None}, limits={"Halpha": 1.0})
    assert isinstance(got, list)
