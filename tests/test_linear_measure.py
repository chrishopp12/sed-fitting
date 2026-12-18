"""Line measurements: is the amplitude real, and does it have a line's width?

Two statistics that a fit can pass one of and fail the other, which is the
only reason to have both. `significance` asks whether an amplitude is
distinguishable from zero. `width_ratio` asks whether the thing it is fitting
is the width of a line. A stellar continuum the basis cannot match produces a
large amplitude at a large width, and only the second question catches it.

Nothing here changes a fitted value; the goldens in test_linear_identity.py
are what guard that.
"""
from __future__ import annotations

import numpy as np
import pytest

from sedfit.backends.linear import TemplateBasis, fit_spectrum
from sedfit.backends.linear.basis import C_KMS
from sedfit.backends.linear.fitting import fit_at, measure_gas
from sedfit.backends.linear.gas import (
    GasBasis,
    read_line_list,
    resolve_line_list,
)
from test_linear_backend import (
    DV_KMS,
    NORMALIZE,
    WAVE_RANGE,
    _write_templates,
)

WAVE = np.arange(5500.0, 7000.0, 1.25)
TRUTH_Z, TRUTH_SIGMA, GAS_SIGMA = 0.3100, 250.0, 100.0
WEIGHTS = np.array([0.5, 0.0, 0.3, 0.2])


@pytest.fixture(scope="module")
def basis(tmp_path_factory):
    root = tmp_path_factory.mktemp("measure")
    return TemplateBasis(_write_templates(root), wave_range=WAVE_RANGE,
                         dv_kms=DV_KMS, normalize_range=NORMALIZE)


@pytest.fixture(scope="module")
def gas():
    return GasBasis(read_line_list(resolve_line_list("optical")),
                    sigma_kms=GAS_SIGMA)


def _fit(basis, gas, flux, error, **over):
    kwargs = dict(redshift_grid=np.linspace(0.305, 0.315, 11),
                  sigma_grid=np.array([200.0, 250.0, 300.0]),
                  poly_order=3, poly_domain=(WAVE[0], WAVE[-1]),
                  gas=gas, clip_sigma=None, errors=False,
                  # every real config declares these; without them the polish
                  # is free to step to a negative dispersion
                  sigma_bounds=(50.0, 500.0))
    kwargs.update(over)
    return fit_spectrum(WAVE, flux, error, np.ones(WAVE.size, bool), basis,
                        **kwargs)


# --------------------------------------------------------------- width_scale


def test_unit_width_scale_is_bit_identical(gas) -> None:
    """The default must not move a single bit, or every fit moves with it."""
    plain = gas.design(WAVE, TRUTH_Z)
    scaled = gas.design(WAVE, TRUTH_Z, width_scale=1.0)
    assert np.array_equal(plain, scaled)


@pytest.mark.parametrize("scale", [1.5, 2.0, 4.0])
def test_width_scale_widens_and_keeps_the_integral(gas, scale) -> None:
    """A wider column is the same flux spread over a wider profile.

    The amplitude is a line flux precisely because the column integrates to
    one, so widening must not touch the integral or the ladder would be
    comparing amplitudes in different units.
    """
    k = gas.names.index("Hbeta")
    width = np.gradient(WAVE)

    def moments(row):
        total = float((row * width).sum())
        center = float((row * WAVE * width).sum()) / total
        second = float((row * (WAVE - center) ** 2 * width).sum()) / total
        return total, np.sqrt(second)

    one, sigma_one = moments(gas.design(WAVE, TRUTH_Z)[k])
    many, sigma_many = moments(
        gas.design(WAVE, TRUTH_Z, width_scale=scale)[k])
    assert one == pytest.approx(1.0, abs=1e-6)
    assert many == pytest.approx(1.0, abs=1e-6)
    # The profile is truncated at a fixed number of half-widths, so the
    # recovered ratio is the scale to a fraction of a percent, not exactly.
    assert sigma_many / sigma_one == pytest.approx(scale, rel=2e-3)


def test_width_scale_rejects_a_nonpositive_multiple(gas) -> None:
    with pytest.raises(ValueError, match="width_scale must be positive"):
        gas.design(WAVE, TRUTH_Z, width_scale=0.0)


# ---------------------------------------------------------- model components


def test_components_sum_to_the_model_but_not_to_the_bit(basis, gas) -> None:
    """Reconstruction is faithful to a rounding, and the rounding is real.

    `nnls_fit` returns `coeffs @ (design / anorm)` while this rebuilds
    `(coeffs / anorm) @ design`. Float multiplication does not associate, so
    an equality assert here would be a false claim; the tolerance is the
    honest statement of what the reconstruction guarantees.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    error = np.full(WAVE.size, truth.mean() * 1e-3)
    fit = _fit(basis, gas, truth, error)

    parts = fit.model_components()
    assert parts is not None
    assert fit.design.shape == (basis.n_templates + gas.n_columns, WAVE.size)
    scale = np.abs(fit.model).max()
    assert np.abs(parts["total"] - fit.model).max() / scale < 1e-12
    # The split is the point: gas carries the line and nothing else.
    assert parts["gas"].max() > 0.5 * scale
    assert np.count_nonzero(parts["gas"]) < 0.1 * WAVE.size


def test_components_are_none_without_a_design(basis, gas) -> None:
    fit = _fit(basis, gas, WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA),
               np.ones(WAVE.size))
    from dataclasses import replace
    assert replace(fit, design=None).model_components() is None
    with pytest.raises(ValueError, match="needs a fit carrying"):
        replace(fit, design=None).amplitude_errors(np.ones(WAVE.size))


# ------------------------------------------------------------------- errors


def test_marginalized_errors_exceed_the_column_alone(basis, gas) -> None:
    """A line sits on a continuum free to absorb part of it.

    Ignoring that freedom is the difference between an error and a smaller
    number that looks like one, so the marginalized error must be the larger.
    """
    rng = np.random.default_rng(11)
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    k = gas.names.index("Hbeta")
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[k]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    fit = _fit(basis, gas, truth + rng.normal(0.0, error), error)

    errors, ill = fit.amplitude_errors(error)
    assert not ill
    active = fit.amplitudes > 0
    assert np.all(np.isnan(errors[~active]))
    assert np.all(errors[active] > 0)

    row = fit.calibrated_design()[len(fit.names) + k]
    alone = 1.0 / np.sqrt(((row * row / error ** 2)[fit.fitted]).sum())
    assert errors[len(fit.names) + k] > alone


# ------------------------------------------------------------------ the pair


def test_a_real_line_is_significant_at_its_own_width(basis, gas) -> None:
    rng = np.random.default_rng(3)
    k = gas.names.index("Hbeta")
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[k]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    data = truth + rng.normal(0.0, error)
    fit = _fit(basis, gas, data, error)

    # The same data the fit saw. Measuring a different realization would be
    # asking the ladder about a background the model never subtracted.
    line = measure_gas(fit, WAVE, data, error, gas,
                       np.ones(WAVE.size))["Hbeta"]
    assert line["significance"] > 20.0
    assert line["width_ratio"] == 1.0
    assert line["in_band"] and line["n_pixels"] > 3


def test_a_broad_feature_is_significant_at_the_wrong_width(basis,
                                                           gas) -> None:
    """The case the significance alone cannot catch.

    A wide bump under a line's wavelength is not a line, but NNLS will still
    give the column a large amplitude and the marginalized error will still
    call it significant. Only the ladder says the width is wrong -- which is
    the whole claim these two statistics make together.
    """
    center = gas.lines["Hbeta"] * (1.0 + TRUTH_Z)
    broad_kms = 4.0 * GAS_SIGMA
    sigma_A = center * broad_kms / C_KMS
    bump = np.exp(-0.5 * ((WAVE - center) / sigma_A) ** 2)

    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 0.25 * truth.mean() * bump
    error = np.full(WAVE.size, truth.mean() * 2e-3)
    fit = _fit(basis, gas, truth, error)

    line = measure_gas(fit, WAVE, truth, error, gas,
                       np.ones(WAVE.size))["Hbeta"]
    assert line["significance"] > 5.0, "the amplitude is real"
    assert line["width_ratio"] >= 3.0, "and the width is not a line's"
    assert line["width_significance"] > line["nominal_significance"]


def test_measurements_cover_every_column_and_flag_the_absent(basis,
                                                             gas) -> None:
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 1e-2)
    fit = _fit(basis, gas, truth, error)
    measured = measure_gas(fit, WAVE, truth, error, gas, np.ones(WAVE.size))

    assert set(measured) == set(gas.names)
    # WAVE spans 5500-7000 A, so at z = 0.31 the blue lines are outside it and
    # a column resting on nothing must say so rather than report a zero.
    assert not measured["[OII]3727"]["in_band"]
    assert measured["[OII]3727"]["width_ratio"] is None
    assert measured["Hbeta"]["in_band"]


def test_measure_gas_refuses_a_mismatched_basis(basis, gas) -> None:
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 1e-2)
    fit = _fit(basis, gas, truth, error)
    other = GasBasis({"Halpha": 6564.632}, sigma_kms=GAS_SIGMA)
    with pytest.raises(ValueError, match="rows after the templates"):
        measure_gas(fit, WAVE, truth, error, other, np.ones(WAVE.size))
    with pytest.raises(ValueError, match="must contain 1.0"):
        measure_gas(fit, WAVE, truth, error, gas, np.ones(WAVE.size),
                    width_ladder=(2.0, 3.0))


def test_the_matched_flux_keeps_the_sign_nnls_discards(basis, gas) -> None:
    """A line in absorption and a line that is absent are not the same claim.

    NNLS returns max(0, x), so both report a fitted flux of exactly zero.
    Only the unconstrained matched amplitude separates them, and separating
    them is what says an object is passive rather than merely lineless.
    """
    k = gas.names.index("Hbeta")
    column = gas.design(WAVE, TRUTH_Z)[k]
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    absorbed = truth - 15.0 * column
    error = np.full(WAVE.size, truth.mean() * 2e-3)
    fit = _fit(basis, gas, absorbed, error)

    line = measure_gas(fit, WAVE, absorbed, error, gas,
                       np.ones(WAVE.size))["Hbeta"]
    assert line["flux"] == 0.0, "the solver clamps it"
    assert line["flux_matched"] < 0.0, "the data says absorption"
    assert line["nominal_significance"] < -3.0
    assert line["significance"] is None, "there is no error on a clamped zero"

    # The same object without the absorption must NOT look absorbed, or the
    # statistic is reporting the basis rather than the data.
    plain = _fit(basis, gas, truth, error)
    quiet = measure_gas(plain, WAVE, truth, error, gas,
                        np.ones(WAVE.size))["Hbeta"]
    assert abs(quiet["nominal_significance"]) < 3.0


def test_matched_flux_agrees_with_the_fitted_one_when_unclamped(basis,
                                                                gas) -> None:
    """Where the constraint is not binding the two must not disagree much.

    They are different estimators -- one joint, one profiled at the other
    amplitudes -- so they are not equal, but a large gap on a clean injected
    line would mean the profile is measuring something else.
    """
    k = gas.names.index("Hbeta")
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[k]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    fit = _fit(basis, gas, truth, error)
    line = measure_gas(fit, WAVE, truth, error, gas,
                       np.ones(WAVE.size))["Hbeta"]
    assert line["flux_matched"] == pytest.approx(line["flux"], rel=0.05)


def test_the_ladder_shape_separates_a_peak_from_a_ramp(basis, gas) -> None:
    """A line turns over at its own width; a broad residual does not.

    The argmax alone conflates a marginal peak with a ramp that has simply
    not turned over inside the ladder, which is why the profile is reported
    whole.
    """
    k = gas.names.index("Hbeta")
    center = gas.lines["Hbeta"] * (1.0 + TRUTH_Z)
    stellar = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, stellar.mean() * 2e-3)

    line = 20.0 * gas.design(WAVE, TRUTH_Z)[k]
    peaked = measure_gas(_fit(basis, gas, stellar + line, error), WAVE,
                         stellar + line, error, gas,
                         np.ones(WAVE.size))["Hbeta"]
    assert not peaked["width_monotonic"], "a line must turn over"
    assert peaked["width_profile"][0] > peaked["width_profile"][-1]

    sigma_A = center * (4.0 * GAS_SIGMA) / C_KMS
    bump = 0.25 * stellar.mean() * np.exp(
        -0.5 * ((WAVE - center) / sigma_A) ** 2)
    ramp = measure_gas(_fit(basis, gas, stellar + bump, error), WAVE,
                       stellar + bump, error, gas,
                       np.ones(WAVE.size))["Hbeta"]
    assert ramp["width_monotonic"], "a broad residual must keep climbing"
    assert ramp["width_profile"][-1] > ramp["width_profile"][0]


def test_the_run_records_which_column_carries_each_line(gas) -> None:
    """A locked group renames its members, and a join cannot see that.

    `gas_fluxes` is keyed by COLUMN, so a consumer joining a resolved line
    list against it loses every locked member with no error -- a renamed key
    and an absent row look the same at a join. The mapping is a property of
    the fit's configuration and has to travel with the fit.
    """
    column = gas.column_of
    assert column["[OIII]4959"] == "[OIII]"
    assert column["[OIII]5007"] == "[OIII]"
    assert column["Halpha"] == "Halpha"
    # Every line in the list resolves to a column that actually exists.
    assert set(column) == set(gas.lines)
    assert set(column.values()) <= set(gas.names)


# ------------------------------------------------------- the pedestal column


def test_an_offset_reads_as_an_absence_until_the_pedestal_is_on(basis,
                                                                gas) -> None:
    """Non-negativity turns an over-subtracted background into "no continuum".

    No combination of positive templates with non-negative amplitudes has a
    negative mean, so a spectrum whose background was over-removed drives
    every stellar amplitude to exactly zero -- robustly, not marginally --
    and then reports itself as having no continuum at all. The offset is
    additive, so only an additive term can take it back out; the existing
    polynomial is multiplicative and a constant factor is exactly degenerate
    with the amplitudes it multiplies.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    offset = -1.5 * truth.mean()
    data = truth + offset

    without = _fit(basis, gas, data, error, continuum_model="multiplicative")
    assert without.stellar_basis_empty, "the solver cannot represent it"
    assert without.pedestal is None

    with_it = _fit(basis, gas, data, error, pedestal=True,
                   continuum_model="multiplicative")
    assert not with_it.stellar_basis_empty, "and now it can"
    assert with_it.pedestal == pytest.approx(offset, rel=0.05)
    assert with_it.chi2 / with_it.dof < without.chi2 / without.dof


def test_the_pedestal_is_absent_from_light_and_from_lines(basis,
                                                          gas) -> None:
    """An offset is not starlight and it is not a line.

    `stellar_amplitudes` slices to len(names) and `gas_fluxes` zips against
    gas_names, so a column appended LAST is invisible to both without either
    knowing it exists. That is why it goes last, and this is the test that
    says so.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    fit = _fit(basis, gas, truth - 1.2 * truth.mean(), error,
               pedestal=True, continuum_model="multiplicative")

    assert fit.stellar_amplitudes.size == len(fit.names)
    assert set(fit.gas_fluxes) == set(fit.gas_names)
    assert fit.pedestal not in fit.gas_fluxes.values()
    assert sum(fit.light_fractions.values()) == pytest.approx(1.0, abs=1e-9)

    parts = fit.model_components()
    assert set(parts) == {"stellar", "gas", "pedestal", "total"}
    scale = np.abs(fit.model).max()
    assert np.abs(parts["total"] - fit.model).max() / scale < 1e-12
    assert parts["pedestal"].mean() < 0.0, "the offset is negative"
    # An offset is a CONSTANT. If the polynomial reached it, this component
    # would vary across the band -- and the polynomial would be estimated
    # from a ratio with a pole in it.
    # ptp, not std: std is sqrt(mean((x-mean)**2)) and its own mean rounds,
    # so it returns machine epsilon on values that are literally identical.
    assert np.ptp(parts["pedestal"]) == 0.0
    assert parts["pedestal"][0] == pytest.approx(fit.pedestal, rel=1e-12)


def test_a_free_column_is_active_even_when_negative(basis, gas) -> None:
    """"Active" means not sitting AT a bound, not "positive".

    The conditional covariance conditions on the active set. A free column
    is never at a bound, so it is always in that set; testing it with
    `amplitude > 0` would drop it from its own error bar exactly when it is
    doing its job.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    fit = _fit(basis, gas, truth - 1.2 * truth.mean(), error,
               pedestal=True, continuum_model="multiplicative")

    assert fit.pedestal < 0.0
    errors, ill = fit.amplitude_errors(error)
    assert not ill
    assert np.isfinite(errors[-1]), "the offset must carry an error bar"
    assert errors[-1] > 0
    assert fit.lower_bounds is not None and fit.lower_bounds[-1] == -np.inf


def test_the_pedestal_costs_a_degree_of_freedom(basis, gas) -> None:
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 1e-2)
    assert (_fit(basis, gas, truth, error, continuum_model="multiplicative").dof
            - _fit(basis, gas, truth, error, pedestal=True,
                   continuum_model="multiplicative").dof) == 1


def test_measure_gas_tolerates_a_pedestal_column(basis, gas) -> None:
    """The gas block sits BETWEEN the templates and whatever follows.

    The guard checks that the gas rows are where the indexing says, not that
    nothing follows them: a column appended after the block -- an offset,
    say -- is tolerated, while a wrong count is still refused.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    fit = _fit(basis, gas, truth - 1.2 * truth.mean(), error,
               pedestal=True, continuum_model="multiplicative")
    assert fit.design.shape[0] == len(fit.names) + gas.n_columns + 1

    measured = measure_gas(fit, WAVE, truth - 1.2 * truth.mean(), error, gas,
                           np.ones(WAVE.size))
    assert set(measured) == set(gas.names)
    # Two extra rows is still wrong and must still be refused.
    from dataclasses import replace
    padded = replace(fit, design=np.vstack([fit.design,
                                            np.ones((1, WAVE.size))]))
    with pytest.raises(ValueError, match="rows after the templates"):
        measure_gas(padded, WAVE, truth, error, gas, np.ones(WAVE.size))


# ------------------------------------------- searching cheaply, measuring well


def test_a_cheaper_grid_is_the_default_when_unset(basis, gas) -> None:
    """None must mean 'the same as before', or every existing fit moves."""
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    a = _fit(basis, gas, truth, error)
    b = _fit(basis, gas, truth, error, n_poly_iter_grid=None)
    assert a.redshift == b.redshift and a.chi2 == b.chi2
    assert a.grid_n_poly_iter == b.grid_n_poly_iter


def test_the_grid_count_is_recorded_apart_from_the_fit_count(basis,
                                                             gas) -> None:
    """The two must never be differenced, so the fit has to say which is which.

    A grid chi2 from two iterations and a fitted chi2 from four are values of
    different functions. `grid_n_poly_iter` is what lets a reader of
    `chi2_grid` know it is not comparable with `chi2`.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    fit = _fit(basis, gas, truth, error, n_poly_iter=4, n_poly_iter_grid=2)
    assert fit.grid_n_poly_iter == 2


def test_a_cheap_search_finds_the_same_basin(basis, gas) -> None:
    """The search only has to put the minimum in the right place."""
    rng = np.random.default_rng(23)
    k = gas.names.index("Hbeta")
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 15.0 * gas.design(WAVE, TRUTH_Z)[k]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    data = truth + rng.normal(0.0, error)
    full = _fit(basis, gas, data, error, n_poly_iter=4)
    cheap = _fit(basis, gas, data, error, n_poly_iter=4, n_poly_iter_grid=1)
    dv = (cheap.redshift - full.redshift) / (1 + full.redshift) * C_KMS
    assert abs(dv) < 30.0, f"basin moved {dv:.1f} km/s"


def test_a_fixed_offset_rescues_an_over_subtracted_spectrum(basis,
                                                            gas) -> None:
    """The cheap half of the pedestal: subtract, do not fit.

    The non-negative basis only needs the residual to average above zero. An
    estimate wrong by tens of percent still achieves that, which is why the
    search does not need the fitted column.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    offset = -1.4 * truth.mean()
    data = truth + offset

    assert _fit(basis, gas, data, error, continuum_model="multiplicative").stellar_basis_empty
    # deliberately a POOR estimate -- 30% short of the true offset
    rough = _fit(basis, gas, data, error, pedestal_fixed=0.7 * offset,
                 continuum_model="multiplicative")
    assert not rough.stellar_basis_empty, "the basis has to come alive"
    # The claim is about the BASIN, not the fit. Thirty percent of the offset
    # is still there, so chi2 is still poor and the dispersion still rails --
    # what a crude estimate buys is a search that lands in the right place,
    # which is the only thing the search has to do.
    assert rough.redshift == pytest.approx(TRUTH_Z, abs=1e-3)
    exact = _fit(basis, gas, data, error, pedestal_fixed=offset,
                 continuum_model="multiplicative")
    assert exact.chi2 / exact.dof < rough.chi2 / rough.dof


def test_a_fixed_offset_composes_with_a_fitted_one(basis, gas) -> None:
    """Fit the correction, not the whole offset.

    Subtracting an estimate first leaves the free column measuring only what
    the estimate missed, which is a smaller and better-conditioned quantity.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    offset = -1.4 * truth.mean()
    guess = 0.7 * offset

    whole = _fit(basis, gas, truth + offset, error, pedestal=True,
                 continuum_model="multiplicative")
    part = _fit(basis, gas, truth + offset, error, pedestal=True,
                pedestal_fixed=guess, continuum_model="multiplicative")
    assert whole.pedestal == pytest.approx(offset, rel=0.05)
    assert part.pedestal == pytest.approx(offset - guess, rel=0.10)
    assert abs(part.pedestal) < abs(whole.pedestal)
    # and the two must agree on the answer
    dv = (part.redshift - whole.redshift) / (1 + whole.redshift) * C_KMS
    assert abs(dv) < 10.0


def test_channel_inflation_matches_the_nearest_neighbor_algebra() -> None:
    """F^2 = (u^T R u)/(u^T u) with R nearest-neighbor, u = row/sigma.

    The nearest-neighbor form is exact only for a correlation that reaches
    one channel and stops. An exponential form carries a tail at lag 2 and is
    a different quadratic form, so the two are not interchangeable.
    """
    import numpy as np
    from sedfit.backends.linear.fitting import channel_inflation

    x = np.arange(-20, 21) * 1.25
    ok = np.ones(x.size, bool)
    var = np.ones(x.size)
    row = np.exp(-0.5 * (x / 1.06) ** 2)

    u = row / np.sqrt(var)
    for rho in (0.05, 0.21, 0.38, 0.6):
        want = np.sqrt(1.0 + 2.0 * rho * float((u[:-1] * u[1:]).sum())
                       / float((u * u).sum()))
        assert channel_inflation(row, var, ok, rho) == pytest.approx(want)

    # no correlation is exactly no inflation, not approximately
    assert channel_inflation(row, var, ok, 0.0) == 1.0


def test_a_broad_template_is_inflated_more_than_a_narrow_one() -> None:
    """Which is why it does NOT cancel out of a ratio between two lines of
    different width, and why each width rung needs its own factor rather than
    one applied to the whole ladder."""
    import numpy as np
    from sedfit.backends.linear.fitting import channel_inflation

    x = np.arange(-60, 61) * 1.25
    ok = np.ones(x.size, bool)
    var = np.ones(x.size)
    f = [channel_inflation(np.exp(-0.5 * (x / s) ** 2), var, ok, 0.21)
         for s in (1.06, 2.5, 8.0)]
    assert f[0] < f[1] < f[2]
    assert f[0] == pytest.approx(1.138, abs=0.01)   # the MUSE LSF width


def test_a_masked_gap_does_not_manufacture_a_neighbor() -> None:
    """Adjacency is in the ORIGINAL grid. Two channels either side of a
    dropped one are not neighbors, and compacting the array before
    correlating would say they were."""
    import numpy as np
    from sedfit.backends.linear.fitting import channel_inflation

    x = np.arange(-20, 21) * 1.25
    var = np.ones(x.size)
    row = np.exp(-0.5 * (x / 1.06) ** 2)
    full = np.ones(x.size, bool)
    holed = full.copy()
    holed[x.size // 2] = False          # drop the peak channel

    assert channel_inflation(row, var, holed, 0.21) \
        < channel_inflation(row, var, full, 0.21)
    # and an entirely unused column is inert rather than an error
    assert channel_inflation(row, var, np.zeros(x.size, bool), 0.21) == 1.0


def test_channel_inflation_takes_a_per_channel_rho() -> None:
    """rho is not a constant of wavelength: sky-dominated channels and a
    clean red edge carry different values on one cube, so the scalar form
    forces a choice the data does not support.

    Each adjacent pair takes the MEAN of its two channels: the correlation
    belongs to the pair rather than to either member, and any other choice
    makes the answer depend on which way the sum is walked.
    """
    import numpy as np
    from sedfit.backends.linear.fitting import channel_inflation

    x = np.arange(-30, 31) * 1.25
    ok = np.ones(x.size, bool)
    var = np.ones(x.size)
    row = np.exp(-0.5 * (x / 1.06) ** 2)

    # a constant array reduces to the scalar EXACTLY, not approximately
    assert channel_inflation(row, var, ok, np.full(x.size, 0.209)) \
        == channel_inflation(row, var, ok, 0.209)
    assert channel_inflation(row, var, ok, np.zeros(x.size)) == 1.0

    # a ramp lands between the inflations its endpoints would give
    lo = channel_inflation(row, var, ok, 0.159)
    hi = channel_inflation(row, var, ok, 0.237)
    mid = channel_inflation(row, var, ok, np.linspace(0.159, 0.237, x.size))
    assert lo < mid < hi

    # and the pair-mean is symmetric: reversing the array and the template
    # together must give the same answer
    rho = np.linspace(0.10, 0.30, x.size)
    assert channel_inflation(row, var, ok, rho) == pytest.approx(
        channel_inflation(row[::-1], var[::-1], ok[::-1], rho[::-1]))


def test_a_pedestal_without_bounds_refuses_rather_than_doing_nothing(
        basis, gas) -> None:
    """The two flags must agree. Under NNLS the pedestal column cannot go
    negative, so `pedestal=True` alone fits nothing and returns a curve
    identical to the one without it -- a null result that looks measured."""
    n = WAVE.size
    with pytest.raises(ValueError, match="silent no-op"):
        fit_at(TRUTH_Z, TRUTH_SIGMA, WAVE, np.ones(n), np.ones(n),
               np.ones(n, bool), basis, np.ones(n),
               np.linspace(-1.0, 1.0, n), 3, 2, gas=gas,
               pedestal=True, continuum_model="multiplicative")


def test_poly_diagnostics_report_a_negative_calibration(basis, gas) -> None:
    """A throughput ratio cannot be negative, and when it is, a non-negative
    emission amplitude renders as absorption. Nothing forbids it in the
    solve, so the fit has to say so."""
    from sedfit.backends.linear.fitting import LinearFit

    n = 40
    poly = np.ones(n)
    poly[10:20] = -2.0
    fit = LinearFit(redshift=0.31, sigma_kms=200.0, chi2=1.0, dof=1,
                    amplitudes=np.ones(1), chebyshev_coefficients=np.ones(1),
                    model=np.ones(n), fitted=np.ones(n, bool), poly=poly,
                    continuum_model="multiplicative")
    assert fit.poly_min == pytest.approx(-2.0)
    assert fit.poly_fraction_negative == pytest.approx(0.25)

    healthy = LinearFit(redshift=0.31, sigma_kms=200.0, chi2=1.0, dof=1,
                        amplitudes=np.ones(1),
                        chebyshev_coefficients=np.ones(1),
                        model=np.ones(n), fitted=np.ones(n, bool),
                        poly=np.ones(n),
                        continuum_model="multiplicative")
    assert healthy.poly_min == pytest.approx(1.0)
    assert healthy.poly_fraction_negative == 0.0

    # never evaluated -- None rather than a number that reads as measured
    blind = LinearFit(redshift=0.31, sigma_kms=200.0, chi2=1.0, dof=1,
                      amplitudes=np.ones(1), chebyshev_coefficients=np.ones(1),
                      model=np.ones(n), fitted=np.ones(n, bool))
    assert blind.poly_min is None
    assert blind.poly_fraction_negative is None


# ------------------------------------------------- additive continuum model

def test_additive_polynomial_is_exactly_offset_invariant(basis, gas) -> None:
    """Adding a constant to the flux is absorbed by the polynomial's constant
    term, so the fit is unchanged -- not approximately, exactly. The
    multiplicative model cannot make a constant out of templates and has no
    such invariance."""
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    base = _fit(basis, gas, truth, error, continuum_model="additive")
    for offset in (5.0, 500.0):
        moved = _fit(basis, gas, truth + offset, error,
                     continuum_model="additive")
        assert moved.redshift == pytest.approx(base.redshift, abs=1e-12)
        assert moved.sigma_kms == pytest.approx(base.sigma_kms, abs=1e-9)
        assert moved.chi2 == pytest.approx(base.chi2, rel=1e-9)


def test_additive_refuses_a_pedestal_as_collinear(basis, gas) -> None:
    """The polynomial's constant term IS a free additive offset."""
    n = WAVE.size
    with pytest.raises(ValueError, match="redundant"):
        fit_at(TRUTH_Z, TRUTH_SIGMA, WAVE, np.ones(n), np.ones(n),
               np.ones(n, bool), basis, np.ones(n),
               np.linspace(-1.0, 1.0, n), 3, 2, gas=gas,
               pedestal=True, continuum_model="additive")


def test_additive_signed_rays_match_the_bounded_solve(basis, gas) -> None:
    """+T and -T columns under plain NNLS reproduce the free-sign answer a
    bounded solver gives, which is what buys the 2.5x."""
    from numpy.polynomial import chebyshev
    from sedfit.backends.linear.fitting import design_rows, _cheb_signed
    from sedfit.core.nnls import nnls_fit

    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    var = np.full(WAVE.size, (truth.mean() * 5e-3) ** 2)
    ok = np.ones(WAVE.size, bool)
    cheb_x = np.linspace(-1.0, 1.0, WAVE.size)
    rows = design_rows(TRUTH_Z, TRUTH_SIGMA, WAVE, ok, basis,
                       np.ones(WAVE.size), gas=gas)
    order = 4
    signed = _cheb_signed(cheb_x, order)
    plain = chebyshev.chebvander(cheb_x, order).T

    rays = nnls_fit(np.vstack([rows, signed]), truth, var, ok)[0]
    n = rows.shape[0] + order + 1
    lower = np.zeros(n)
    lower[-(order + 1):] = -np.inf
    bounded = nnls_fit(np.vstack([rows, plain]), truth, var, ok,
                       bounds=(lower, np.full(n, np.inf)))[0]
    assert rays == pytest.approx(bounded, rel=1e-9)


def test_additive_charges_the_polynomial_once_not_twice(basis, gas) -> None:
    """The +T/-T rays are one degree of freedom per pair. Charging dof by
    COLUMNS would over-charge by poly_order + 1 on every fit and understate
    every error that scales by chi2/dof."""
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    order = 4
    mult = _fit(basis, gas, truth, error, poly_order=order, clip_sigma=None)
    add = _fit(basis, gas, truth, error, poly_order=order, clip_sigma=None,
               continuum_model="additive")
    # Same data, same clip (off), same columns -- so identical dof, even
    # though the additive design carries 2*(order+1) polynomial rows.
    assert add.dof == mult.dof
    assert add.chebyshev_coefficients.size == order + 1


def test_additive_reports_no_polynomial_pathology(basis, gas) -> None:
    """`poly_min` flags an emission line rendering as absorption, which the
    additive model makes structurally impossible. Reporting the number there
    would raise an alarm on every healthy fit, since the continuum component
    goes negative wherever the data does."""
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    mult = _fit(basis, gas, truth, error, continuum_model="multiplicative")
    add = _fit(basis, gas, truth, error, continuum_model="additive")
    assert mult.poly_min is not None
    assert mult.poly_fraction_negative is not None
    assert add.poly_min is None
    assert add.poly_fraction_negative is None
    # and the curve itself is still there for anyone who wants it
    assert add.poly is not None and add.poly.size == WAVE.size


def test_model_components_partition_the_model_under_both_models(basis,
                                                                gas) -> None:
    """The keys sum to `total` -- the contract a consumer enumerating them
    relies on. Under `additive` that requires the `continuum` key, which does
    not exist under `multiplicative`."""
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    for model, extra in (("multiplicative", ()), ("additive", ("continuum",))):
        fit = _fit(basis, gas, truth, error, continuum_model=model)
        c = fit.model_components()
        assert ("continuum" in c) == bool(extra)
        parts = sum(c[k] for k in ("stellar", "gas", "pedestal") + extra)
        assert parts == pytest.approx(c["total"], rel=1e-12)
        assert c["total"][fit.fitted] == pytest.approx(
            fit.model[fit.fitted], rel=1e-9)


def test_absorption_reconstructs_more_tightly_under_the_additive_model(
        basis, gas) -> None:
    """With absorption on, the rebuilt design is one fixed-point step from the
    one solved, so the reconstruction is close rather than exact. The gap is
    what the fixed point had left to converge, and the additive model has
    nothing converging alongside it -- so it lands orders of magnitude
    tighter, comfortably clear of the 1e-4 a consumer might assert."""
    from sedfit.backends.linear.gas import GasBasis

    absb = GasBasis({"NaD": 5895.0, "Mgb": 5175.0}, sigma_kms=200.0,
                    ratio_locked=())
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    prof = absb.design(WAVE, TRUTH_Z)
    truth = truth * (1.0 - 0.3 * prof.sum(axis=0) / prof.max())
    error = np.full(WAVE.size, truth.mean() * 5e-3)

    worst = {}
    for model in ("multiplicative", "additive"):
        fit = _fit(basis, gas, truth, error, absorption=absb,
                   continuum_model=model)
        c = fit.model_components()
        keys = ("stellar", "gas", "pedestal")
        if model == "additive":
            keys = keys + ("continuum",)
        parts = sum(c[k] for k in keys)
        worst[model] = float(np.max(np.abs(parts - fit.model))
                             / np.max(np.abs(fit.model)))
    assert worst["additive"] < worst["multiplicative"]
    assert worst["additive"] < 1e-6


def test_a_line_flux_is_an_excess_and_survives_a_zero_point_shift(basis,
                                                                  gas) -> None:
    """A line flux is the excess over whatever baseline the continuum sits at,
    so adding a constant to the spectrum must not change it. The additive
    model makes that true by construction; the multiplicative one cannot,
    because no stellar template is flat, so the offset is a shape its
    continuum cannot form and the non-negative line column gets spent on it."""
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    line = gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    injected = 20.0
    truth = truth + injected * line
    error = np.full(WAVE.size, truth.mean() * 5e-3)

    add = [_fit(basis, gas, truth + off, error, continuum_model="additive")
           .gas_fluxes["Hbeta"] for off in (0.0, 500.0)]
    assert add[1] == pytest.approx(add[0], rel=1e-9)
    assert add[0] == pytest.approx(injected, rel=0.05)

    mult = [_fit(basis, gas, truth + off, error, continuum_model="multiplicative")
            .gas_fluxes["Hbeta"]
            for off in (0.0, 500.0)]
    # Not asserting HOW wrong -- only that the invariance is a property of the
    # additive model and not of the engine generally.
    assert abs(mult[1] - mult[0]) > abs(add[1] - add[0])


def test_a_negative_continuum_does_not_erase_the_line(basis, gas) -> None:
    """No non-negative combination of positive templates has a negative mean,
    so a continuum below zero drives every stellar amplitude to exactly zero.
    The model is then the gas columns alone, and a non-negative column cannot
    help fit a mostly-negative spectrum -- adding any of it costs more across
    the baseline than it buys across the line -- so the line goes to zero too.
    The additive model has a free-sign continuum and never enters that state."""
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth / float(np.median(truth)) * 100.0
    line = gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    truth = truth + 20.0 * line
    error = np.full(WAVE.size, 2.0)

    # Same spectrum, only the zero point moves, so any change is the model's.
    high = _fit(basis, gas, truth, error, continuum_model="additive")
    low = _fit(basis, gas, truth - 250.0, error, continuum_model="additive")
    assert low.gas_fluxes["Hbeta"] == pytest.approx(
        high.gas_fluxes["Hbeta"], rel=1e-9)
    assert low.gas_fluxes["Hbeta"] > 0.0

    sunk = _fit(basis, gas, truth - 250.0, error, continuum_model="multiplicative")
    assert not (sunk.stellar_amplitudes > 0).any()
    assert sunk.gas_fluxes["Hbeta"] == 0.0


def test_the_width_ladder_carries_the_model_s_own_row_scale(basis,
                                                            gas) -> None:
    """The ladder rebuilds the line at other widths, so it applies the same
    scale `calibrated_design` does. Under `additive` the polynomial IS the
    continuum rather than a factor near unity, so multiplying by it filters
    against a template the fit never used: the ladder then decays from its
    first rung instead of turning over, and `flux_matched_error` shrinks by
    the continuum level.

    `flux_error` and `flux_matched_error` are one-sigma amplitude errors by
    two routes -- the active-set covariance and the matched filter -- so on a
    clean isolated line they agree to well within a factor of two.
    """
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * gas.design(WAVE, TRUTH_Z)[gas.names.index("Hbeta")]
    error = np.full(WAVE.size, truth.mean() * 5e-3)

    for model in ("multiplicative", "additive"):
        fit = _fit(basis, gas, truth, error, continuum_model=model)
        measured = measure_gas(fit, WAVE, truth, error, gas,
                               np.ones_like(WAVE))["Hbeta"]
        ratio = measured["flux_matched_error"] / measured["flux_error"]
        assert 0.5 < ratio < 2.0, (
            f"{model}: flux_matched_error is {ratio:.3g}x flux_error, so the "
            f"ladder filtered against a differently scaled row")
        assert measured["width_ratio"] == 1.0, (
            f"{model}: a line at the fitted width peaks at its own rung")


def test_out_of_band_absorption_costs_no_extra_passes(basis, gas) -> None:
    """The rest-UV interstellar lines leave the band below z ~ 1.03, and an
    out-of-band profile is identically zero -- rebuilding it from the
    continuum returns the same zeros. Iterating there reproduces the first
    solve exactly, so the additive path must not pay for it: most survey
    evaluations are in that state."""
    from sedfit.backends.linear.gas import GasBasis
    from sedfit.backends.linear.fitting import fit_at

    # 2344 A rest sits at 2600 A observed here -- far below the grid.
    absb = GasBasis({"FeII2344": 2344.2, "FeII2600": 2600.2},
                    sigma_kms=150.0, ratio_locked=())
    n = WAVE.size
    flux = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    # redshift, sigma, wave, flux, var, fitted, basis, transmission, cheb_x,
    # poly_order -- n_iter follows and is what this test varies.
    args = (TRUTH_Z, TRUTH_SIGMA, WAVE, flux, np.ones(n), np.ones(n, bool),
            basis, np.ones(n), np.linspace(-1.0, 1.0, n), 4)
    kw = dict(gas=gas, absorption=absb, continuum_model="additive")
    one = fit_at(*args, 1, **kw)
    many = fit_at(*args, 8, **kw)
    assert one[0] == many[0]
    assert np.array_equal(one[1], many[1])


def test_absorption_iterations_stop_when_they_stop_moving(basis, gas) -> None:
    """`n_poly_iter` is a CEILING under the additive model, not a quota. An
    object whose absorption settles early pays for what it used, so the cap
    can be raised without every object paying for it -- and raising it must
    not change the answer."""
    from sedfit.backends.linear.gas import GasBasis
    from sedfit.backends.linear.fitting import fit_at

    # In band at this redshift, so the fixed point has real work to do.
    absb = GasBasis({"NaD": 5895.0, "Mgb": 5175.0}, sigma_kms=200.0,
                    ratio_locked=())
    n = WAVE.size
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    prof = absb.design(WAVE, TRUTH_Z)
    truth = truth * (1.0 - 0.3 * prof.sum(axis=0) / prof.max())
    args = (TRUTH_Z, TRUTH_SIGMA, WAVE, truth, np.ones(n), np.ones(n, bool),
            basis, np.ones(n), np.linspace(-1.0, 1.0, n), 4)
    kw = dict(gas=gas, absorption=absb, continuum_model="additive")

    settled = fit_at(*args, 4, **kw)[0]
    for cap in (8, 16, 64):
        assert fit_at(*args, cap, **kw)[0] == settled
    # and one pass is genuinely not enough, or the test proves nothing
    assert fit_at(*args, 1, **kw)[0] != settled


def test_dropping_age_forbidden_rows_changes_nothing(basis, gas) -> None:
    """A row the age limit zeroes contributes nothing, so removing it from
    the matrix the solver sees cannot change the answer. Only the dense
    algebra shrinks, and dof still charges for the declared columns, so
    trial redshifts stay comparable.

    THE AMPLITUDES ARE BIT-IDENTICAL; CHI-SQUARE IS NOT, QUITE. Summing a
    matrix of a different shape reorders the reduction, so chi2 moves in its
    last bits -- measured at 2 ulp here and 2.8e-16 relative on the shipped
    basis. Asserting equality on it would be a false claim about float
    arithmetic rather than a check on this code."""
    from sedfit.backends.linear.fitting import fit_at, _solve_dropping
    from sedfit.core.nnls import nnls_fit

    n = WAVE.size
    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    var = np.full(n, (truth.mean() * 5e-3) ** 2)
    ok = np.ones(n, bool)
    rows = basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA).copy()
    forbidden = np.zeros(rows.shape[0], bool)
    forbidden[::2] = True                      # zero out every other template
    rows[forbidden] = 0.0
    keep = ~forbidden

    zeroed = nnls_fit(rows, truth, var, ok)
    dropped = _solve_dropping(rows, truth, var, ok, None, keep)
    assert dropped[0] == pytest.approx(zeroed[0], rel=1e-13)
    assert np.array_equal(dropped[1], zeroed[1])
    assert dropped[1].size == rows.shape[0]    # full length, zeros restored

    # An age constraint needs declared ages, and this fixture's templates
    # carry none -- so the integrated path is covered by the goldens, and
    # what is asserted here is the substitution the age limit relies on.
    with pytest.raises(ValueError, match="tage"):
        fit_at(TRUTH_Z, TRUTH_SIGMA, WAVE, truth, np.ones(n), ok, basis,
               np.ones(n), np.linspace(-1.0, 1.0, n), 4, 2, gas=gas,
               max_age_gyr=1e9)


def test_an_out_of_band_line_reports_none_not_a_number(basis) -> None:
    """A column whose design row is identically zero has no gradient, so the
    solver leaves its amplitude wherever it likes and the model is the same
    either way. The value is undetermined, not small -- the same line at the
    same redshift came back 0.000 under one continuum model and 16546 under
    another, both contributing exactly nothing."""
    from sedfit.backends.linear.gas import GasBasis

    # 3727 A rest sits below the grid at this redshift; Hbeta is inside it.
    lines = {"[OII]3727": 3727.092, "Hbeta": 4862.683}
    gas = GasBasis(lines, sigma_kms=100.0, ratio_locked=())
    rows = gas.design(WAVE, TRUTH_Z)
    assert rows[gas.names.index("[OII]3727")].max() == 0.0     # out of band
    assert rows[gas.names.index("Hbeta")].max() > 0.0

    truth = WEIGHTS @ basis.design(WAVE, TRUTH_Z, TRUTH_SIGMA)
    truth = truth + 20.0 * rows[gas.names.index("Hbeta")]
    error = np.full(WAVE.size, truth.mean() * 5e-3)
    for model in ("multiplicative", "additive"):
        fit = _fit(basis, gas, truth, error, continuum_model=model)
        fluxes = fit.gas_fluxes
        assert fluxes["[OII]3727"] is None, model
        assert fluxes["Hbeta"] is not None and fluxes["Hbeta"] > 0.0, model
