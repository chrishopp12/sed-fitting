"""
fitting.py

Linear Spectral Fit -- NNLS Amplitudes, Chebyshev Continuum, (z, sigma)
---------------------------------------------------------

    F(lambda) = Cheb(lambda; c) * T(lambda) * sum_k a_k B_k(lambda; z, sigma)

`a_k >= 0` by NNLS; `c` by fixed-point alternation with that solve; `(z, sigma)`
by coarse grid then Nelder-Mead. Deterministic, no priors, no sampler.

Requirements:
    numpy, scipy
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial import chebyshev
from scipy.optimize import minimize

from sedfit.backends.linear.basis import C_KMS, TemplateBasis
from sedfit.backends.linear.gas import GasBasis
from sedfit.backends.linear.physics import check_ratios, velocity_floor_kms
from sedfit.core.nnls import nnls_fit

if TYPE_CHECKING:
    from sedfit.backends.linear.lsf import LineSpread

# Amplitude of the template sum below which a pixel is dropped from the
# Chebyshev refit, as a fraction of that sum's median over the fitted pixels.
_POLY_FLOOR = 0.1
# Relative chi2 change at which the additive model's absorption fixed point is
# called converged. Tight enough that two trial redshifts converging to
# different depths stay comparable to far better than any delta_chi2 that
# decides between them.
_ABSORPTION_TOL = 1e-8

# Nelder-Mead works in (z, sigma/1e4) so one xatol serves both axes; the
# default 5% simplex would move z off the grid-scan basin entirely.
_SIGMA_SCALE = 1e4
_SIMPLEX_DZ = 3e-4
_SIMPLEX_DSIGMA = 15.0

# Coarse-pass defaults. The continuum polynomial does not need to be
# converged to decide which basin the redshift is in, and the sigma grid buys
# nothing there.
_Z_STEP_COARSE = 1.5e-3
_N_POLY_ITER_COARSE = 1
_WINDOW_STEPS = 10

# Coarse steps per gas line width. An emission line is narrower than any
# stellar feature by an order of magnitude, so a step sized against the LOSVD
# walks straight past it: at two widths off center the column takes no
# amplitude and the true redshift stops looking special, while a line aliased
# onto a different transition elsewhere is hit exactly. Half a step must stay
# inside one width.
_COARSE_GAS_WIDTHS = 2.0

# Velocity separation below which two grid minima are one basin. A threshold
# on dz alone would be a different criterion at each end of the grid.
_MINIMUM_DV_KMS = 1000.0
# Leading candidates the age limit re-scores; see scan_spectrum.
_RESCORE_MAX = 10


@dataclass(frozen=True)
class Minimum:
    """One distinct local minimum of a grid scan's chi-square profile."""

    redshift: float
    sigma_kms: float
    chi2: float
    delta_chi2: float


def rank_minima(redshift_grid: np.ndarray, sigma_grid: np.ndarray,
                chi2_grid: np.ndarray, *, dv_kms: float = _MINIMUM_DV_KMS
                ) -> list[Minimum]:
    """Distinct local minima of the chi-square profile, best first.

    Parameters
    ----------
    redshift_grid : np.ndarray
        The scanned redshifts, increasing.
    sigma_grid : np.ndarray
        The scanned velocity dispersions, one per row of `chi2_grid`.
    chi2_grid : np.ndarray
        Chi-square over (sigma, redshift).
    dv_kms : float
        Velocity separation below which two minima are one basin.
        [default: 1000.0]

    Returns
    -------
    minima : list[Minimum]
        Ranked by chi-square, each `delta_chi2` measured from the best.
    """
    redshift_grid = np.asarray(redshift_grid, float)
    sigma_grid = np.asarray(sigma_grid, float)
    chi2_grid = np.atleast_2d(np.asarray(chi2_grid, float))
    profile = chi2_grid.min(axis=0)
    at_sigma = chi2_grid.argmin(axis=0)

    # Strict on the left, so a flat run marks only the point that descends
    # into it rather than every point along it.
    local = np.zeros(profile.size, bool)
    if profile.size > 1:
        local[1:-1] = ((profile[1:-1] < profile[:-2])
                       & (profile[1:-1] <= profile[2:]))
        local[0] = profile[0] < profile[1]
        local[-1] = profile[-1] < profile[-2]
    # A wholly flat profile marks nothing, so the winner is forced in.
    local[profile.argmin()] = True

    kept: list[Minimum] = []
    best = profile.min()
    for index in np.flatnonzero(local)[np.argsort(profile[local],
                                                  kind="stable")]:
        redshift = float(redshift_grid[index])
        if any(abs(redshift - m.redshift) / (1.0 + m.redshift)
               <= dv_kms / C_KMS for m in kept):
            continue
        kept.append(Minimum(redshift=redshift,
                            sigma_kms=float(sigma_grid[at_sigma[index]]),
                            chi2=float(profile[index]),
                            delta_chi2=float(profile[index] - best)))
    return kept


@dataclass(frozen=True)
class LinearFit:
    """One converged fit."""

    redshift: float
    sigma_kms: float
    chi2: float
    dof: int
    amplitudes: np.ndarray
    chebyshev_coefficients: np.ndarray
    model: np.ndarray
    fitted: np.ndarray
    redshift_error: float | None = None
    sigma_error: float | None = None
    n_clipped: int = 0
    sigma_pinned: bool = False
    names: list[str] = field(default_factory=list)
    gas_names: list[str] = field(default_factory=list)
    gas_report: list = field(default_factory=list)
    absorption_names: list[str] = field(default_factory=list)
    redshift_grid: np.ndarray | None = None
    sigma_grid: np.ndarray | None = None
    chi2_grid: np.ndarray | None = None
    minima: list[Minimum] = field(default_factory=list)
    grid_n_poly_iter: int | None = None
    design: np.ndarray | None = None
    poly: np.ndarray | None = None
    continuum_model: str = "additive"
    lower_bounds: np.ndarray | None = None
    pedestal_fixed: float = 0.0

    @property
    def delta_chi2(self) -> float | None:
        """Chi-square separation from the best grid minimum to the next.

        None when the grid holds fewer than two distinct minima. A
        discriminant, not a probability: the variance is diagonal and a
        spectrum is thousands of correlated channels.
        """
        return self.minima[1].delta_chi2 if len(self.minima) > 1 else None

    @property
    def stellar_amplitudes(self) -> np.ndarray:
        """The leading amplitudes, one per template; gas columns follow."""
        return self.amplitudes[:len(self.names)]

    @property
    def light_fractions(self) -> dict[str, float]:
        """Stellar amplitudes as fractions of their sum, zeros dropped.

        Gas columns are excluded: they carry a line flux, not a share of a
        continuum normalized over `normalize_range`.

        THE DENOMINATOR IS THE TEMPLATE SUM, NOT THE OBJECT'S LIGHT, and
        under `additive` those differ a lot: the polynomial carries most of
        the continuum there, so these are fractions of the part the templates
        explain rather than of the galaxy. Under `multiplicative` the
        templates supply the whole continuum by construction, so the two
        readings coincide.
        """
        amplitudes = self.stellar_amplitudes
        total = float(amplitudes.sum())
        if total <= 0:
            return {}
        return {name: float(a / total)
                for name, a in zip(self.names, amplitudes) if a > 0}

    @property
    def gas_fluxes(self) -> dict[str, float | None]:
        """Line fluxes, in the fit's flux unit times Angstrom, zeros kept.

        A ratio-bounded pair reports its two MEMBERS, recombined from the two
        cone rays that carry them; every other column reports itself.

        **None where the line is out of band.** A column whose design row is
        identically zero has no gradient, so the solver may leave its
        amplitude anywhere it likes and the model is the same either way --
        the number is not small, it is UNDETERMINED. Reporting it as a flux
        invites a consumer to read an arbitrary value as a measurement, and
        `v > 0` selects it.

        This is not the same as a fitted zero, which the solver CHOSE and
        which already means three things -- absent, below the noise, or in
        absorption. None is a fourth state: not measurable here at all.
        """
        amps = self.amplitudes[len(self.names):]
        live = self._gas_in_band()
        if not self.gas_report:
            return {name: (float(a) if ok else None)
                    for name, a, ok in zip(self.gas_names, amps, live)}
        return {name: (float(sum(w * amps[k] for k, w in terms))
                       if all(live[k] for k, _ in terms) else None)
                for name, terms in self.gas_report}

    def _gas_in_band(self) -> np.ndarray:
        """Which gas columns have any support on the fitted channels.

        Read from the DESIGN the fit actually solved, not from a wavelength
        comparison -- a line just off the edge, one behind a fully masked
        region, and one the basis never built all reduce to the same thing:
        a row that cannot move the model.
        """
        n_gas = len(self.gas_names)
        if not n_gas:
            return np.zeros(0, bool)
        if self.design is None:
            return np.ones(n_gas, bool)
        start = len(self.names)
        rows = self.design[start:start + n_gas]
        used = np.asarray(self.fitted, bool)
        return np.asarray(np.abs(rows[:, used]).max(axis=1) > 0.0)

    @property
    def poly_min(self) -> float | None:
        """Lowest value the calibration polynomial takes over the fitted
        channels, or None if it was never evaluated.

        **None under `additive`.** There the polynomial multiplies nothing,
        so its sign reaches no column and the pathology this reports cannot
        occur: the continuum component simply goes negative wherever the data
        does, which on an over-subtracted spectrum is a large fraction of the
        channels. The curve itself stays in `poly` for anyone who wants it.

        A NEGATIVE POLYNOMIAL IS NOT ITSELF WRONG. It absorbs continuum
        shape the template basis could not fit as well as flux calibration,
        and on an over-subtracted spectrum a negative multiplier is how a
        non-negative basis represents a negative continuum.

        It is reported because of what it does to the GAS columns. A line
        contributes `poly * G * a` with `G >= 0` and `a >= 0`, so wherever
        the polynomial is negative an emission column renders as absorption
        while `gas_fluxes` still reports the positive amplitude -- the
        catalog number and the drawn model then disagree in sign. Unity
        means the polynomial was left alone rather than fitted.
        """
        m = self._poly_fitted()
        return None if m is None else float(m.min())

    @property
    def poly_fraction_negative(self) -> float | None:
        """Fraction of the fitted channels where the polynomial is negative.

        `poly_min` alone understates the damage: a single deep excursion and
        half the spectrum inverted read the same in a minimum.
        """
        m = self._poly_fitted()
        return None if m is None else float((m < 0.0).mean())

    def _poly_fitted(self) -> np.ndarray | None:
        if self.poly is None or self.continuum_model == "additive":
            return None
        used = np.asarray(self.fitted, bool)
        m = self.poly[used] if used.any() else np.asarray(self.poly, float)
        return m if m.size else None

    @property
    def absorption_depths(self) -> dict[str, float]:
        """Fraction of the continuum each interstellar column removes.

        Unit-peak columns, so the value is the depth at line center. 1.0 is a
        black core; above 1 the model would go negative, which the solve does
        not forbid and which is worth reading as a warning about the
        continuum rather than as a measurement.
        """
        start = len(self.names) + len(self.gas_names)
        return {name: float(a) for name, a in
                zip(self.absorption_names, self.amplitudes[start:])}

    @property
    def has_pedestal(self) -> bool:
        """Whether one free-sign additive column follows the gas rows."""
        return (self.amplitudes.size - len(self.names)
                - len(self.gas_names) - len(self.absorption_names)) == 1

    def calibrated_design(self) -> np.ndarray:
        """`design` with the polynomial applied where it belongs.

        Every source row is multiplied; a pedestal row is not, because the
        model is `poly * source + pedestal`. This has to agree with `fit_at`
        exactly or a reconstruction here will not reproduce the model that
        was fitted.

        Under `additive` the polynomial multiplies NOTHING -- it is a
        component beside the rows, not a factor on them -- so the design is
        returned untouched and the polynomial is added by whoever assembles
        the model.
        """
        if self.continuum_model == "additive":
            return self.design
        out = self.design * self.poly[None, :]
        if self.has_pedestal:
            out[-1] = self.design[-1]
        return out

    @property
    def pedestal_total(self) -> float:
        """Everything removed from the data plus everything fitted back.

        `pedestal_fixed` came out of the flux before the fit; `pedestal` is
        what the free column then found on top of it. Only their sum is the
        offset the spectrum actually carried, and only this property knows
        both.
        """
        return self.pedestal_fixed + (self.pedestal or 0.0)

    @property
    def pedestal(self) -> float | None:
        """The fitted additive offset, or None when the fit carried none.

        SIGNED, and that is the point: an over-subtracted background is
        negative. It is not light, so it is deliberately absent from
        `light_fractions`, and it is not a line, so it is absent from
        `gas_fluxes`.
        """
        return float(self.amplitudes[-1]) if self.has_pedestal else None

    @property
    def stellar_basis_empty(self) -> bool:
        """NNLS gave every stellar template zero amplitude.

        A state, not an error: the spectrum has no continuum this basis can
        represent, which for an over-subtracted background is the correct
        answer rather than a failed one. Any dispersion or light fraction
        reported alongside it is meaningless.
        """
        return not bool((self.stellar_amplitudes > 0).any())

    @property
    def physics_violations(self) -> list:
        """Physical bounds the fitted line set does not respect.

        Derived from `gas_fluxes`, so it changes no fitted value and an
        empty list means nothing was CHECKABLE, not that all is well.
        """
        # None is handled inside `check_ratios` rather than filtered here, so
        # a consumer calling that function directly gets the same semantics.
        return check_ratios(self.gas_fluxes)

    @property
    def velocity_floor_kms(self) -> float | None:
        """Worst rest-wavelength floor among the lines carrying flux.

        This fit weights every line alike, so a velocity from it cannot beat
        its worst-known line.
        """
        return velocity_floor_kms(
            [n for n, f in self.gas_fluxes.items()
             if f is not None and f > 0])

    def model_components(self) -> dict[str, np.ndarray] | None:
        """Stellar, gas and total model over all pixels.

        THE KEYS PARTITION THE MODEL AND THEY SUM TO `total`. That is the
        contract; a consumer that enumerates them explicitly should read this
        list rather than assume one.

        `pedestal` IS EVERY ROW AFTER THE GAS BLOCK, which is the absorption
        columns AND a fitted pedestal together, not a pedestal alone. Under
        `additive` a pedestal is refused as collinear with the polynomial's
        constant term, so that key carries absorption and nothing else while
        still being called `pedestal`.

        `continuum` APPEARS ONLY UNDER `additive`, where the polynomial is a
        component in its own right rather than a factor already folded into
        the rows. A consumer that sums a FIXED list of keys and checks the
        residual against `total` will fail on every object under that model
        until it includes this one -- which is the right failure, since the
        alternative is drawing a model missing its continuum.

        None when the fit was built without `design`. `total` reproduces
        `model` to within a rounding of the amplitude renormalization, not to
        the bit: `nnls_fit` returns `coeffs @ (design / anorm)` while this is
        `(coeffs / anorm) @ design`, and float multiplication does not
        associate.
        """
        if self.design is None or self.poly is None:
            return None
        n, g = len(self.names), len(self.gas_names)
        scaled = self.calibrated_design()
        stellar = self.amplitudes[:n] @ scaled[:n]
        gas = (self.amplitudes[n:n + g] @ scaled[n:n + g] if g
               else np.zeros_like(stellar))
        offset = (self.amplitudes[n + g:] @ scaled[n + g:]
                  if scaled.shape[0] > n + g else np.zeros_like(stellar))
        if self.continuum_model == "additive":
            # The polynomial is a component in its own right here, not a
            # factor already folded into the rows, so the total needs it
            # explicitly. `pedestal` stays the amplitude rows beyond the gas
            # block (absorption, and nothing else -- a fitted pedestal is
            # refused under this model as collinear with the constant term).
            return {"stellar": stellar, "gas": gas, "pedestal": offset,
                    "continuum": self.poly,
                    "total": stellar + gas + offset + self.poly}
        return {"stellar": stellar, "gas": gas, "pedestal": offset,
                "total": stellar + gas + offset}

    def amplitude_errors(self, error: np.ndarray
                         ) -> tuple[np.ndarray, bool]:
        """Marginalized 1-sigma errors on the amplitudes, nan where inactive.

        NNLS has no covariance of its own, but CONDITIONAL on the active set
        it is ordinary least squares over those columns, so the active block
        of `inv(A W A.T)` is the covariance to quote. Marginalizing rather
        than taking each column alone is the point: a narrow line sits on a
        continuum that is free to absorb part of it, and an error computed
        without that freedom is too small.

        Conditioning on the active set is itself an approximation -- the set
        was chosen by the same data -- and the polynomial's own freedom is
        not propagated at all. Both are why the threshold on any significance
        built from this belongs to an empirical null and not to a table.

        Returns (errors, ill_conditioned).
        """
        if self.design is None or self.poly is None:
            raise ValueError("amplitude_errors needs a fit carrying `design`")
        out = np.full(self.amplitudes.shape, np.nan)
        # Active means NOT SITTING AT A BOUND, which is only the same as
        # "positive" when every lower bound is zero. A free column is never
        # at one, so it is always in the free set -- and `> -inf` is exactly
        # that test, which is why the general form needs no special case.
        lower = (np.zeros_like(self.amplitudes) if self.lower_bounds is None
                 else np.asarray(self.lower_bounds, float))
        active = self.amplitudes > lower
        if not active.any():
            return out, False
        scaled = self.calibrated_design()[active][:, self.fitted]
        weighted = scaled / np.asarray(error, float)[self.fitted][None, :]
        normal = weighted @ weighted.T
        ill = False
        try:
            covariance = np.linalg.inv(normal)
        except np.linalg.LinAlgError:
            covariance, ill = np.linalg.pinv(normal), True
        variance = np.diag(covariance)
        # A degenerate active set -- two templates the data cannot tell apart
        # -- makes the normal matrix singular to numerical precision without
        # raising, and the pseudo-inverse it falls back on reports the
        # minimum-norm answer, which UNDERSTATES the error.
        if not ill and (not np.all(np.isfinite(variance))
                        or np.any(variance <= 0)):
            covariance, ill = np.linalg.pinv(normal), True
            variance = np.diag(covariance)
        out[active] = np.sqrt(np.clip(variance, 0.0, None))
        return out, ill


@dataclass(frozen=True)
class SpectrumScan:
    """A coarse blind pass and the refined fit it selected.

    The coarse chi-square lives here and the final one in `fit`, never in a
    shared field: they come from different `n_poly_iter` and differencing
    them is meaningless.
    """

    fit: LinearFit
    redshift_grid: np.ndarray
    sigma_kms: float
    chi2_grid: np.ndarray
    z_step: float = _Z_STEP_COARSE
    minima: list[Minimum] = field(default_factory=list)
    n_poly_iter: int = _N_POLY_ITER_COARSE

    @property
    def delta_chi2(self) -> float | None:
        """Coarse separation from the winning basin to the next distinct one.

        The blind scan's confidence statistic: a catastrophic redshift is a
        minimum-selection failure, which the fit's own error cannot express.
        """
        return self.minima[1].delta_chi2 if len(self.minima) > 1 else None


def _chebyshev_domain(wave: np.ndarray,
                      domain: tuple[float, float]) -> np.ndarray:
    middle = 0.5 * (domain[0] + domain[1])
    half = 0.5 * (domain[1] - domain[0])
    return (wave - middle) / half


def design_rows(redshift: float, sigma_kms: float, wave_vac: np.ndarray,
                fitted: np.ndarray, basis: TemplateBasis,
                transmission: np.ndarray, *, gas: GasBasis | None = None,
                lsf: LineSpread | None = None, gas_width_scale: float = 1.0,
                pedestal: bool = False, n_absorption: int = 0) -> np.ndarray:
    """The design matrix at one (z, sigma), before the polynomial.

    `gas_width_scale` widens the line columns only, leaving the stellar rows
    and the amplitudes alone. It is a measurement hook: a column fit at a
    width the data does not have still takes an amplitude, so the way to ask
    what width the data prefers is to offer it others.

    `pedestal` appends one row of ones for an additive offset, and it is
    appended AFTER the transmission multiply because an over-subtracted
    background never passed through the atmosphere -- it is an arithmetic
    residue of the extraction, not source light. The polynomial does still
    multiply it, which makes the column slowly varying rather than exactly
    constant; that is more freedom than the term needs and costs nothing,
    since the polynomial sits within a few parts in ten thousand of unity.

    The row goes LAST, which is what keeps `stellar_amplitudes` and
    `gas_fluxes` correct without either of them knowing it exists: one
    slices to `len(names)` and the other zips against `gas_names`, and a zip
    stops at the shorter sequence.

    `n_absorption` reserves that many ZERO rows between the gas block and a
    pedestal. They are filled inside the fixed point rather than here,
    because an interstellar line removes a fraction of the STELLAR CONTINUUM
    and the continuum is what is being solved for. Reserving them keeps the
    design's shape independent of the trial redshift and of whether any line
    is in band, so chi-square stays comparable across a scan.

    Returns (n_templates + n_gas + n_absorption + pedestal, npix).
    """
    rows = basis.design(wave_vac, redshift, sigma_kms, check=fitted,
                        lsf=lsf)
    if gas is not None:
        # The stellar rows take the DIFFERENCE against the library's own
        # width; an analytic line carries no resolution, so it takes the
        # whole instrument kernel.
        rows = np.vstack([rows, gas.design(
            wave_vac, redshift,
            lsf_sigma_kms=None if lsf is None else lsf.data_sigma_kms,
            width_scale=gas_width_scale)])
    rows = rows * transmission[None, :]
    if n_absorption:
        rows = np.vstack([rows, np.zeros((n_absorption, rows.shape[1]))])
    if pedestal:
        rows = np.vstack([rows, np.ones((1, rows.shape[1]))])
    return rows


def _absorption_profiles(absorption: GasBasis | None, wave_vac: np.ndarray,
                         redshift: float, lsf: LineSpread | None
                         ) -> np.ndarray | None:
    """Unit-PEAK absorption profiles, or None when the block is absent.

    UNIT PEAK, not unit integral: the amplitude is then the fraction of the
    continuum removed at line center, which is bounded by 1 on physical
    grounds and is the number a saturated line reports.
    """
    if absorption is None or not absorption.n_columns:
        return None
    profiles = absorption.design(
        wave_vac, redshift,
        lsf_sigma_kms=None if lsf is None else lsf.data_sigma_kms)
    peak = profiles.max(axis=1)
    live = peak > 0
    profiles[live] /= peak[live, None]
    return profiles


def converged_design(redshift: float, sigma_kms: float, wave_vac: np.ndarray,
                     fitted: np.ndarray, basis: TemplateBasis,
                     transmission: np.ndarray, amplitudes: np.ndarray, *,
                     gas: GasBasis | None = None,
                     lsf: LineSpread | None = None,
                     pedestal: bool = False,
                     absorption: GasBasis | None = None,
                     max_age_gyr: float | None = None,
                     poly: np.ndarray | None = None) -> np.ndarray:
    """The design `fit_at` solved against, rebuilt from the converged fit.

    `design_rows` alone is not that design. It RESERVES the absorption rows
    and leaves them zero -- they are filled inside the fixed point from the
    stellar solution -- and it knows nothing about `max_stellar_age`, which
    zeroes template rows after the call. A design missing either cannot
    reconstruct the model, and the failure is silent whenever the row counts
    happen to broadcast.

    WITH ABSORPTION ON THIS IS NOT BIT-IDENTICAL to the last design solved,
    and cannot be. The absorption column is a fraction of the continuum, so
    the fixed point solves against the rows built from the PREVIOUS
    amplitudes while this rebuilds from the FINAL ones -- one step apart, and
    the gap is however far the fixed point converged. The gap is wider under
    `multiplicative`, where the polynomial is still converging alongside it.
    A consumer checking a reconstruction against `model` needs a tolerance,
    not equality. With absorption off, both are exact.
    """
    n_abs = 0 if absorption is None else absorption.n_columns
    rows = design_rows(redshift, sigma_kms, wave_vac, fitted, basis,
                       transmission, gas=gas, lsf=lsf, pedestal=pedestal,
                       n_absorption=n_abs)
    if max_age_gyr is not None:
        rows[:basis.n_templates][basis.older_than(max_age_gyr)] = 0.0
    if n_abs:
        profiles = _absorption_profiles(absorption, wave_vac, redshift, lsf)
        at = basis.n_templates + (0 if gas is None else gas.n_columns)
        continuum = (np.asarray(amplitudes, float)[:basis.n_templates]
                     @ rows[:basis.n_templates])
        if poly is not None:
            # An ADDITIVE polynomial is part of the continuum an interstellar
            # line absorbs from, and most of it. Omitting it here rebuilds a
            # design that disagrees with the one `fit_at` solved, and reports
            # a depth wrong by the ratio of full to stellar continuum.
            continuum = continuum + np.asarray(poly, float)
        rows[at:at + n_abs] = -continuum[None, :] * profiles
    return rows


def _solve_dropping(design: np.ndarray, flux: np.ndarray, var: np.ndarray,
                    fitted: np.ndarray,
                    bounds: tuple[np.ndarray, np.ndarray] | None,
                    keep: np.ndarray | None
                    ) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve without the rows `keep` excludes, and return FULL-LENGTH
    amplitudes with zeros where they were.

    A row that is identically zero contributes nothing, so removing it
    cannot change chi-square or any surviving amplitude. What it does change
    is the dense algebra, which scales with the column count whether or not
    a column can be used.

    The amplitudes come back full length because every index downstream --
    `stellar_amplitudes`, `gas_fluxes`, the absorption block, dof -- counts
    positions in the DECLARED design, not in whatever subset happened to be
    solvable at this redshift. Returning the short vector would silently
    shift all of them.
    """
    if keep is None or keep.all():
        return nnls_fit(design, flux, var, fitted, bounds=bounds)
    small = None if bounds is None else (bounds[0][keep], bounds[1][keep])
    chi2, short, model = nnls_fit(design[keep], flux, var, fitted,
                                  bounds=small)
    amps = np.zeros(design.shape[0], float)
    amps[keep] = short
    return chi2, amps, model


def _cheb_signed(cheb_x: np.ndarray, poly_order: int) -> np.ndarray:
    """The Chebyshev basis as NON-NEGATIVE columns, `+T_m` then `-T_m`.

    An additive polynomial needs a free sign, and a free sign is the
    non-negative span of its two rays -- the same construction
    `gas.ratio_bounded` uses for a cone. Splitting keeps the plain NNLS path
    rather than switching to `lsq_linear`'s slower bounded solve for an
    identical answer.

    At most one ray of a pair can be active, since the two are exactly
    collinear, so the active set stays well defined for
    `LinearFit.amplitude_errors`. The PAIR is one degree of freedom, not
    two, which `fit_spectrum` has to remember when it charges dof.
    """
    basis = chebyshev.chebvander(cheb_x, poly_order).T
    return np.vstack([basis, -basis])


def _fit_at_additive(rows: np.ndarray, flux: np.ndarray, var: np.ndarray,
                     fitted: np.ndarray, cheb_x: np.ndarray,
                     poly_order: int, n_iter: int, basis: TemplateBasis,
                     profiles: np.ndarray | None, absorb_at: int,
                     n_abs: int, too_old: np.ndarray | None,
                     pedestal: bool, keep: np.ndarray | None = None
                     ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """One additive-continuum solve: `templates + gas + absorption + Cheb`.

    The polynomial is columns in the same system as the amplitudes rather
    than a factor applied to them, so nothing alternates and the answer is
    the same whether this is a coarse pass or a final fit. Absorption is the
    one exception: its column is a fraction of the fitted continuum, so it
    needs the continuum before it can be built, and only then does this
    iterate.

    The absorption column scales by the FULL continuum -- templates AND
    polynomial. Under this model the polynomial carries most of the
    continuum, so scaling by the stellar part alone reports a depth wrong by
    that ratio while chi-square stays where it was: nothing in the fit
    quality would show it.
    """
    signed = _cheb_signed(cheb_x, poly_order)
    n_poly = signed.shape[0]
    n_src = rows.shape[0]
    # Iterate only when an absorption column can actually MOVE. The rest-UV
    # interstellar lines leave the band below z ~ 1.03, and an out-of-band
    # profile is identically zero -- rebuilding it from the continuum returns
    # the same zeros, so every extra pass reproduces the first one exactly.
    # Nothing else here needs a second solve, so this is the difference
    # between one solve and `n_iter` of them on every evaluation whose
    # absorption is out of band, which at survey redshifts is most of them.
    live = bool(n_abs) and bool(np.any(profiles))
    passes = n_iter if live else 1
    amps = coefficients = model = None
    chi2 = previous = np.inf
    wide = None if keep is None else np.concatenate(
        [keep, np.ones(n_poly, bool)])
    for _ in range(max(passes, 1)):
        design = np.vstack([rows, signed])
        chi2, full, model = _solve_dropping(design, flux, var, fitted,
                                            None, wide)
        half = n_poly // 2
        coefficients = full[n_src:n_src + half] - full[n_src + half:]
        amps = full[:n_src]
        if not live:
            break
        # STOP WHEN IT HAS STOPPED MOVING, and take `n_iter` as a ceiling
        # rather than a quota. An object whose absorption settles in two
        # rounds pays for two; one that needs more gets more, up to the cap.
        # That decouples what is ALLOWED from what is SPENT, so the ceiling
        # can be raised without every object paying for it.
        #
        # The tolerance is on chi2 because that is the quantity a scan
        # compares across trial redshifts, and it stays far below any
        # difference that decides between them. A LOOSE tolerance here would
        # make two candidates incomparable by however differently they
        # happened to converge.
        if abs(chi2 - previous) <= _ABSORPTION_TOL * max(abs(chi2), 1.0):
            break
        previous = chi2
        continuum = (amps[:basis.n_templates] @ rows[:basis.n_templates]
                     + chebyshev.chebval(cheb_x, coefficients))
        rows[absorb_at:absorb_at + n_abs] = -continuum[None, :] * profiles
    if too_old is not None:
        amps[:basis.n_templates][too_old] = 0.0
    return chi2, amps, coefficients, model


def fit_at(redshift: float, sigma_kms: float, wave_vac: np.ndarray,
           flux: np.ndarray, var: np.ndarray, fitted: np.ndarray,
           basis: TemplateBasis, transmission: np.ndarray,
           cheb_x: np.ndarray, poly_order: int, n_iter: int, *,
           gas: GasBasis | None = None,
           lsf: LineSpread | None = None, pedestal: bool = False,
           bounds: tuple[np.ndarray, np.ndarray] | None = None,
           max_age_gyr: float | None = None,
           absorption: GasBasis | None = None,
           continuum_model: str = "additive"
           ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Chebyshev/NNLS fixed point at one (z, sigma).

    `pedestal` and `bounds` MUST AGREE, and `pedestal=True` alone reads as
    sufficient when it is not: with `bounds=None` the solve is NNLS, the
    pedestal column is held non-negative, and it cannot fit the
    over-subtracted background it exists for. That is a silent no-op, so it
    raises here instead. `fit_spectrum` builds the pair correctly; a direct
    caller must free the last column itself, or bound it deliberately if a
    one-sided pedestal is what it wants.

    Gas columns follow the stellar rows in the amplitude vector and multiply
    through the Chebyshev like every other row, which is correct rather than
    incidental: the polynomial corrects the data's flux calibration, and that
    affects lines and continuum alike.

    A pedestal column does NOT, and the model is `poly * source + pedestal`
    rather than `poly * (source + pedestal)`. An over-subtracted background
    is an arithmetic residue of the extraction; it never went through the
    calibration the polynomial corrects. The distinction is not cosmetic:
    the polynomial is estimated from `flux / star`, and a negative offset
    inside `star` drives that ratio through a pole wherever the model
    crosses zero, which is exactly where a continuum-free spectrum lives.

    Returns (chi2, amplitudes, chebyshev coefficients, model over all pixels).
    """
    if continuum_model == "additive" and pedestal:
        raise ValueError(
            "pedestal=True is redundant under continuum_model='additive': "
            "the polynomial's constant term IS a free additive offset, so "
            "the two would be exactly collinear. Drop the pedestal.")
    if continuum_model == "multiplicative" and pedestal and bounds is None:
        raise ValueError(
            "pedestal=True with bounds=None is a silent no-op: the solve is "
            "NNLS and the pedestal column cannot go negative, which is the "
            "sign an over-subtracted background needs. Pass bounds whose "
            "lower entry for the last column is -inf, as fit_spectrum does.")
    n_abs = 0 if absorption is None else absorption.n_columns
    rows = design_rows(redshift, sigma_kms, wave_vac, fitted, basis,
                       transmission, gas=gas, lsf=lsf, pedestal=pedestal,
                       n_absorption=n_abs)
    profiles = _absorption_profiles(absorption, wave_vac, redshift, lsf)
    absorb_at = basis.n_templates + (0 if gas is None else gas.n_columns)
    too_old = None
    keep = None
    if max_age_gyr is not None:
        # Zeroed AND dropped. Zeroing keeps the declared design's shape, so
        # every index downstream still means what it meant and dof still
        # charges for the columns the model declares -- chi-square stays
        # comparable across trial redshifts that allow different numbers of
        # templates. Dropping then removes the zeros from the matrix the
        # SOLVER sees, which cannot change the answer (a zero column
        # contributes nothing) and does not have to pay for them.
        #
        # Bounding the amplitude instead would not do: a bound of (0, 0) is
        # degenerate for `lsq_linear`, and switching solvers to express it
        # would move every other amplitude at the same time.
        too_old = basis.older_than(max_age_gyr)
        rows[:basis.n_templates][too_old] = 0.0
        keep = np.ones(rows.shape[0], bool)
        keep[:basis.n_templates][too_old] = False
    coefficients = np.zeros(poly_order + 1)
    coefficients[0] = 1.0
    poly = np.ones_like(flux)
    chi2, amps, model = np.inf, None, None
    n_source = rows.shape[0] - int(pedestal)

    if continuum_model == "additive":
        return _fit_at_additive(rows, flux, var, fitted, cheb_x, poly_order,
                                n_iter, basis, profiles, absorb_at, n_abs,
                                too_old, pedestal, keep)

    def calibrated(p: np.ndarray) -> np.ndarray:
        out = rows * p[None, :]
        if pedestal:
            out[-1] = rows[-1]
        return out

    for _ in range(n_iter):
        chi2, amps, model = _solve_dropping(calibrated(poly), flux, var,
                                            fitted, bounds, keep)
        star = amps[:n_source] @ rows[:n_source]
        if n_abs:
            # An interstellar line removes a fraction of the continuum it sits
            # on, so the column IS the continuum times the profile. Rebuilding
            # it from the current stellar solution makes the term
            # multiplicative in effect while staying linear in its own
            # amplitude, and it is identically zero when the stellar basis is
            # empty -- which is why this cannot fire on a continuum-free
            # object the way a free additive column would.
            rows[absorb_at:absorb_at + n_abs] = -(
                amps[:basis.n_templates] @ rows[:basis.n_templates]
            )[None, :] * profiles
        good = fitted & (star > _POLY_FLOOR * np.median(star[fitted]))
        # NNLS can zero the ENTIRE basis, and it does so robustly rather than
        # marginally: no non-negative combination of positive templates has a
        # negative or zero mean, so a spectrum whose background was
        # over-subtracted drives every amplitude to exactly 0. This is not
        # exotic -- a continuum-free population scatters symmetrically about
        # zero, so roughly half of it lands there, and during a blind scan
        # most trial redshifts put no line under the gas columns either.
        # `pedestal=True` addresses the first of those; the guards below
        # cover the second and a basis that is empty for any other reason.
        #
        # `good` is a backstop: the polynomial is solved directly and nothing
        # divides by the model, so on a healthy fit it excludes no pixels.
        # A polynomial needs poly_order + 1 points; with fewer, there is no
        # continuum to correct and the honest move is to leave it alone.
        # The polynomial corrects a CONTINUUM. With no stellar amplitude
        # there is no continuum to correct, and the pixels that survive the
        # floor are the emission lines alone -- a few clustered windows of a
        # wide domain. Fitting order-8 to those and evaluating it everywhere
        # extrapolates by four orders of magnitude. Leave the polynomial at
        # whatever it was; the gas columns still fit the lines, which is the
        # whole of what such a spectrum has to offer.
        if not bool((amps[:basis.n_templates] > 0).any()):
            break
        if int(good.sum()) <= poly_order:
            break
        # The offset comes out of the data before the polynomial is asked
        # to explain it, or the fit attributes a term that is not source
        # light to the flux calibration.
        source = flux if not pedestal else flux - amps[-1]
        # flux = poly(x) * star is LINEAR in the coefficients, so it is
        # solved directly rather than by fitting the ratio flux/star with
        # weight star/sigma. The two minimize the same sum -- the weight
        # cancels the division exactly -- but the ratio form puts a POLE
        # wherever star approaches zero and needs `good` and `_POLY_FLOOR`
        # to fence it off. Nothing here divides by the model, so a model
        # that crosses zero is handled by construction rather than by a
        # guard, and pixels where the model is small carry small weight on
        # their own.
        rms = np.sqrt(var)
        vander = chebyshev.chebvander(cheb_x, poly_order) * (star / rms
                                                             )[:, None]
        coefficients = np.linalg.lstsq(vander[good], (source / rms)[good],
                                       rcond=None)[0]
        poly = chebyshev.chebval(cheb_x, coefficients)
    chi2, amps, model = _solve_dropping(calibrated(poly), flux, var, fitted,
                                        bounds, keep)
    if too_old is not None:
        # A zeroed row carries no gradient, so NNLS leaves its amplitude at
        # zero already. This makes that a guarantee rather than a property of
        # the solver, because the value is reported as a light fraction.
        amps[:basis.n_templates][too_old] = 0.0
    return chi2, amps, coefficients, model


def _polish(redshift: float, sigma_kms: float,
            cost: Callable[[float, float], float],
            sigma_bounds: tuple[float, float] | None = None
            ) -> tuple[float, float, float]:
    """Nelder-Mead from one grid point, optionally held to a sigma range.

    The redshift is left unbounded: its range is a search window the minimum
    may legitimately sit just outside, and `TemplateBasis.design` already
    refuses an excursion that leaves the template grid. A dispersion range is
    a declared physical bound, and unbounded the simplex will walk out of it.
    """
    start = [redshift, sigma_kms / _SIGMA_SCALE]
    simplex = np.array([start,
                        [redshift + _SIMPLEX_DZ, sigma_kms / _SIGMA_SCALE],
                        [redshift,
                         (sigma_kms + _SIMPLEX_DSIGMA) / _SIGMA_SCALE]])
    bounds = None
    if sigma_bounds is not None:
        low, high = (bound / _SIGMA_SCALE for bound in sigma_bounds)
        bounds = [(-np.inf, np.inf), (low, high)]
        # Starting outside a declared bound means nothing, and scipy would
        # only warn and clip. It cannot happen through a config, whose grid
        # is generated from the same two numbers.
        start[1] = min(max(start[1], low), high)
        simplex[:, 1] = np.clip(simplex[:, 1], low, high)
    result = minimize(lambda u: cost(u[0], u[1] * _SIGMA_SCALE), start,
                      method="Nelder-Mead", bounds=bounds,
                      options=dict(initial_simplex=simplex, xatol=3e-6,
                                   fatol=0.05, maxiter=400))
    return result.x[0], result.x[1] * _SIGMA_SCALE, float(result.fun)


def _hessian_errors(redshift: float, sigma_kms: float, chi2_min: float,
                    dof: int, cost: Callable[[float, float], float], *,
                    sigma_free: bool = True
                    ) -> tuple[float | None, float | None]:
    """Symmetric 1-sigma errors from the (z, sigma) curvature, chi2/dof scaled.

    Not a delta-chi-square profile bound: this inverts the finite-difference
    Hessian, so the errors are symmetric by construction.

    `sigma_free` is False for either of two reasons, and the math is the
    same for both: the dispersion does not enter the model at all (an empty
    stellar basis), or it is held at a bound. In both cases sigma is not a
    free parameter, so the redshift error is the CONDITIONAL one at that
    fixed dispersion rather than the marginalized one, and no dispersion
    error is reported.

    **The two errors are different quantities and `sigma_pinned` says which
    one a fit carries.** A marginalized error is the larger, because it
    charges for not knowing sigma; a conditional error answers "given this
    sigma, how well is z determined". Do not pool them across objects
    without saying so.

    Either error comes back None where the curvature cannot support a
    number, which is a statement and not a failure.
    """
    dz, ds = 2e-5, 4.0
    fzz = (cost(redshift + dz, sigma_kms) - 2 * chi2_min
           + cost(redshift - dz, sigma_kms)) / dz ** 2
    scale = np.sqrt(max(chi2_min / dof, 1.0))
    if not sigma_free:
        # Two ways to get here. With an empty stellar basis, sigma broadens
        # the STELLAR templates and the gas columns carry their own fixed
        # width, so chi2 is EXACTLY independent of sigma -- fss and fzs are
        # zero to machine precision and the 2x2 is singular rather than
        # ill-conditioned. With sigma at a bound, fss is a second difference
        # at a NON-extremum: its sign is set by rounding, and the marginalized
        # error it produces is `conditional / sqrt(1 - fzs^2/(fzz*fss))`,
        # which is unbounded as that fraction approaches 1 and too TIGHT
        # whenever fss comes back negative. Either way sigma is not free, so
        # the redshift error is the 1x1 problem.
        #
        # The 1x1 needs the same two guards the 2x2 below gets from
        # np.linalg.inv and its positive-diagonal check, and for the same
        # reasons. fzz <= 0 means the reported point is not a minimum in z, so
        # its curvature describes no extremum and sqrt returns nan -- which
        # reaches fit.json as a bare NaN token that is not valid JSON. fzz == 0
        # is reachable and is not exotic: with the stellar basis empty AND no
        # gas line in band at the trial redshift the model is identically zero,
        # chi2 is the same number at all three points, and the second
        # difference is exactly 0.0. An over-subtracted, line-free spectrum is
        # precisely that, and a continuum-free population puts a large fraction
        # of itself there.
        if not (np.isfinite(fzz) and fzz > 0.0):
            return None, None
        return float(np.sqrt(2.0 / fzz) * scale), None
    fss = (cost(redshift, sigma_kms + ds) - 2 * chi2_min
           + cost(redshift, sigma_kms - ds)) / ds ** 2
    fzs = (cost(redshift + dz, sigma_kms + ds)
           - cost(redshift + dz, sigma_kms - ds)
           - cost(redshift - dz, sigma_kms + ds)
           + cost(redshift - dz, sigma_kms - ds)) / (4 * dz * ds)
    hessian = 0.5 * np.array([[fzz, fzs], [fzs, fss]])
    try:
        covariance = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        # A pseudo-inverse would return numbers, and they would be artifacts
        # of the pseudo-inverse rather than measurements.
        return None, None
    # A negative diagonal means the reported point is not a minimum along
    # that axis, so its curvature describes no extremum. Reporting None is
    # the honest form; taking the square root would emit a RuntimeWarning
    # and return nan, which reaches fit.json as a bare NaN token that is not
    # valid JSON.
    return tuple(float(np.sqrt(covariance[i, i]) * scale)
                 if covariance[i, i] > 0 else None for i in (0, 1))


def fit_spectrum(wave_vac: np.ndarray, flux: np.ndarray, error: np.ndarray,
                 fitted: np.ndarray, basis: TemplateBasis, *,
                 redshift_grid: np.ndarray, sigma_grid: np.ndarray,
                 poly_order: int, poly_domain: tuple[float, float],
                 transmission: np.ndarray | None = None,
                 poly_wave: np.ndarray | None = None,
                 n_poly_iter: int = 4, clip_sigma: float | None = 4.0,
                 errors: bool = True, gas: GasBasis | None = None,
                 lsf: LineSpread | None = None,
                 sigma_bounds: tuple[float, float] | None = None,
                 minima_dv_kms: float = _MINIMUM_DV_KMS,
                 pedestal: bool = False,
                 n_poly_iter_grid: int | None = None,
                 pedestal_fixed: float | None = None,
                 age_limit: Callable[[float], float] | None = None,
                 absorption: GasBasis | None = None,
                 continuum_model: str = "additive") -> LinearFit:
    """Grid, polish, optionally clip and refit, and return the converged fit.

    `sigma_bounds` holds the Nelder-Mead polish to a declared dispersion
    range; None leaves it unbounded, which is what the grid alone does. A fit
    that comes back against a bound reports `sigma_pinned`, because a clamped
    dispersion is a different claim from a fitted one and its Hessian error
    describes a curvature the bound overrode.

    `n_poly_iter_grid` is the Chebyshev iteration count for the SEARCH --
    the grid and the polish that walks it -- where `n_poly_iter` is the count
    for the fits that produce the reported numbers. None makes them equal.
    The split exists because searching and measuring want different things:
    the search needs a surface whose minimum is in the right place, the
    measurement needs a converged fixed point, and the first is far cheaper
    than the second. The polish takes the GRID's count deliberately -- a
    polish minimizing a different function from the one the grid sampled can
    walk away from the minimum the grid found.

    `pedestal_fixed` subtracts a constant from the data before anything else.
    It is not a model term and costs nothing: a spectrum whose background was
    over-removed only has to average above zero for the non-negative basis to
    work at all, and an estimate accurate to tens of percent achieves that. It
    composes with `pedestal`, which then measures the RESIDUAL offset the
    estimate left behind, better conditioned for being small.

    `pedestal` adds one free-sign additive column for an over-subtracted
    background. It is off by default and adds nothing when off. When on, the
    solve moves from NNLS to bounded least squares, which is the same
    algorithm with the bound relaxed on that one column.

    The term exists because non-negativity turns an OFFSET into an ABSENCE:
    no combination of positive templates with non-negative amplitudes has a
    negative mean, so a spectrum whose background was over-removed drives
    every stellar amplitude to exactly zero and reports itself as having no
    continuum. The multiplicative polynomial cannot absorb it -- a constant
    factor is exactly degenerate with the amplitudes it multiplies -- so the
    cure has to be additive.

    `poly_wave` is the wavelength scale the multiplicative Chebyshev is built
    on, defaulting to `wave_vac`. It is a free choice -- the polynomial is a
    smooth function of any monotonic coordinate -- but it is not a neutral one:
    the same fit run on air rather than vacuum wavelengths returns different
    amplitudes.
    """
    if pedestal_fixed is not None:
        flux = np.asarray(flux, float) - float(pedestal_fixed)
    var = np.asarray(error, float) ** 2
    fitted = np.asarray(fitted, bool).copy()
    if n_poly_iter_grid is None:
        n_poly_iter_grid = n_poly_iter
    if transmission is None:
        transmission = np.ones_like(flux)
    cheb_x = _chebyshev_domain(
        wave_vac if poly_wave is None else np.asarray(poly_wave, float),
        poly_domain)

    n_gas = 0 if gas is None else gas.n_columns
    n_abs = 0 if absorption is None else absorption.n_columns
    # Must equal design_rows' row count exactly. It feeds TWO things -- the
    # bounds array and dof -- and they fail differently: bounds raises from
    # lsq_linear, dof does not, so a term missing here overstates dof on
    # every fit and understates the errors that scale by chi2/dof, silently.
    n_columns = basis.n_templates + n_gas + n_abs + int(pedestal)
    lower = np.zeros(n_columns)
    bounds = None
    if pedestal:
        lower[-1] = -np.inf
        bounds = (lower, np.full(n_columns, np.inf))

    def limit(z: float) -> float | None:
        return None if age_limit is None else float(age_limit(z))

    def cost(z: float, s: float) -> float:
        return fit_at(z, s, wave_vac, flux, var, fitted, basis, transmission,
                      cheb_x, poly_order, n_poly_iter_grid, gas=gas, lsf=lsf,
                      pedestal=pedestal, bounds=bounds,
                      max_age_gyr=limit(z), absorption=absorption,
                      continuum_model=continuum_model)[0]

    grid = np.empty((len(sigma_grid), len(redshift_grid)))
    best = (np.inf, float(redshift_grid[0]), float(sigma_grid[0]))
    for i, sigma in enumerate(sigma_grid):
        for j, redshift in enumerate(redshift_grid):
            chi2 = cost(float(redshift), float(sigma))
            grid[i, j] = chi2
            if chi2 < best[0]:
                best = (chi2, float(redshift), float(sigma))
    redshift, sigma = _polish(best[1], best[2], cost, sigma_bounds)[:2]

    chi2, amps, coefficients, model = fit_at(
        redshift, sigma, wave_vac, flux, var, fitted, basis, transmission,
        cheb_x, poly_order, n_poly_iter, gas=gas, lsf=lsf,
        pedestal=pedestal, bounds=bounds, max_age_gyr=limit(redshift),
        absorption=absorption, continuum_model=continuum_model)

    n_clipped = 0
    if clip_sigma is not None:
        residual = (flux - model) / np.sqrt(var)
        clip = fitted & (np.abs(residual) > clip_sigma)
        n_clipped = int(clip.sum())
        if n_clipped:
            fitted &= ~clip
            redshift, sigma = _polish(redshift, sigma, cost,
                                      sigma_bounds)[:2]
            chi2, amps, coefficients, model = fit_at(
                redshift, sigma, wave_vac, flux, var, fitted, basis,
                transmission, cheb_x, poly_order, n_poly_iter, gas=gas,
                lsf=lsf, pedestal=pedestal, bounds=bounds,
                max_age_gyr=limit(redshift), absorption=absorption,
                continuum_model=continuum_model)

    # Every amplitude counts, not the active ones, so gas columns lower dof
    # on every fit -- including those with no line flux, and so do the
    # absorption columns and the pedestal when they are present.
    # The polynomial costs poly_order + 1 either way. Under `additive` it
    # enters as 2 * (poly_order + 1) COLUMNS -- the +T and -T rays of each
    # free-sign coefficient -- but a pair is one degree of freedom, not two,
    # and at most one of its rays can be active. Counting columns there would
    # over-charge dof on every fit and understate every error that scales by
    # chi2/dof, silently.
    dof = int(fitted.sum()) - (2 + poly_order + 1 + n_columns)
    pinned = False
    if sigma_bounds is not None:
        edge = 1e-9 * max(abs(sigma_bounds[1]),
                          sigma_bounds[1] - sigma_bounds[0])
        pinned = bool(sigma <= sigma_bounds[0] + edge
                      or sigma >= sigma_bounds[1] - edge)
    stellar_empty = not bool((amps[:basis.n_templates] > 0).any())
    z_err = s_err = None
    if errors:
        # A dispersion held at a bound is not free, so the redshift error is
        # the CONDITIONAL one at that fixed dispersion. Marginalizing needs a
        # curvature in sigma, and there is none: chi2 is still descending
        # when the bound stops it.
        z_err, s_err = _hessian_errors(redshift, sigma, chi2, dof, cost,
                                       sigma_free=not (stellar_empty
                                                       or pinned))
    return LinearFit(redshift=float(redshift), sigma_kms=float(sigma),
                     chi2=float(chi2), dof=dof, amplitudes=amps,
                     chebyshev_coefficients=coefficients, model=model,
                     fitted=fitted, redshift_error=z_err, sigma_error=s_err,
                     n_clipped=n_clipped, sigma_pinned=pinned,
                     names=list(basis.names),
                     gas_names=[] if gas is None else list(gas.names),
                     gas_report=[] if gas is None else list(gas.report),
                     absorption_names=([] if absorption is None
                                       else list(absorption.names)),
                     redshift_grid=np.asarray(redshift_grid, float),
                     sigma_grid=np.asarray(sigma_grid, float), chi2_grid=grid,
                     minima=rank_minima(redshift_grid, sigma_grid, grid,
                                        dv_kms=minima_dv_kms),
                     grid_n_poly_iter=n_poly_iter_grid,
                     # Rebuilt from the converged parameters rather than
                     # carried out of fit_at, so no returned value changes.
                     # chebval on the identity coefficients is exactly ones,
                     # so this reproduces the poly of every branch, including
                     # the two that break before the first chebfit.
                     design=converged_design(
                         redshift, sigma, wave_vac, fitted, basis,
                         transmission, amps, gas=gas, lsf=lsf,
                         pedestal=pedestal, absorption=absorption,
                         max_age_gyr=limit(redshift),
                         poly=(chebyshev.chebval(cheb_x, coefficients)
                               if continuum_model == "additive" else None)),
                     poly=chebyshev.chebval(cheb_x, coefficients),
                     continuum_model=continuum_model,
                     lower_bounds=None if bounds is None else lower,
                     pedestal_fixed=0.0 if pedestal_fixed is None
                     else float(pedestal_fixed))


_WIDTH_LADDER = (1.0, 1.5, 2.0, 3.0, 4.0)


def channel_inflation(row: np.ndarray, var: np.ndarray, ok: np.ndarray,
                      rho: float | np.ndarray) -> float:
    """How much a matched filter's quoted error understates it, given
    nearest-neighbor channel correlation `rho`.

    The filter treats channels as independent, so it quotes
    `sqrt(sum u_i^2)` with `u = row / sigma`. The true spread is
    `sqrt(u^T R u)`, and for a correlation that reaches one channel and
    stops, `u^T R u = sum u_i^2 + 2 rho sum u_i u_{i+1}`. This returns their
    ratio, so multiply an error by it or divide a significance.

    ADJACENCY IS IN THE ORIGINAL GRID, not in the surviving channels: `u` is
    zeroed where the fit did not use a channel, so a pair straddling a masked
    gap contributes nothing rather than pretending two separated channels
    were neighbors.

    ONLY the nearest neighbor: a correlation reaching further is not
    modeled and would need the full quadratic form. Measure rho for the
    instrument and reduction in hand; it is not a constant of nature.

    `rho` MUST be the correlation along the WAVELENGTH axis between adjacent
    CHANNELS of one spectrum. A SPATIAL correlation between adjacent pixels
    is a different quantity of the same shape and dtype, and passing one here
    is wrong twice over: it is not the term a matched filter over channels
    needs, and a producer that reports it has usually already folded it into
    the flux errors, so applying it again double-counts. Nothing in this
    signature can tell the two apart. Confirm the axis with whoever produced
    the array.

    `rho` may be a SCALAR or a PER-CHANNEL array, because it is not a
    constant of wavelength either. Given an array, each adjacent pair takes
    the mean of its two channels -- the correlation belongs to the PAIR, not
    to either member, and any other choice makes the answer depend on which
    way the sum is walked. A constant array reduces to the scalar case
    exactly.

    A BROAD TEMPLATE IS INFLATED MORE THAN A NARROW ONE, so this does not
    cancel out of a ratio between two lines of different width, and it tilts
    the width ladder toward its broad rungs unless each rung carries its own.
    """
    rho = np.asarray(rho, float)
    if not np.isfinite(rho).all() or not np.any(rho):
        return 1.0
    good = ok & np.isfinite(var) & (var > 0)
    u = np.where(good, np.asarray(row, float)
                 / np.sqrt(np.where(good, var, 1.0)), 0.0)
    diag = float((u * u).sum())
    if diag <= 0:
        return 1.0
    pair = rho if rho.ndim == 0 else 0.5 * (rho[:-1] + rho[1:])
    cross = float((pair * u[:-1] * u[1:]).sum())
    return float(np.sqrt(max(1.0 + 2.0 * cross / diag, 0.0)))


def _row_scale(fit: LinearFit) -> np.ndarray | float:
    """The factor a source row carries in the model, by continuum model.

    `calibrated_design` applies this to the design; a measurement that
    rebuilds a row at some other width has to apply the same rule or it
    filters against a template the fit never used.
    """
    return 1.0 if fit.continuum_model == "additive" else fit.poly


def _template_trough(row: np.ndarray, stellar: np.ndarray) -> float | None:
    """How deep the stellar model already dips at this line, or None.

    The core and the flanks are taken from the COLUMN'S OWN profile rather
    than a fixed window, so the baseline scales with the line's width instead
    of assuming one.
    """
    w = np.abs(np.asarray(row, float))
    if not w.size or w.max() <= 0:
        return None
    u = w / w.max()
    core, flank = u > 0.5, (u > 1e-3) & (u < 0.05)
    if not core.any() or flank.sum() < 3:
        return None
    base = float(np.median(stellar[flank]))
    if base == 0.0 or not np.isfinite(base):
        return None
    return float(1.0 - np.median(stellar[core]) / base)


def measure_absorption(fit: LinearFit, flux: np.ndarray, error: np.ndarray, *,
                       channel_correlation: float = 0.0) -> dict[str, dict]:
    """Per-column absorption measurements. Reports; changes no fitted value.

    `measure_gas` cannot do this. It indexes the amplitudes at
    `n_stellar + k`, which is the GAS block's offset, and it rebuilds each
    column from `gas.design`. An absorption column is not that shape: it is
    `-(fitted stellar continuum) * unit-peak profile`, so it exists only in
    the design the fit converged on and cannot be rebuilt from a line list
    alone.

    **READ `template_depth` BEFORE `depth`.** A column measures what the
    TEMPLATES LEFT OVER, and it can only deepen -- so where the basis already
    carries the transition there is no headroom and the column reports
    nothing. Absent and already-modeled are indistinguishable in `depth`
    alone: both give 0.0, and both can give a negative significance when the
    basis overshoots. Mg II 2796/2803 are stellar resonance lines as well as
    interstellar ones, so a scaled-solar SSP basis already puts a deep trough
    there and those columns clamp at zero; Fe II 2344-2600 is the opposite
    case, which no such basis reproduces.

    Which transitions the basis carries is a property OF THE BASIS, so this
    cannot be settled by curating the line list -- a different template set
    draws a different set of troughs. It has to be reported per fit.

    **`depth` is a FRACTION OF THE CONTINUUM, not a significance**, and the
    two part company exactly where the continuum does. A column can report a
    depth above 1 -- meaning it removed more than the continuum it sits on --
    which says the continuum is wrong rather than the line is deep. Where the
    fitted continuum is at or below zero the depth is not interpretable at
    all, and `significance` goes negative while `depth` stays positive. Read
    them together or neither.

    Returns a dict keyed by absorption column name.
    """
    if fit.design is None or fit.poly is None:
        raise ValueError("measure_absorption needs a fit carrying `design`")
    names = list(fit.absorption_names)
    if not names:
        return {}
    at = len(fit.names) + len(fit.gas_names)
    n_stellar = len(fit.names)
    continuum = fit.amplitudes[:n_stellar] @ fit.design[:n_stellar]
    stellar = (continuum + fit.poly if fit.continuum_model == "additive"
               else continuum * fit.poly)
    var = np.asarray(error, float) ** 2
    ok = fit.fitted
    flux = np.asarray(flux, float)
    out: dict[str, dict] = {}
    for k, name in enumerate(names):
        row = fit.design[at + k] * _row_scale(fit)
        amplitude = float(fit.amplitudes[at + k])
        template_depth = _template_trough(fit.design[at + k], stellar)
        den = float(((row * row / var)[ok]).sum())
        if den <= 0:
            out[name] = {"depth": amplitude, "significance": None,
                         "flux_matched": None, "n_pixels": 0,
                         "channel_inflation": None,
                         "template_depth": template_depth}
            continue
        # Everything the model claims EXCEPT this column, so the filter sees
        # the trough against a continuum the fit has already accounted for.
        others = fit.model - amplitude * row
        numerator = float((((flux - others) * row / var)[ok]).sum())
        infl = channel_inflation(row, var, ok, channel_correlation)
        out[name] = {
            "depth": amplitude,
            # SIGNED, and negative means the data sits ABOVE the continuum
            # where a trough was predicted -- which NNLS reports as a depth of
            # exactly zero, discarding the sign.
            "flux_matched": numerator / den,
            "significance": numerator / np.sqrt(den) / infl,
            "channel_inflation": infl,
            # How deep the STELLAR model already goes at this line, against
            # its own local continuum. Large means the column had no headroom
            # and its zero is not a non-detection.
            "template_depth": template_depth,
            "n_pixels": int((ok & (np.abs(row) > 0)).sum()),
        }
    return out


def measure_gas(fit: LinearFit, wave_vac: np.ndarray, flux: np.ndarray,
                error: np.ndarray, gas: GasBasis, transmission: np.ndarray, *,
                lsf: LineSpread | None = None,
                width_ladder: Sequence[float] = _WIDTH_LADDER,
                channel_correlation: float = 0.0) -> dict[str, dict]:
    """Per-column line measurements. Reports; changes no fitted value.

    Keyed by DESIGN COLUMN, so a ratio-bounded pair reports under its two
    cone rays (`[OII]|lo`, `[OII]|hi`) and not under its member lines, which
    `gas_fluxes` reports instead. Translate through `GasBasis.column_of`
    rather than indexing this by a line name.

    Two independent questions per column, because a fit can pass one and fail
    the other and the pair is what separates a line from an artifact:

    `significance` asks whether the amplitude is distinguishable from zero,
    marginalizing over the rest of the active set. Its threshold does NOT
    come from a normal table: NNLS cannot return a negative amplitude, so the
    null of a column on pure noise is half-normal, and the active set was
    chosen by the same data that is being tested. Read the threshold off an
    empirical null run through this same function.

    `flux_matched` is the same amplitude with the constraint lifted, holding
    every other amplitude and the polynomial at their fitted values. It is
    the only signed number here. A fitted flux of exactly zero beside a
    negative `flux_matched` is a line in ABSORPTION, which is a different
    statement from a line that is absent, and the two are indistinguishable
    in `gas_fluxes` alone.

    `width_ratio` asks whether the feature has the width of a line. Holding
    everything else at its fitted value, the column is offered to the data at
    a ladder of widths and the one maximizing a matched-filter significance
    is reported, in units of the fitted column's own width. A ratio of 1
    means the data prefer the resolved nebular width. A ratio at the top of
    the ladder means the column is absorbing something far broader than any
    line -- a stellar continuum the basis could not match, most often -- and
    the amplitude is real without the line being real.

    Parameters
    ----------
    fit : LinearFit
        A fit carrying `design` and `poly`.
    wave_vac, flux, error : np.ndarray
        The same arrays the fit was given.
    gas : GasBasis
        The same basis the fit was given.
    transmission : np.ndarray
        The same fixed multiplicative correction the fit was given.
    lsf : LineSpreadFunction or None
        The same instrument width. [default: None]
    width_ladder : sequence of float
        Width multiples to offer. Must contain 1.0. [default: 1, 1.5, 2, 3, 4]

    Returns
    -------
    measurements : dict[str, dict]
        Keyed by column name.
    """
    if fit.design is None or fit.poly is None:
        raise ValueError("measure_gas needs a fit carrying `design`")
    ladder = [float(w) for w in width_ladder]
    if not any(w == 1.0 for w in ladder):
        raise ValueError("width_ladder must contain 1.0, the fitted width")
    n_stellar = len(fit.names)
    # The gas block sits between the stellar rows and whatever follows them.
    # A pedestal column is one such follower, so the check counts the block
    # rather than the tail; a design need not END at the gas rows.
    extra = (fit.design.shape[0] - n_stellar - gas.n_columns
             - len(fit.absorption_names))
    if extra not in (0, 1):
        raise ValueError(
            f"fit carries {fit.design.shape[0] - n_stellar} rows after the "
            f"templates against {gas.n_columns} gas columns in the basis")

    var = np.asarray(error, float) ** 2
    ok = fit.fitted
    errors, ill = fit.amplitude_errors(error)
    counts, widths_A = gas.support(
        wave_vac, fit.redshift, fitted=ok,
        lsf_sigma_kms=None if lsf is None else lsf.data_sigma_kms)
    lsf_kms = None if lsf is None else lsf.data_sigma_kms
    scale = _row_scale(fit)
    profiles = {w: gas.design(wave_vac, fit.redshift, lsf_sigma_kms=lsf_kms,
                              width_scale=w) * transmission * scale
                for w in ladder}

    out: dict[str, dict] = {}
    for k, name in enumerate(gas.names):
        amplitude = float(fit.amplitudes[n_stellar + k])
        # Everything the model claims EXCEPT this column, so the ladder sees
        # the line against a background the fit has already accounted for.
        others = fit.model - amplitude * profiles[1.0][k]
        residual = np.asarray(flux, float) - others
        best_w, best_s, nominal_s = None, -np.inf, None
        matched = matched_error = None
        profile: list[float | None] = []
        for w in ladder:
            row = profiles[w][k]
            den = float(((row * row / var)[ok]).sum())
            if den <= 0:
                profile.append(None)
                continue
            numerator = float(((residual * row / var)[ok]).sum())
            # Each rung carries its OWN inflation: a broad template shares
            # more neighboring channels than a narrow one, so a single
            # factor would leave the ladder tilted toward broad.
            infl = channel_inflation(row, var, ok, channel_correlation)
            significance = numerator / np.sqrt(den) / infl
            if w == 1.0:
                nominal_s = significance
                # The amplitude this column would take if it alone were
                # freed. SIGNED, which the fitted flux beside it cannot be:
                # NNLS returns max(0, x), so a line in absorption reports
                # exactly zero and the sign is discarded at the clamp. That
                # discard is why a fitted zero means both "absent" and "in
                # absorption", and only this tells them apart.
                matched = numerator / den
                matched_error = infl / np.sqrt(den)
            profile.append(significance)
            if significance > best_s:
                best_w, best_s = w, significance
        # The NNLS covariance is over the whole active block, so the exact
        # inflation would need the full design. The column's own template
        # dominates its own error, so its factor is used and the residual
        # approximation is in the coupling to other columns.
        error_k = float(errors[n_stellar + k]) * channel_inflation(
            profiles[1.0][k], var, ok, channel_correlation)
        out[name] = {
            "flux": amplitude,
            "flux_error": None if not np.isfinite(error_k) else error_k,
            "significance": (None if not np.isfinite(error_k) or error_k <= 0
                             else amplitude / error_k),
            "flux_matched": matched,
            "flux_matched_error": matched_error,
            "width_ratio": best_w,
            "width_ladder": list(ladder),
            # The SHAPE, not just the argmax. A line peaks at its own width
            # and falls away; a broad residual rises monotonically, because
            # every widening admits more of a feature that never ends. The
            # argmax cannot tell a marginal peak at 1.5 from a ramp that has
            # not turned over inside the ladder, and those are different
            # objects.
            "width_profile": profile,
            "width_monotonic": (len(profile) > 1 and all(
                a is not None and b is not None and b >= a
                for a, b in zip(profile, profile[1:]))),
            "width_significance": None if best_w is None else best_s,
            "nominal_significance": nominal_s,
            "n_pixels": int(counts[k]),
            "in_band": bool(widths_A[k] > 0.0),
            "ill_conditioned": ill,
        }
    return out


def coarse_step(gas: GasBasis | None, redshift: float) -> float:
    """The widest coarse step that still resolves the basis at `redshift`.

    Parameters
    ----------
    gas : GasBasis or None
        The emission-line columns, if any. None gives the absorption-only
        step.
    redshift : float
        The low end of the scan, where a velocity width is narrowest in z.

    Returns
    -------
    z_step : float
        Never coarser than the absorption-only step.
    """
    if gas is None:
        return _Z_STEP_COARSE
    return min(_Z_STEP_COARSE,
               _COARSE_GAS_WIDTHS * (1.0 + redshift) * gas.sigma_kms / C_KMS)


def scan_spectrum(wave_vac: np.ndarray, flux: np.ndarray, error: np.ndarray,
                  fitted: np.ndarray, basis: TemplateBasis, *,
                  redshift_grid: np.ndarray, sigma_grid: np.ndarray,
                  poly_order: int, poly_domain: tuple[float, float],
                  transmission: np.ndarray | None = None,
                  poly_wave: np.ndarray | None = None,
                  z_step_coarse: float | None = None,
                  n_poly_iter_coarse: int = _N_POLY_ITER_COARSE,
                  sigma_coarse: float | None = None,
                  window_steps: int = _WINDOW_STEPS,
                  gas: GasBasis | None = None,
                  lsf: LineSpread | None = None,
                  continuum_model: str = "additive",
                  minima_dv_kms: float = _MINIMUM_DV_KMS,
                  pedestal_fixed: float | None = None,
                  age_limit: Callable[[float], float] | None = None,
                  age_limit_in_scan: bool = False,
                  rescore_max: int = _RESCORE_MAX,
                  absorption: GasBasis | None = None,
                  **fit_kwargs) -> SpectrumScan:
    """Blind two-stage redshift scan: coarse basin, then a full refine.

    A single-stage scan at production settings over a wide redshift range is
    tens of thousands of evaluations. The coarse pass drops the polynomial
    iteration and the sigma axis to pick a basin, and `fit_spectrum` then runs
    unmodified over a window of `redshift_grid` around it.

    Parameters
    ----------
    redshift_grid : np.ndarray
        The full fine grid, increasing. The coarse pass spans its ends and the
        refine takes the window of it around the coarse winner, so the refine
        is always on the grid the caller asked for.
    sigma_grid : np.ndarray
        The refine's dispersion grid; the coarse pass uses one value from it.
    z_step_coarse : float or None
        Coarse redshift step. None derives it from the basis: 1.5e-3 with no
        gas, and two gas line widths when there is, since an emission line is
        far narrower than a stellar one. [default: None]
    n_poly_iter_coarse : int
        Chebyshev iterations in the coarse pass. [default: 1]
    sigma_coarse : float or None
        The coarse pass's single dispersion; None takes the median of
        `sigma_grid`. [default: None]
    window_steps : int
        Refine half-width, in coarse steps. [default: 10]
    minima_dv_kms : float
        Velocity separation below which two minima are one basin.
        [default: 1000.0]
    pedestal_fixed : float or None
        A constant subtracted from the data before anything else. The COARSE
        pass calls `fit_at` directly rather than going through
        `fit_spectrum`, so without this the basin search would run on the
        uncorrected spectrum -- which for an over-subtracted object is the
        one stage that cannot survive it. Passed on to the refine as well,
        which subtracts it from its own copy. [default: None]
    rescore_max : int
        How many leading candidates the age limit re-scores. Beyond it a
        minimum keeps its UNCONSTRAINED chi-square, so the returned list is
        sorted WITHIN the head and the tail follows in its original order --
        a `delta_chi2` spanning the boundary mixes two models. A tail
        candidate is never promoted even when its unconstrained chi-square
        is the smaller number, because that number was not scored under the
        physics its redshift implies. Removing templates can RAISE
        chi-square sharply on a small basis. [default: 10]
    age_limit : callable or None
        Oldest star allowed at a redshift. When given AND more than one
        distinct minimum survives the coarse pass, every candidate is
        re-evaluated under its own age-legal basis and the ranking is redone
        on those numbers, so `minima[0]` -- and therefore the refine window
        -- can change. `chi2` and `delta_chi2` on the returned minima are then
        the CONSTRAINED values; `chi2_grid` stays unconstrained, because the
        grid is the search and the search offers the same model everywhere.
        [default: None]
    age_limit_in_scan : bool
        Whether the limit also binds inside the coarse grid itself.
        [default: False]
    **fit_kwargs
        Passed to `fit_spectrum` for the refine.

    Returns
    -------
    scan : SpectrumScan
        The coarse grid and its ranked minima, plus the refined `LinearFit`.
    """
    redshift_grid = np.asarray(redshift_grid, float)
    sigma_grid = np.asarray(sigma_grid, float)
    if z_step_coarse is None:
        z_step_coarse = coarse_step(gas, float(redshift_grid[0]))
    if sigma_coarse is None:
        sigma_coarse = float(np.median(sigma_grid))

    coarse_flux = (np.asarray(flux, float) if pedestal_fixed is None
                   else np.asarray(flux, float) - float(pedestal_fixed))
    var = np.asarray(error, float) ** 2
    fitted = np.asarray(fitted, bool)
    if transmission is None:
        transmission = np.ones_like(flux)
    cheb_x = _chebyshev_domain(
        wave_vac if poly_wave is None else np.asarray(poly_wave, float),
        poly_domain)

    coarse = np.arange(redshift_grid[0],
                       redshift_grid[-1] + 0.5 * z_step_coarse, z_step_coarse)
    # The rest range is monotonic in redshift, so the two ends bracket the
    # scan: a coverage failure surfaces here rather than partway through it.
    for probe in (coarse[0], coarse[-1]):
        basis.design(wave_vac, float(probe), sigma_coarse, check=fitted,
                     lsf=lsf)

    # The coarse pass carries the SAME model at every trial redshift by
    # default. Letting the age limit bite here would give low redshifts more
    # templates than high ones inside the search that has yet to choose one,
    # which is a basis decision taken before there is a redshift to take it
    # from. `age_limit_in_scan` opts into it deliberately.
    coarse_limit = (age_limit if (age_limit is not None and age_limit_in_scan)
                    else None)
    # THE PEDESTAL IS WITHHELD FROM THE COARSE PASS ON PURPOSE, and the
    # asymmetry with `pedestal_fixed` -- which IS applied, into coarse_flux
    # above -- is deliberate.
    #
    # A free offset pulls a blind search toward low redshift: more of a
    # template's feature-rich region falls in band there, so a manufactured
    # continuum always has more to explain, and chi2 improves faster at a
    # false redshift than at the true one. That mechanism operates on BASIN
    # SELECTION, which is what this loop decides.
    #
    # Two lesser reasons, either of which would be enough on its own. A
    # free-sign bound takes the solve off the NNLS fast path onto BVLS, on
    # every one of thousands of evaluations. And `n_poly_iter_coarse` is 1,
    # so the solve runs with the polynomial still at identity: a free offset
    # competing with the stellar amplitudes against an uncalibrated continuum
    # is the most degenerate configuration there is.
    chi2 = np.array([fit_at(float(z), sigma_coarse, wave_vac, coarse_flux,
                            var, fitted, basis, transmission, cheb_x,
                            poly_order, n_poly_iter_coarse, gas=gas,
                            lsf=lsf, absorption=absorption,
                            continuum_model=continuum_model,
                            max_age_gyr=(None if coarse_limit is None
                                         else float(coarse_limit(z))))[0]
                     for z in coarse])
    minima = rank_minima(coarse, np.array([sigma_coarse]), chi2[None, :],
                         dv_kms=minima_dv_kms)
    # Each candidate re-evaluated under ITS OWN age-legal basis, at the same
    # dispersion and iteration count the coarse pass used, so the only thing
    # that differs between the two numbers is the constraint. Ranking on the
    # unconstrained scan and then applying the limit to the winner alone
    # would let a redshift keep a basin it reached on templates that cannot
    # exist there. Comparing hypotheses means each is scored under the model
    # it implies.
    # BOUNDED to the leading `rescore_max`. A scan returns many distinct
    # minima, and re-ranking all of them is an argmin over values that carry
    # the solver's own jitter -- NNLS lands on a different active set when
    # the column set changes -- so an unbounded re-rank selects whichever
    # candidate converged luckiest rather than whichever the physics prefers.
    # The case this exists for is narrow: a LEADER that won on templates its
    # redshift forbids. The tail is not competing and its chi-square stays
    # unconstrained.
    head = minima[:max(int(rescore_max), 0)]
    if age_limit is not None and len(head) > 1:
        rescored = [replace(m, chi2=float(fit_at(
            m.redshift, sigma_coarse, wave_vac, coarse_flux, var, fitted,
            basis, transmission, cheb_x, poly_order, n_poly_iter_coarse,
            gas=gas, lsf=lsf, absorption=absorption,
            continuum_model=continuum_model,
            max_age_gyr=float(age_limit(m.redshift)))[0]))
                    for m in head]
        rescored.sort(key=lambda m: m.chi2)
        ordered = rescored + list(minima[len(head):])
        best = ordered[0].chi2
        minima = [replace(m, delta_chi2=m.chi2 - best) for m in ordered]

    half = window_steps * z_step_coarse
    center = minima[0].redshift
    window = redshift_grid[(redshift_grid >= center - half)
                           & (redshift_grid <= center + half)]
    if not window.size:
        window = redshift_grid[[int(np.abs(redshift_grid - center).argmin())]]

    fit = fit_spectrum(wave_vac, flux, error, fitted, basis,
                       redshift_grid=window, sigma_grid=sigma_grid,
                       poly_order=poly_order, poly_domain=poly_domain,
                       transmission=transmission, poly_wave=poly_wave,
                       gas=gas, lsf=lsf, minima_dv_kms=minima_dv_kms,
                       pedestal_fixed=pedestal_fixed, age_limit=age_limit,
                       absorption=absorption,
                       continuum_model=continuum_model, **fit_kwargs)
    return SpectrumScan(fit=fit, redshift_grid=coarse,
                        sigma_kms=sigma_coarse, chi2_grid=chi2,
                        z_step=float(z_step_coarse), minima=minima,
                        n_poly_iter=n_poly_iter_coarse)
