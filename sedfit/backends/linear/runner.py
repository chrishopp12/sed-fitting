"""
runner.py

A Linear Fit as a Recorded Run
---------------------------------------------------------

One resolved `linear` config plus one prepared spectrum in, one staged run
directory out: the config echo, the spectrum bytes and their sidecar, the
machinery stamps, and the fit itself.

The caller supplies the spectrum and the output directory: there is no
roster, no recipe, and no central manifest.

Requirements:
    numpy (plus astropy and pandas through core.spectrum)

Notes:
    Input flux is f_nu in microjanskys and is converted to f_lambda at the
    run boundary, so every fitted amplitude is in FLAM_UNIT.
"""
from __future__ import annotations

import json
import platform
import warnings
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np

import sedfit
from sedfit.backends.linear.basis import TemplateBasis, age_of_universe_gyr
from sedfit.backends.linear.fitting import (
    LinearFit,
    SpectrumScan,
    fit_spectrum,
    measure_absorption,
    measure_gas,
    scan_spectrum,
)
from sedfit.backends.linear.lsf import (
    LineSpread,
    Resolution,
    resolve_resolution_file,
)
from sedfit.backends.linear.gas import (
    GasBasis,
    read_line_list,
    resolve_line_list,
)
from sedfit.backends.linear.physics import (check_presence,
                                            presence_coverage)
from sedfit.core.fitconfig import hash_projection
from sedfit.core.provenance import git_state, run_id as make_run_id, sha256_file
from sedfit.core.runs import finalize_run, now_iso, stage_run
from sedfit.core.spectrum import Spectrum, apply_spectrum_policy, vac_to_air


# The internal fit unit, 1e-18 erg/s/cm^2/A. core.spectrum delivers f_nu in
# microjanskys while the template files are f_lambda, so the data is
# converted at the run boundary and every amplitude carries a stated unit.
# FLAM_PER_UJY converts at each wavelength: f_lambda = f_nu * c / lambda^2,
# with c in Angstrom/s and the 1e-29 taking microjanskys to cgs f_nu. The
# trailing 1e18 puts the result on the 1e-18 erg/s/cm^2/A scale.
_C_ANGSTROM_PER_S = 2.99792458e18
FLAM_PER_UJY = 1e-29 * _C_ANGSTROM_PER_S * 1e18
FLAM_UNIT = "1e-18 erg/s/cm2/A"

# One append-only row per run, in the output directory beside the run
# directories, alongside each run's own manifest.json.
MANIFEST_NAME = "manifest.jsonl"


def resolve_templates(linear_cfg: dict) -> list[Path]:
    """The basis files a linear config names, sorted."""
    directory = Path(linear_cfg["templates"])
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} is not a template directory")
    paths = sorted(directory.glob(linear_cfg["template_pattern"]))
    if not paths:
        raise FileNotFoundError(
            f"no {linear_cfg['template_pattern']!r} in {directory}")
    return paths


def channel_correlation_state(resolved: dict,
                              spectrum: Spectrum) -> bool | None:
    """Check the channel-correlation term against whatever the spectrum
    declares. Returns the declaration, or None if it made none.

    TWO CHECKS THAT MUST NOT SHARE A CONDITION, because only one of them
    needs a producer's vocabulary:

    - **null rho is flagged unconditionally.** A matched filter combines
      channels; if the correlation between them is not accounted for, every
      significance is overstated. That is true of any resampled spectrum from
      any instrument, so the warning cannot be made to depend on a key some
      particular producer happened to write. `null` means NOT CONSIDERED;
      set `0.0` to declare it considered and negligible, which silences this.

    - **double application is refused**, and that DOES need the declaration:
      only the producer can say whether the term is already in `flux_err`.
      This is the one place the package reads a producer-specific schema, and
      it is optional -- a spectrum that declares nothing simply skips it.

      `container_error_treatment` is a COPY of a container header, so it can
      be accurate about its source and false about the product carrying it. A
      header describes the file it is in; a derived product must RESTATE, not
      inherit. That is why the unset warning above does not depend on this
      field: if the copy is wrong, the loud path still fires.

    Keeping them apart matters because the first check is the one that fires
    in practice, and hanging it off a foreign key would let a rename switch
    it off in silence.
    """
    gas = (resolved.get("linear") or {}).get("gas")
    if gas is None:
        return None
    rho = gas.get("channel_correlation")
    provenance = getattr(spectrum, "provenance", None) or {}
    block = provenance.get("container_error_treatment")
    declared = None
    if isinstance(block, dict):
        contract = block.get("err_contract")
        if isinstance(contract, dict) and "ERRCHAN" in contract:
            declared = contract["ERRCHAN"]
        else:
            # The block exists, so the producer meant to say something and
            # this reader cannot find it. Silence here would be a rename
            # switching off the guard below without a word.
            warnings.warn(
                "the spectrum carries `container_error_treatment` but no "
                "`err_contract.ERRCHAN` inside it, so whether its errors "
                "already include channel correlation could not be read. The "
                "schema has moved; the double-application guard is OFF.",
                RuntimeWarning, stacklevel=2)
    if declared is True and rho is not None:
        raise ValueError(
            "linear.gas.channel_correlation is set but the spectrum declares "
            "ERRCHAN = True, meaning its errors already carry channel "
            "correlation. Applying it again reports the square of the "
            "inflation; drop one.")
    if rho is None:
        warnings.warn(
            "linear.gas.channel_correlation is null, so channel correlation "
            "is not accounted for and every reported significance is "
            "overstated -- a matched filter combines channels, which is "
            "exactly what the term covers. Measure it for this instrument "
            "and reduction and set it, or set 0.0 to declare it negligible.",
            RuntimeWarning, stacklevel=2)
    return declared


def content_digests(paths: list[Path], spectrum: Spectrum,
                    transmission_cfg: dict | None = None,
                    gas_cfg: dict | None = None,
                    resolution_cfg: dict | None = None,
                    absorption_cfg: dict | None = None) -> dict:
    """Content hashes for the projection: templates, spectrum, and every
    curve a config points at rather than states."""
    digests = {"templates": {p.name: sha256_file(p)[:16] for p in paths},
               "spectrum": spectrum.sha256}
    if transmission_cfg is not None:
        digests["transmission"] = sha256_file(transmission_cfg["file"])[:16]
    if gas_cfg is not None:
        digests["lines"] = sha256_file(
            resolve_line_list(gas_cfg["lines"]))[:16]
    if absorption_cfg is not None:
        digests["absorption_lines"] = sha256_file(
            resolve_line_list(absorption_cfg["lines"]))[:16]
    for field, path in (resolution_cfg or {}).items():
        digests[field] = sha256_file(path)[:16]
    return digests


def read_transmission(transmission_cfg: dict,
                      wave_vac: np.ndarray) -> np.ndarray:
    """T(lambda) on the spectrum's own channels, 1.0 outside the curve.

    The file is two whitespace-separated columns, wavelength [Angstrom] and
    a positive dimensionless factor, read like a template file. Its frame is
    declared in the config rather than a sidecar, matching poly_wave_frame;
    the query points are converted into that frame rather than the curve out
    of it, so a curve prepared against air data is used where it was made.
    """
    path = Path(transmission_cfg["file"])
    table = np.loadtxt(path, usecols=(0, 1))
    if table.ndim != 2 or len(table) < 2:
        raise ValueError(f"{path}: need at least two (wavelength, factor) rows")
    wave, factor = table[:, 0], table[:, 1]
    if not np.all(np.diff(wave) > 0):
        raise ValueError(f"{path}: wavelengths must increase strictly")
    if not np.all(np.isfinite(factor)) or not np.all(factor > 0):
        raise ValueError(f"{path}: every factor must be finite and positive")

    query = (wave_vac if transmission_cfg["wave_frame"] == "vacuum"
             else vac_to_air(wave_vac))
    return np.interp(query, wave, factor, left=1.0, right=1.0)


def _resolution(cfg: dict, *, packaged: bool) -> Resolution:
    """One Resolution from a config block of the shared curve shape."""
    if cfg["file"] is None:
        return Resolution(unit=cfg["unit"], constant=cfg["constant"])
    path = resolve_resolution_file(cfg["file"]) if packaged else Path(
        cfg["file"])
    return Resolution.from_file(path, unit=cfg["unit"],
                                frame=cfg["wave_frame"])


def resolution_paths(linear_cfg: dict) -> dict[str, Path]:
    """The curve files a linear config names, keyed by their config field."""
    paths = {}
    if linear_cfg["lsf"] is not None and linear_cfg["lsf"]["file"]:
        paths["lsf"] = Path(linear_cfg["lsf"]["file"])
    resolution = linear_cfg["template_resolution"]
    if resolution is not None and resolution["file"]:
        paths["template_resolution"] = resolve_resolution_file(
            resolution["file"])
    return paths


def build_lsf(linear_cfg: dict, wave_vac: np.ndarray,
              fitted: np.ndarray) -> LineSpread | None:
    """The LineSpread a linear config describes, or None when lsf is off."""
    lsf_cfg = linear_cfg["lsf"]
    if lsf_cfg is None:
        return None
    return LineSpread(
        wave_vac, _resolution(lsf_cfg, packaged=False),
        _resolution(linear_cfg["template_resolution"], packaged=True),
        on_undersampled=lsf_cfg["on_undersampled"], fitted=fitted)


def build_gas(linear_cfg: dict) -> GasBasis | None:
    """The GasBasis a linear config describes, or None when gas is off."""
    gas_cfg = linear_cfg["gas"]
    if gas_cfg is None:
        return None
    return GasBasis(read_line_list(resolve_line_list(gas_cfg["lines"])),
                    sigma_kms=gas_cfg["sigma_kms"],
                    ratio_locked=gas_cfg["ratio_locked"],
                    ratio_bounded=gas_cfg["ratio_bounded"])


def build_age_limit(linear_cfg: dict, basis: TemplateBasis
                    ) -> Callable[[float], float] | None:
    """Oldest star allowed at a trial redshift, or None when unconstrained.

    Refuses up front rather than at the first trial redshift: a basis whose
    templates do not declare an age cannot carry the constraint, and finding
    that out mid-scan wastes the scan.
    """
    cfg = linear_cfg["max_stellar_age"]
    if cfg is None:
        return None
    basis.older_than(0.0)
    formed = float(age_of_universe_gyr(cfg["z_form"], h0=cfg["h0"],
                                       omega_m=cfg["omega_m"]))

    def limit(redshift: float) -> float:
        return max(float(age_of_universe_gyr(
            redshift, h0=cfg["h0"], omega_m=cfg["omega_m"])) - formed, 0.0)

    return limit


def build_absorption(linear_cfg: dict) -> GasBasis | None:
    """The interstellar absorption columns a config describes, or None.

    The same GasBasis the emission lines use: identical profile machinery,
    and the sign and the continuum scaling are applied in `fit_at`, not here.
    """
    cfg = linear_cfg["absorption"]
    if cfg is None:
        return None
    return GasBasis(read_line_list(resolve_line_list(cfg["lines"])),
                    sigma_kms=cfg["sigma_kms"],
                    ratio_locked=cfg["ratio_locked"],
                    ratio_bounded=cfg["ratio_bounded"])


def undersampling_report(prepared: dict, fit: LinearFit) -> dict | None:
    """What the fit's own LSF policy could not correct, at its redshift.

    None when the config declares no LSF, which is a different statement
    from a fraction of zero.
    """
    lsf = prepared["lsf"]
    return None if lsf is None else lsf.undersampling(fit.redshift)


def band_coverage(gas: GasBasis | None, wave_vac: np.ndarray,
                  z_min: float, z_max: float) -> dict:
    """What the spectrum's own range does to the gas basis over a scan.

    A ratio lock is not a property of the package, it is a property of a
    LINE LIST AGAINST A BAND: tying two lines constrains nothing unless both
    are observable. With one member permanently outside the range the lock
    silently becomes a free column whose amplitude is reported as a total
    doublet flux extrapolated through an assumed ratio -- a free parameter
    with a misleading name. `[SIII]` does exactly this on MUSE, where 9531
    sits past the red edge at every redshift.

    Reported, never refused: which redshifts a caller scans is theirs, and a
    group inert over part of a range is still correct over the rest.
    """
    if gas is None:
        return {}
    low, high = float(wave_vac.min()), float(wave_vac.max())
    groups = {}
    for name, component in zip(gas.names, gas.components):
        if len(component) < 2:
            continue
        spans = []
        for rest, _ in component:
            lo = max(z_min, low / rest - 1.0)
            hi = min(z_max, high / rest - 1.0)
            spans.append((lo, hi) if hi > lo else None)
        live = [s for s in spans if s is not None]
        complete = None
        if len(live) == len(component):
            both_lo = max(s[0] for s in live)
            both_hi = min(s[1] for s in live)
            if both_hi > both_lo:
                complete = (both_lo, both_hi)
        groups[name] = {
            "members": len(component),
            "members_ever_in_band": len(live),
            "both_in_band_over": (None if complete is None
                                  else [round(complete[0], 4),
                                        round(complete[1], 4)]),
            "inert": complete is None,
        }
    return groups


def dispersion_grid(sigma_min: float, sigma_max: float,
                    sigma_step: float) -> np.ndarray:
    """The dispersion grid a config declares, never exceeding `sigma_max`.

    The half-step pad exists because `np.arange` is exclusive: it makes the
    grid include `sigma_max` when `sigma_max` lies ON the grid. When it does
    not -- `(sigma_max - sigma_min)` not a whole multiple of `sigma_step` --
    the pad admits a point a whole step PAST it, and (30, 400, 25) ends at
    405. That point is outside the range the config declares, the fine grid
    evaluates there, and its presence moves `median(sigma_grid)`, which is the
    single dispersion `scan_spectrum`'s coarse pass runs at. Clipping is what
    keeps both inside the declared range.

    Warns when `sigma_max` is unreachable on the grid, because the clip is
    then silent about a declared bound the search never samples.
    """
    grid = np.arange(sigma_min, sigma_max + 0.5 * sigma_step, sigma_step)
    grid = grid[grid <= sigma_max]
    if grid.size and grid[-1] < sigma_max:
        warnings.warn(
            f"sigma_max {sigma_max:g} is not on the dispersion grid "
            f"({sigma_min:g} by {sigma_step:g}); the grid stops at "
            f"{grid[-1]:g} and the search reaches sigma_max only through the "
            f"Nelder-Mead polish. Choose a step that divides "
            f"{sigma_max - sigma_min:g} to sample the bound itself.",
            RuntimeWarning, stacklevel=2)
    return grid


def build_basis(linear_cfg: dict, paths: list[Path]) -> TemplateBasis:
    """The TemplateBasis a linear config describes."""
    wave_range = tuple(linear_cfg["template_wave_range"])
    normalize = linear_cfg["normalize_range"]
    return TemplateBasis(
        paths, wave_range=wave_range,
        dv_kms=linear_cfg["template_dv_kms"],
        normalize_range=(wave_range if normalize is None
                         else tuple(normalize)))


def to_flam(wave_A: np.ndarray, flux_uJy: np.ndarray) -> np.ndarray:
    """f_nu [uJy] to f_lambda in FLAM_UNIT, at observed vacuum wavelengths."""
    return np.asarray(flux_uJy, float) * FLAM_PER_UJY / np.asarray(
        wave_A, float) ** 2


def _machinery() -> dict:
    import scipy

    state = git_state(Path(sedfit.__file__).resolve().parents[1])
    return {"package_version": sedfit.__version__,
            "git_rev": state["rev"], "git_dirty": state["dirty"],
            "fsps_libraries": None,
            "versions": {"numpy": np.__version__,
                         "scipy": scipy.__version__,
                         "python": platform.python_version()}}


def plan(resolved: dict, spectrum: Spectrum) -> dict:
    """Resolve and hash one linear fit without writing anything.

    Returns
    -------
    plan : dict
        linear, paths, basis, gas, lsf, digests, run_id, wave_vac,
        flux, error, fitted, poly_wave, poly_domain, transmission,
        normalize_range, plus the resolved call itself: `data`,
        `fit_kwargs` and `scan_kwargs`.

    The engine is reachable directly as

        fit_spectrum(*plan["data"], **plan["fit_kwargs"])
        scan_spectrum(*plan["data"], **plan["scan_kwargs"],
                      **plan["fit_kwargs"])

    and a caller that assembles those arguments itself instead is writing a
    second copy of them. `run_id` hashes the config they came from, so a
    config field the caller then forgets -- `clip_sigma` and `n_poly_iter`
    are the two that look optional -- makes the identity a promise about a
    parameter the fit never saw. Build them here or the two can disagree
    silently.
    """
    if resolved["backend"] != "linear":
        raise ValueError(f"not a linear config: backend is "
                         f"{resolved['backend']!r}")
    linear = resolved["linear"]
    spec_cfg = linear["spectrum"]

    flux_uJy, err_uJy, fitted = apply_spectrum_policy(
        spectrum, mu_lensing=resolved["mu_lensing"],
        err_floor=spec_cfg["err_floor"],
        mask_windows=spec_cfg["mask_windows"])
    if not fitted.any():
        raise ValueError("the spectrum policy leaves no fittable channels")

    wave_vac = np.asarray(spectrum.wave_A, float)
    flux = to_flam(wave_vac, flux_uJy)
    error = to_flam(wave_vac, err_uJy)
    # Masked channels may be non-finite by contract; the fit never reads
    # them, but a NaN in `error` would poison var**2 arithmetic anyway.
    error = np.where(fitted, error, 1.0)
    flux = np.where(np.isfinite(flux), flux, 0.0)

    poly_wave = (vac_to_air(wave_vac)
                 if linear["poly_wave_frame"] == "air" else wave_vac)
    domain = linear["poly_domain"]
    poly_domain = (tuple(domain) if domain is not None
                   else (float(poly_wave[fitted].min()),
                         float(poly_wave[fitted].max())))

    transmission_cfg = linear["transmission"]
    transmission = (np.ones_like(wave_vac) if transmission_cfg is None
                    else read_transmission(transmission_cfg, wave_vac))

    lsf = build_lsf(linear, wave_vac, fitted)
    if lsf is not None:
        lsf.assert_degradation_is_fixed(linear["z_min"], linear["z_max"])
        flux, error = lsf.degrade(flux, error, fitted, linear["z_min"])

    paths = resolve_templates(linear)
    basis = build_basis(linear, paths)
    gas = build_gas(linear)
    absorption = build_absorption(linear)
    digests = content_digests(paths, spectrum, transmission_cfg, linear["gas"],
                              resolution_paths(linear), linear["absorption"])
    rid = make_run_id(hash_projection(resolved, digests=digests))
    channel_correlation_state(resolved, spectrum)
    coverage = band_coverage(gas, wave_vac, float(linear["z_min"]),
                             float(linear["z_max"]))
    for name, info in coverage.items():
        if info["inert"]:
            tied = "bound" if "|" in name else "lock"
            warnings.warn(
                f"ratio-tied group {name!r} never has both members in "
                f"{wave_vac.min():.1f}-{wave_vac.max():.1f} A over z "
                f"{linear['z_min']}-{linear['z_max']}: the {tied} constrains "
                f"nothing and its reported flux is extrapolated through an "
                f"assumed ratio. Drop it from gas.ratio_{tied}ed.",
                RuntimeWarning, stacklevel=2)
    fit_kwargs = dict(
        redshift_grid=np.arange(linear["z_min"], linear["z_max"],
                                linear["z_step"]),
        sigma_grid=dispersion_grid(linear["sigma_min"], linear["sigma_max"],
                                   linear["sigma_step"]),
        poly_order=linear["poly_order"], poly_domain=poly_domain,
        poly_wave=poly_wave, transmission=transmission,
        n_poly_iter=linear["n_poly_iter"], clip_sigma=linear["clip_sigma"],
        gas=gas, lsf=lsf, pedestal=linear["pedestal"],
        n_poly_iter_grid=linear["n_poly_iter_grid"],
        # Under `additive` the polynomial is solved WITH the amplitudes, so
        # the n_poly_iter family is inert there and the coarse pass computes
        # the same model as the final fit.
        continuum_model=linear["continuum_model"],
        # Computed here rather than inside the engine so the value that was
        # actually subtracted is a property of the plan, visible in fit.json
        # and hashed like everything else the fit saw.
        pedestal_fixed=(None if linear["pedestal_estimate"] is None
                        else float(np.percentile(
                            flux[fitted], linear["pedestal_estimate"]))),
        # The config declares the range, and this is what puts it in front
        # of the simplex.
        sigma_bounds=(linear["sigma_min"], linear["sigma_max"]),
        age_limit=build_age_limit(linear, basis),
        absorption=absorption)
    scan_cfg = linear["scan"]
    scan_kwargs = None if scan_cfg is None else dict(
        z_step_coarse=scan_cfg["z_step_coarse"],
        n_poly_iter_coarse=scan_cfg["n_poly_iter_coarse"],
        sigma_coarse=scan_cfg["sigma_coarse"],
        window_steps=scan_cfg["window_steps"],
        minima_dv_kms=scan_cfg["minima_dv_kms"],
        rescore_max=scan_cfg["rescore_max"],
        age_limit_in_scan=bool(linear["max_stellar_age"]
                               and linear["max_stellar_age"]["in_scan"]))

    return {"linear": linear, "paths": paths, "basis": basis, "gas": gas,
            "lsf": lsf, "absorption": absorption, "band_coverage": coverage,
            "digests": digests, "run_id": rid, "wave_vac": wave_vac,
            "flux": flux, "error": error, "fitted": fitted,
            "poly_wave": poly_wave, "poly_domain": poly_domain,
            "transmission": transmission,
            "normalize_range": basis.normalize_range,
            "data": (wave_vac, flux, error, fitted, basis),
            "fit_kwargs": fit_kwargs, "scan_kwargs": scan_kwargs}


def run(
        resolved: dict,
        spectrum: Spectrum,
        out_dir: str | Path,
        *,
        label: str | None = None,
        force: bool = False,
    ) -> dict:
    """Fit one spectrum into a staged run directory; returns the estimates.

    Parameters
    ----------
    resolved : dict
        A resolved linear fit config (fitconfig.resolve_config output).
    spectrum : Spectrum
        core.spectrum.read_spectrum output; observed-frame vacuum, uJy.
    out_dir : path
        The directory runs are created under: one subdirectory per run_id
        plus an append-only MANIFEST_NAME beside them.
    label : str or None
        Run-directory label; None uses the config name. [default: None]
    force : bool
        Allow replacing an existing run staged by different machinery.
        [default: False]

    Returns
    -------
    row : dict
        The manifest row, including 'estimates' and 'status'; also written
        to the run's manifest.json and appended to out_dir/MANIFEST_NAME.
    """
    prepared = plan(resolved, spectrum)
    linear = prepared["linear"]
    rid = prepared["run_id"]
    manifest = Path(out_dir) / MANIFEST_NAME
    machinery = _machinery()
    run_dir = stage_run(out_dir, rid, config=resolved, machinery=machinery,
                        label=label or resolved["name"], force=force,
                        spectrum_bytes=spectrum.csv_bytes,
                        spectrum_sha256=spectrum.sha256,
                        spectrum_sidecar=spectrum.provenance)

    row = {
        "run_id": rid,
        "path": str(run_dir),
        "written": now_iso(),
        "backend": "linear",
        "name": resolved["name"],
        **machinery,
        "spectrum_sha256_16": spectrum.sha256[:16],
        "templates": {"n": len(prepared["paths"]),
                      "source": str(Path(linear["templates"]).resolve())},
        "n_spec_channels": int(spectrum.mask.size),
        "n_spec_fit": int(prepared["fitted"].sum()),
        "mu_lensing": resolved["mu_lensing"],
        "z_ref": resolved["z_ref"],
        "poly_wave_frame": linear["poly_wave_frame"],
        "transmission": (None if linear["transmission"] is None
                         else linear["transmission"]["wave_frame"]),
        "gas": (None if linear["gas"] is None
                else {"lines": linear["gas"]["lines"],
                      "n_columns": prepared["gas"].n_columns,
                      "sigma_kms": linear["gas"]["sigma_kms"],
                      "band_coverage": prepared["band_coverage"]}),
        # A dispersion fitted under "ignore" is absorbing an instrument term
        # it cannot model, so it is uninterpretable whether or not it reached
        # a bound. sigma_pinned catches the bound; this catches the reason.
        "lsf_on_undersampled": (None if linear["lsf"] is None
                                else linear["lsf"]["on_undersampled"]),
        "flux_unit": FLAM_UNIT,
        "status": "failed", "estimates": None,
    }

    try:
        data, common = prepared["data"], prepared["fit_kwargs"]
        scan_kwargs = prepared["scan_kwargs"]
        scan = None
        if scan_kwargs is None:
            fit = fit_spectrum(*data, **common)
        else:
            scan = scan_spectrum(*data, **scan_kwargs, **common)
            fit = scan.fit
        # The same `lsf_sigma_kms` fit_at hands gas.design, or the support
        # describes a different design matrix from the one that was fitted.
        support = absence = measurements = coverage = None
        absorption_measurements = None
        if prepared["gas"] is not None:
            n_pixels, retained = prepared["gas"].support(
                prepared["wave_vac"], fit.redshift,
                lsf_sigma_kms=(None if prepared["lsf"] is None
                               else prepared["lsf"].data_sigma_kms),
                fitted=fit.fitted)
            support = {name: {"n_pixels": int(n), "retained": float(r)}
                       for name, n, r in zip(prepared["gas"].names,
                                             n_pixels, retained)}
            # The presence check lives HERE and not on LinearFit because it
            # needs `in_band`, which needs wavelengths the fit object does not
            # carry; a LinearFit property can only reach the flux-only checks.
            #
            # Both sets are LINE names, translated out of the column names a
            # ratio lock imposes. `in_band` comes from support and never from
            # a zero flux -- 0.0 means both "absent" and "unobservable", and
            # confusing them reports a violation for a line nothing could see.
            # Reported beside the fluxes and never against them: an amplitude
            # is significant or it is not, and separately it has a line's
            # width or it does not. A fit can pass one and fail the other,
            # and that combination -- real amplitude, wrong width -- is a
            # stellar continuum the basis could not match, not a line.
            #
            # This runs BEFORE the presence check because that check needs a
            # detection, and only these measurements carry one.
            measurements = measure_gas(
                fit, prepared["wave_vac"], prepared["flux"],
                prepared["error"], prepared["gas"], prepared["transmission"],
                lsf=prepared["lsf"],
                channel_correlation=(0.0 if linear["gas"]["channel_correlation"]
                                     is None
                                     else linear["gas"]["channel_correlation"]))
            column = prepared["gas"].column_of
            floor = float(linear["gas"]["presence_min_significance"])
            # Two sets, two bars, and the asymmetry is the guard. A claim
            # takes the significance floor; an absence takes a hard zero.
            # Building both from "amplitude > 0" makes this fire on noise:
            # NNLS cannot return a negative amplitude, so every column it is
            # given comes back positive.
            present = [line for line, col in column.items()
                       if (fit.gas_fluxes.get(col) or 0.0) > 0]
            # Through columns_of, not column_of: a ratio-bounded member maps
            # to ITSELF under column_of while the design holds only the cone's
            # rays, so indexing a per-column product by it misses and the line
            # drops silently out of the set.
            #
            # A line split across two rays takes the best single ray rather
            # than the combination, which UNDER-states it. That is the safe
            # direction here -- it can only withhold a claim, never invent one.
            carried = prepared["gas"].columns_of

            def _significance(line: str) -> float:
                return max((((measurements.get(c) or {}).get("significance")
                              or 0.0) for c in carried.get(line, ())),
                           default=0.0)

            detected = [line for line in column
                        if _significance(line) >= floor]
            in_band = [line for line, col in column.items()
                       if support[col]["n_pixels"] > 0]
            # An absence is evidence only where the data could have shown the
            # line. `flux_matched_error` is the 1-sigma amplitude that could
            # hide at each position, which is the right scale: it already
            # carries the mask (masked channels leave the design) and any
            # error inflation at that wavelength.
            limits = {line: min(
                          ((measurements.get(c) or {}).get("flux_matched_error")
                           for c in carried.get(line, ())
                           if (measurements.get(c) or {}).get(
                               "flux_matched_error") is not None),
                          default=None)
                      for line in column}
            # None means the line was not measurable here, and a presence
            # bound needs a number: an unmeasurable line is dropped rather
            # than entered as a zero, which would read as a real absence.
            fluxes = {line: fit.gas_fluxes[col]
                      for line, col in column.items()
                      if fit.gas_fluxes.get(col) is not None}
            absence = [{"kind": v.kind, "lines": list(v.lines),
                        "observed": v.observed, "bound": v.bound,
                        "detail": v.detail}
                       for v in check_presence(detected, present, in_band,
                                               fluxes=fluxes, limits=limits)]
            coverage = presence_coverage(detected, present, in_band)
        if prepared["absorption"] is not None:
            # The absorption block's own correlation, not the gas block's:
            # they are separate declarations and a caller may measure one
            # family against a different channel correlation.
            rho = linear["absorption"]["channel_correlation"]
            absorption_measurements = measure_absorption(
                fit, prepared["flux"], prepared["error"],
                channel_correlation=0.0 if rho is None else rho)
        write_fit(run_dir, fit, prepared, scan, support, absence,
                  measurements, absorption_measurements)
        row["estimates"] = {
            "redshift": fit.redshift, "redshift_err": fit.redshift_error,
            "sigma_kms": fit.sigma_kms, "sigma_err": fit.sigma_error,
            "sigma_pinned": fit.sigma_pinned,
            "chi2": fit.chi2, "dof": fit.dof,
            "chi2_per_dof": fit.chi2 / fit.dof if fit.dof > 0 else None,
            "n_clipped": fit.n_clipped,
            "n_active": int((fit.stellar_amplitudes > 0).sum()),
            "lsf_undersampled": undersampling_report(prepared, fit),
            "gas_fluxes": fit.gas_fluxes,
            "absorption_depths": fit.absorption_depths,
            # In the ROW as well as fit.json: the only other way to find a
            # negative calibration is to open every product, and a consumer
            # that has to do that will not.
            "poly_min": fit.poly_min,
            "poly_fraction_negative": fit.poly_fraction_negative,
            # All THREE, because their difference is the diagnostic and the
            # sum is the only one that answers "what offset did this spectrum
            # carry". A consumer reading `amplitudes[-1]` gets `pedestal`,
            # which equals `pedestal_total` only while `pedestal_estimate` is
            # null -- and the error is invisible, because the pre-subtracted
            # part is missing from the DATA too, so a reconstruction check
            # balances either way.
            "pedestal": fit.pedestal,
            "pedestal_fixed": fit.pedestal_fixed,
            "pedestal_total": fit.pedestal_total,
            # n_pixels == 0 is "never observable here", NOT "measured zero";
            # retained is the factor the flux beside it is inflated by.
            "gas_support": support,
            # REPORT-ONLY, and a violation names the CLAIMED line as the
            # suspect, not the missing one: on a passive galaxy "Halpha
            # absent" is the correct answer. Nothing here may reject a row
            # until the significance floor has an empirical null behind it.
            "presence_violations": absence,
            # An empty list above means "every pair passed" and "no pair
            # could be tested" identically. This says which.
            "presence_coverage": coverage,
            "delta_chi2": fit.delta_chi2,
            "n_minima": len(fit.minima),
            # The blind statistic comes from the coarse pass when there was
            # one: it is the grid that spanned the whole redshift range.
            "scan_delta_chi2": None if scan is None else scan.delta_chi2,
            "scan_z_step": None if scan is None else scan.z_step,
            "light_fractions": fit.light_fractions}
        row["status"] = "ok"
    except Exception as err:
        row["error"] = f"{type(err).__name__}: {err}"
        finalize_run(run_dir, manifest, row)
        raise
    finalize_run(run_dir, manifest, row)
    return row


def write_fit(run_dir: str | Path, fit: LinearFit, prepared: dict,
              scan: SpectrumScan | None = None,
              support: dict | None = None,
              absence: list | None = None,
              measurements: dict | None = None,
              absorption_measurements: dict | None = None) -> None:
    """Write fit.json and model.npz into a staged run directory."""
    run_dir = Path(run_dir)
    (run_dir / "fit.json").write_text(json.dumps({
        "redshift": fit.redshift, "redshift_error": fit.redshift_error,
        "sigma_kms": fit.sigma_kms, "sigma_error": fit.sigma_error,
        # A dispersion held at sigma_min/sigma_max is not a measurement, and
        # the Hessian error beside it describes a curvature the bound
        # overrode.
        "sigma_pinned": fit.sigma_pinned,
        "error_method": prepared["linear"]["error_method"],
        "chi2": fit.chi2, "dof": fit.dof, "n_clipped": fit.n_clipped,
        # The grid's chi2 values come from grid_n_poly_iter iterations and
        # the fit's from n_poly_iter, so the two must never be differenced.
        "delta_chi2": fit.delta_chi2,
        "grid_n_poly_iter": fit.grid_n_poly_iter,
        "minima": [asdict(m) for m in fit.minima],
        # The bands as resolved, not as configured: both may be null in the
        # config, and a reader of this file should never have to re-derive
        # which band the light fractions below were normalized over.
        "poly_domain": list(prepared["poly_domain"]),
        "poly_wave_frame": prepared["linear"]["poly_wave_frame"],
        "normalize_range": list(prepared["normalize_range"]),
        "transmission": prepared["linear"]["transmission"],
        "gas": prepared["linear"]["gas"],
        # Where the LIBRARY is broader than the instrument the extra
        # broadening is zero, so the model cannot produce a feature as narrow
        # as the data holds. `sigma_kms` and `light_fractions` are then
        # describing the library's width rather than the galaxy's, and a
        # consumer has no other way to know it. `width_ratio` near 1 is the
        # ordinary grid coarseness; several is a resolution cliff.
        "lsf_undersampled": undersampling_report(prepared, fit),
        "gas_fluxes": fit.gas_fluxes,
        # Fraction of the fitted continuum each interstellar column removes
        # at line center. Not a flux: the column is unit-PEAK and scaled by
        # the continuum, so 1.0 is a black core and a value above 1 says the
        # continuum is wrong, not that the line is deep.
        "absorption": prepared["linear"]["absorption"],
        "absorption_depths": fit.absorption_depths,
        # A negative polynomial is not itself wrong -- it absorbs continuum
        # shape as well as calibration. It is reported for its effect on the
        # GAS columns: a line contributes `poly * G * a` with G and a both
        # non-negative, so where the polynomial is negative an emission
        # column renders as absorption while `gas_fluxes` still reports the
        # positive amplitude. REPORTED, never enforced.
        "poly_min": fit.poly_min,
        "poly_fraction_negative": fit.poly_fraction_negative,
        # Line name -> the column carrying it. A ratio lock collapses
        # [OIII]4959 and [OIII]5007 into one column named [OIII], so every
        # key above is a COLUMN name and a consumer joining a resolved line
        # list against them loses the locked members silently -- a missing
        # row and a renamed key are indistinguishable at a join. The mapping
        # is a property of this fit's configuration, so it belongs in this
        # file rather than being re-derived from ratio_locked by each reader.
        "gas_column_of": (None if prepared["gas"] is None
                          else prepared["gas"].column_of),
        "gas_support": support,
        "gas_measurements": measurements,
        # Beside absorption_depths as gas_measurements sits beside
        # gas_fluxes: a depth is an amplitude, and whether that amplitude is
        # distinguishable from zero is a separate question.
        "absorption_measurements": absorption_measurements,
        "presence_violations": absence,
        "lsf": prepared["linear"]["lsf"],
        "template_resolution": prepared["linear"]["template_resolution"],
        "scan": None if scan is None else {
            "z_step": scan.z_step, "sigma_kms": scan.sigma_kms,
            "n_poly_iter": scan.n_poly_iter,
            "delta_chi2": scan.delta_chi2,
            "minima": [asdict(m) for m in scan.minima]},
        "flux_unit": FLAM_UNIT,
        # Reported, not enforced: an empty list means nothing was CHECKABLE,
        # not that the line set is sound.
        "physics_violations": [
            {"kind": v.kind, "lines": list(v.lines), "observed": v.observed,
             "bound": v.bound, "detail": v.detail}
            for v in fit.physics_violations],
        "velocity_floor_kms": fit.velocity_floor_kms,
        "n_gas_lines_in_band": sum(
            1 for f in fit.gas_fluxes.values() if f is not None and f > 0),
        "amplitudes": {name: float(a)
                       for name, a in zip(fit.names, fit.stellar_amplitudes)},
        "light_fractions": fit.light_fractions,
        "chebyshev_coefficients": [float(c)
                                   for c in fit.chebyshev_coefficients],
        "digests": prepared["digests"],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(run_dir / "model.npz",
                        wave_vac=prepared["wave_vac"],
                        poly_wave=prepared["poly_wave"],
                        flux=prepared["flux"], error=prepared["error"],
                        transmission=prepared["transmission"],
                        model=fit.model, fitted=fit.fitted,
                        redshift_grid=fit.redshift_grid,
                        sigma_grid=fit.sigma_grid, chi2_grid=fit.chi2_grid,
                        **({} if scan is None else {
                            "coarse_redshift_grid": scan.redshift_grid,
                            "coarse_chi2": scan.chi2_grid}))
