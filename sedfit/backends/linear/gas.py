"""
gas.py

Analytic Emission-Line Columns
---------------------------------------------------------

Nebular lines as extra NNLS columns, built as Gaussians at observed
wavelength rather than resampled from template files. Each column carries
unit integrated flux, so its amplitude reads as a line flux.

Data products:
    sedfit/data/lines/<set>.txt
        two whitespace-separated columns, component name and rest VACUUM
        wavelength [A]; blank lines and '#' comments ignored

Requirements:
    numpy
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from sedfit.backends.linear.basis import C_KMS
from sedfit.core.fitconfig import LINEAR_GAS_RATIO_LOCKED

PACKAGED_LINE_DIR = Path(__file__).resolve().parents[2] / "data" / "lines"
LINE_SUFFIX = ".txt"

# Intrinsic nebular dispersion. A symmetric kernel does not move a line
# centroid, so the redshift is insensitive to this at first order; it sets
# the amplitude, which is why it is recorded.
GAS_SIGMA_KMS_DEFAULT = 100.0

# Gaussian half-width beyond which a line contributes nothing measurable.
_HALF_WIDTHS = 6.0
_SQRT_2PI = np.sqrt(2.0 * np.pi)


def packaged_line_lists() -> list[str]:
    """Names of the line lists shipped with the package, sorted."""
    if not PACKAGED_LINE_DIR.is_dir():
        return []
    return sorted(p.stem for p in PACKAGED_LINE_DIR.glob(f"*{LINE_SUFFIX}"))


def resolve_line_list(lines: str | Path) -> Path:
    """The file a config's `gas.lines` field names.

    Parameters
    ----------
    lines : str or Path
        A filesystem path, or the name of a packaged list.

    Returns
    -------
    path : Path
        The resolved file.
    """
    spec = Path(lines).expanduser()
    if spec.is_file():
        return spec
    packaged = PACKAGED_LINE_DIR / f"{lines}{LINE_SUFFIX}"
    if packaged.is_file():
        return packaged
    raise ValueError(f"gas.lines={str(lines)!r} is not a file or a packaged "
                     f"list; packaged lists are {packaged_line_lists()}")


def read_line_list(path: str | Path) -> dict[str, float]:
    """Component names and their rest vacuum wavelengths, in file order."""
    path = Path(path)
    lines: dict[str, float] = {}
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(),
                                  start=1):
        text = text.split("#", 1)[0].strip()
        if not text:
            continue
        fields = text.split()
        if len(fields) != 2:
            raise ValueError(f"{path}:{number}: expected 'name wavelength', "
                             f"got {text!r}")
        name, wave = fields[0], float(fields[1])
        if name in lines:
            raise ValueError(f"{path}:{number}: {name!r} is listed twice")
        if not np.isfinite(wave) or wave <= 0:
            raise ValueError(f"{path}:{number}: {name!r} has wavelength {wave}")
        lines[name] = wave
    if not lines:
        raise ValueError(f"{path}: no lines")
    return lines


class GasBasis:
    """Emission-line columns for the NNLS design matrix.

    One column per ratio-locked group and one per remaining free line, each
    normalized to unit integrated flux so its amplitude is a line flux in the
    fit's flux unit times Angstrom.

    Parameters
    ----------
    lines : dict[str, float]
        Component names to rest vacuum wavelengths [A].
    sigma_kms : float
        Intrinsic nebular dispersion. [default: 100.0]
    ratio_locked : sequence of dict or None
        Groups entering as one column, each with 'name', 'lines' and
        'ratios'. None takes RATIO_LOCKED_DEFAULT; an empty sequence locks
        nothing. [default: None]
    ratio_bounded : sequence of dict
        Pairs whose flux ratio is confined to an interval, each with 'name',
        'lines' (two) and 'bounds' (low, high). Each enters as the two
        extreme rays of the cone the bound describes, so the pair keeps its
        two degrees of freedom and loses only the ratios physics forbids.
        Empty bounds nothing. [default: ()]
    """

    def __init__(self, lines: dict[str, float], *,
                 sigma_kms: float = GAS_SIGMA_KMS_DEFAULT,
                 ratio_locked: Sequence[dict] | None = None,
                 ratio_bounded: Sequence[dict] = ()) -> None:
        if sigma_kms <= 0:
            raise ValueError(f"gas sigma_kms must be positive, got {sigma_kms}")
        self.lines = dict(lines)
        self.sigma_kms = float(sigma_kms)
        groups = (LINEAR_GAS_RATIO_LOCKED if ratio_locked is None
                  else tuple(ratio_locked))

        self.names: list[str] = []
        self.components: list[list[tuple[float, float]]] = []
        self.report: list[tuple[str, list[tuple[int, float]]]] = []
        self._column_of: dict[str, str] = {}
        locked: dict[str, str] = {}
        for group in groups:
            name, members = group["name"], list(group["lines"])
            present = [m for m in members if m in self.lines]
            # A list that simply has no [OIII] is not an error; one carrying
            # half a locked pair is, since the present member would be fit
            # free and the lock would silently not apply.
            if not present:
                continue
            if len(present) < len(members):
                raise ValueError(
                    f"gas group {name!r} names {sorted(set(members) - set(present))}, "
                    f"which are not in the line list")
            ratios = np.asarray(group["ratios"], float)
            if ratios.size != len(members):
                raise ValueError(f"gas group {name!r}: {len(members)} lines "
                                 f"against {ratios.size} ratios")
            if not np.all(np.isfinite(ratios)) or not np.all(ratios > 0):
                raise ValueError(f"gas group {name!r}: every ratio must be "
                                 f"finite and positive")
            for member in members:
                if member in locked:
                    raise ValueError(f"{member!r} is in both {locked[member]!r} "
                                     f"and {name!r}")
                locked[member] = name
            if name in self.names:
                raise ValueError(f"gas group {name!r} is declared twice")
            self.names.append(name)
            self.components.append(
                [(self.lines[m], float(r / ratios.sum()))
                 for m, r in zip(members, ratios)])
            self.report.append((name, [(len(self.names) - 1, 1.0)]))
            for member in members:
                self._column_of[member] = name

        for group in tuple(ratio_bounded):
            name, members = group["name"], list(group["lines"])
            if len(members) != 2:
                raise ValueError(f"gas bound {name!r} needs exactly two "
                                 f"lines, got {len(members)}")
            absent = [m for m in members if m not in self.lines]
            if len(absent) == len(members):
                continue
            if absent:
                raise ValueError(
                    f"gas bound {name!r} names {sorted(absent)}, which are "
                    f"not in the line list")
            low, high = (float(b) for b in group["bounds"])
            if not np.isfinite([low, high]).all() or low <= 0 or high <= low:
                raise ValueError(f"gas bound {name!r}: bounds must satisfy "
                                 f"0 < low < high, got ({low}, {high})")
            for member in members:
                if member in locked:
                    raise ValueError(f"{member!r} is in both {locked[member]!r} "
                                     f"and {name!r}")
                locked[member] = name
            rays = []
            for tag, ratio in (("lo", low), ("hi", high)):
                column = f"{name}|{tag}"
                if column in self.names:
                    raise ValueError(f"gas bound {name!r} is declared twice")
                self.names.append(column)
                self.components.append(
                    [(self.lines[members[0]], 1.0 / (1.0 + ratio)),
                     (self.lines[members[1]], ratio / (1.0 + ratio))])
                rays.append((len(self.names) - 1, ratio))
            self.report.append(
                (members[0], [(k, 1.0 / (1.0 + r)) for k, r in rays]))
            self.report.append(
                (members[1], [(k, r / (1.0 + r)) for k, r in rays]))
            for member in members:
                self._column_of[member] = member

        for name, rest in self.lines.items():
            if name in locked:
                continue
            if name in self.names:
                raise ValueError(f"{name!r} is both a line and a group name")
            self.names.append(name)
            self.components.append([(rest, 1.0)])
            self.report.append((name, [(len(self.names) - 1, 1.0)]))
            self._column_of[name] = name

    @property
    def n_columns(self) -> int:
        return len(self.names)

    @property
    def column_of(self) -> dict[str, str]:
        """Which column carries each line, by name.

        A ratio-locked group enters as ONE column under the group's name, so
        `[OIII]5007` is not a key in `gas_fluxes` -- it lives inside `[OIII]`.
        Any check that names a line has to translate through this or it looks
        up a key that is not there and silently passes.

        A ratio-BOUNDED pair is the other way round: it spans two columns and
        its members keep their own reported fluxes, so each maps to itself.
        """
        return dict(self._column_of)

    @property
    def columns_of(self) -> dict[str, tuple[str, ...]]:
        """Which DESIGN columns carry each reported line, by name.

        `column_of` answers a different question and its answer is not always
        a design column: a ratio-BOUNDED member maps to itself, while the
        design holds only the cone's rays (`[OII]|lo`, `[OII]|hi`). Anything
        indexing a per-column product -- `measure_gas` is keyed that way --
        has to come through here, or the lookup misses and the line silently
        drops out of every set built from it.
        """
        return {name: tuple(self.names[k] for k, _ in terms)
                for name, terms in self.report}

    def line_fluxes(self, amplitudes: np.ndarray) -> dict[str, float]:
        """Reported fluxes from the gas block's column amplitudes.

        One entry per locked group, per bounded member and per free line, in
        the order `report` declares.
        """
        amps = np.asarray(amplitudes, float)
        if amps.size != self.n_columns:
            raise ValueError(f"{self.n_columns} gas columns against "
                             f"{amps.size} amplitudes")
        return {name: float(sum(w * amps[k] for k, w in terms))
                for name, terms in self.report}

    def design(self, wave_vac_obs: np.ndarray, redshift: float, *,
               lsf_sigma_kms: np.ndarray | None = None,
               width_scale: float = 1.0) -> np.ndarray:
        """(n_columns, npix) line rows at the observed vacuum wavelengths.

        Parameters
        ----------
        wave_vac_obs : np.ndarray
            Observed vacuum wavelengths [A], increasing.
        redshift : float
            The redshift the lines sit at.
        lsf_sigma_kms : np.ndarray or None
            Instrument line-spread width over `wave_vac_obs`, added in
            quadrature to the nebular dispersion. [default: None]
        width_scale : float
            Multiplies the resolved profile width, intrinsic and instrument
            together, so the column keeps its shape and its unit integral and
            only its width changes. 1.0 is the fitted basis. [default: 1.0]

        Returns
        -------
        rows : np.ndarray
            One row per column, zero where a line falls outside the band.
        """
        if width_scale <= 0:
            raise ValueError(f"width_scale must be positive, got {width_scale}")
        wave = np.asarray(wave_vac_obs, float)
        rows = np.zeros((self.n_columns, wave.size))
        for row, component in zip(rows, self.components):
            for rest, weight in component:
                center = rest * (1.0 + redshift)
                sigma_kms = self.sigma_kms
                if lsf_sigma_kms is not None:
                    sigma_kms = float(np.hypot(
                        sigma_kms, np.interp(center, wave, lsf_sigma_kms)))
                sigma_kms *= width_scale
                sigma_A = center * sigma_kms / C_KMS
                lo = int(np.searchsorted(wave, center - _HALF_WIDTHS * sigma_A))
                hi = int(np.searchsorted(wave, center + _HALF_WIDTHS * sigma_A))
                if hi <= lo:
                    continue
                offset = (wave[lo:hi] - center) / sigma_A
                row[lo:hi] += weight * np.exp(-0.5 * offset ** 2) / (
                    _SQRT_2PI * sigma_A)
        return rows

    def support(self, wave_vac_obs: np.ndarray, redshift: float, *,
                lsf_sigma_kms: np.ndarray | None = None,
                fitted: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """What each column actually rests on at one redshift.

        Called ONCE at the fitted redshift, not per trial: `design` is the hot
        path and returns an array every caller treats as one.

        Parameters
        ----------
        wave_vac_obs : np.ndarray
            Observed vacuum wavelengths [A], increasing.
        redshift : float
            The redshift to report support at; use the fitted one.
        lsf_sigma_kms : np.ndarray or None
            The same instrument width `design` was given, or the two disagree.
            [default: None]
        fitted : np.ndarray or None
            The fit mask. None counts every pixel. [default: None]

        Returns
        -------
        n_pixels : np.ndarray
            Fitted pixels where the column is non-zero, one per column. **Zero
            means the line was never observable at this redshift**, which is
            the 'in band' predicate a presence check needs. Deriving that from
            a zero FLUX instead reads a never-observable line as a measured
            absence, and reports a violation for a line nothing could have
            seen.
        retained : np.ndarray
            The fraction of each column's unit integrated flux falling on
            those pixels, as a discrete sum -- so a whole column gives 1.0 to
            the sampling's accuracy rather than exactly, carrying a Poisson
            aliasing term of order 2*exp(-2 pi^2 sigma^2/dx^2), negligible
            against the dynamic range this exists to measure. A whole column
            integrates to 1.0, so **a reported amplitude is inflated by
            1 / retained**. A pixel count cannot separate a well-sampled
            column from a barely-sampled one, because it does not know where
            in the Gaussian the pixels sit; this can, and a threshold belongs
            on it.

        Notes
        -----
        Counting FITTED pixels rather than merely non-zero design matters: a
        line under a mask window has full design support and no fitted
        support, and is then unconstrained rather than extrapolated -- a
        different state with the same symptom.
        """
        wave = np.asarray(wave_vac_obs, float)
        rows = self.design(wave, redshift, lsf_sigma_kms=lsf_sigma_kms)
        keep = (np.ones(wave.size, bool) if fitted is None
                else np.asarray(fitted, bool))
        live = (rows != 0.0) & keep[None, :]
        width = np.gradient(wave)
        return (live.sum(axis=1),
                (np.where(live, rows, 0.0) * width[None, :]).sum(axis=1))
