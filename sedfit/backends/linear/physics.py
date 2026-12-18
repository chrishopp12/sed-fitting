"""
physics.py

Physical Coherence of a Fitted Emission-Line Set
---------------------------------------------------------

The gas basis constrains almost nothing: NNLS enforces non-negativity and the
ratio-locked groups fix two same-upper-level doublets. Everything else is a
free amplitude, so a set of line fluxes can come back internally impossible --
Hgamma brighter than Hbeta, a density doublet outside its own limits, an
auroral line rivaling its nebular partner.

This module REPORTS those, it does not prevent them. Nothing here changes a
fitted value, so a fit's numbers are identical whether or not it is called.

Requirements:
    numpy
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from sedfit.core.fitconfig import (LINEAR_GAS_DENSITY_LIMITS,
                                   LINEAR_GAS_RATIO_MARGIN)

C_KMS = 299792.458

# ------------------------------------
# Bounds
# ------------------------------------
# Case B recombination. Dust reddening only ever INCREASES each of these,
# because the numerator is the redder line -- so each is a one-sided LOWER
# bound that holds for any non-negative extinction, with no dust law assumed
# and nothing tuned. This is what makes the Balmer series checkable without
# knowing the reddening: the decrement is a measurement, its ORDERING is not.
#
# The floors are Storey & Hummer (1995) at the hot end of the tabulated
# range (3e4 K), where each decrement is smallest, so no photoionized
# temperature sits below one.
#
# THEY MUST NOT BE A REJECTION CRITERION. Real spectra fall below the
# Halpha/Hbeta floor at a rate that tracks SIGNAL-TO-NOISE rather than
# astrophysics (Gunawardhana et al. 2013), much of it a systematic
# underestimate of the Hbeta stellar absorption (Groves et al. 2012). A
# ratio is evidence only when both terms are measured, and this module
# cannot know whether they were.
BALMER_MINIMUM = (
    ("Halpha", "Hbeta", 2.70),
    ("Hbeta", "Hgamma", 2.09),
    ("Hgamma", "Hdelta", 1.79),
)

# Two-sided, because these are density diagnostics bounded by their own low-
# and high-density limits.
#
# The limits carry a MARGIN and it is not cosmetic. A genuinely diffuse
# source sits AT the low-density asymptote, so symmetric measurement noise
# scatters it across a bound placed exactly there about half the time, at
# any signal-to-noise. The margin is 10% of the limit, wide enough to clear
# that scatter while a grossly broken ratio (3.0, an inverted doublet) still
# fires. Tighten it only with flux errors in hand, which would let the test
# ask the right question: is the ratio outside the limit by more than its
# own uncertainty?
# One source for the limits, shared with the `ratio_bounded` cone so the
# reported check and the fitted constraint cannot drift apart.
_DENSITY_MARGIN = LINEAR_GAS_RATIO_MARGIN
DENSITY_DOUBLETS = tuple(
    (lines[1], lines[0], low, high)
    for _, lines, low, high in LINEAR_GAS_DENSITY_LIMITS)

# Auroral over nebular, a temperature diagnostic. The table is EMPTY, so
# `check_ratios` reports no `kind == "temperature"`; the loop below and any
# consumer reading that kind still work.
#
# A ceiling here has nothing to catch. At n_e <~ 1e4 the ratio SATURATES at
# 0.169 as T -> infinity, so any bound above that is unreachable at
# photoionized temperature and exceeding it needs n_e >~ 1e6.
#
# The line itself is deliberately KEPT in the basis: its PRESENCE is
# informative where its brightness is not, and `check_presence` reads
# presence alone.
AURORAL_MAXIMUM: tuple = ()

# Rest-wavelength uncertainty from NIST level data. It is a floor on any
# velocity derived from these lines and no S/N removes it, so a joint fit
# weighting a 2.9 km/s species equally with a 0.2 km/s one is letting the
# worst-known lines set the answer.
REST_FLOOR_KMS = {
    "[OII]3727": 0.2, "[OII]3730": 0.2, "[NeIII]3869": 2.3,
    "Hdelta": 0.2, "Hgamma": 0.2, "[OIII]4363": 0.2, "HeII4686": 0.2,
    "Hbeta": 0.2, "[OIII]4959": 0.2, "[OIII]5007": 0.2,
    "[OI]6300": 0.2, "[OI]6364": 0.2, "[NII]6548": 2.9, "Halpha": 0.4,
    "[NII]6584": 2.9, "[SII]6716": 1.0, "[SII]6731": 1.0,
    "[ArIII]7136": 1.7, "[SIII]9069": 2.9, "[SIII]9531": 2.9,
    # The only rest-UV entry, and it is here because it is LARGE: the C II]
    # 4P levels carry +-0.3 cm-1, which is +-2.09 km/s at 2326 A. Adding a
    # large floor can only make the reported maximum more conservative.
    # The Fe II fine-structure lines are deliberately absent at 0.013 km/s --
    # a small floor would turn this function's honest None into a near-zero
    # number for a UV fit whose other lines still carry none.
    "CII]2326": 2.1,
}

# Pairs where one line is ALWAYS the brighter, for reasons that hold at any
# temperature, density and abundance -- so detecting the fainter without the
# brighter is incoherent whatever the fluxes were. Same one-sided logic as
# BALMER_MINIMUM, which is why `check_presence` reads both.
BRIGHTER_PARTNER = (
    ("[OIII]5007", "[OIII]4363",
     "the auroral line is 10-100x fainter than the nebular one at any "
     "photoionized temperature"),
    ("[OIII]", "[OIII]4363",
     "the same bound against the locked 4959/5007 group, where the column "
     "carries the group's name instead of the member's"),
    ("Hbeta", "HeII4686",
     "gas ionized enough to emit He II 4686 recombines hydrogen far more "
     "strongly; the ratio stays well below 1 even in the most extreme "
     "sources"),
    # The flux-free half of IONIZATION_MAXIMUM, and the half that catches the
    # extreme case. A ratio bound needs both lines measurable, so a
    # denominator clamped to zero -- which is what NNLS returns for a line
    # that is absent -- makes the ratio unbounded and the bound unusable at
    # exactly the point it is most certainly broken. Presence has no such
    # floor: [OI] 6300 without Halpha is incoherent whatever the fluxes were.
    ("Halpha", "[OI]",
     "[OI] 6300 comes from the partially ionized edge of a region whose core "
     "is recombining hydrogen; there is no gas that emits one without the "
     "other"),
    ("Halpha", "[OI]6300",
     "the same bound against an unlocked line list, where the column keeps "
     "its own name"),
)

# Ratios bounded ABOVE by where the emission can come from at all, rather
# than by temperature or density. Named with ALIASES because the first entry
# of each tuple is a ratio-locked group name and the second is the bare line:
# a bound that names only one of them is disarmed by the config that happens
# to lock the other.
#
# This is a cross-species ratio and stays a measurement under any lock, unlike
# a within-doublet bound, which a lock turns into an assumption and SHOULD
# skip.
IONIZATION_MAXIMUM = (
    (("[OI]", "[OI]6300"), ("Halpha",), 3.0,
     "[OI] 6300 comes from a partially ionized zone and sits far below "
     "Halpha in photoionized gas; even shocks and LINERs reach only about 1, "
     "so a ratio this large is not gas"),
)

# Below this a line is not measured well enough for a ratio to mean anything.
_MIN_FLUX_FRACTION = 1e-3


@dataclass(frozen=True)
class Violation:
    """One physical bound a fitted line set does not respect."""

    kind: str
    lines: tuple[str, ...]
    observed: float | None
    bound: float
    detail: str


def _resolve(fluxes: dict, aliases: tuple[str, ...]) -> str | None:
    """The first alias a flux set actually carries, or None."""
    for name in aliases:
        if name in fluxes:
            return name
    return None


def _usable(fluxes: dict, *names: str) -> bool:
    """Whether a ratio of these lines means anything.

    The floor is relative to the BRIGHTEST MEMBER OF THIS PAIR, not to the
    brightest column in the set: a floor scaled to the whole set is pushed
    above every other line by one runaway column, so the more extreme the
    ratio the more certainly the check is skipped.
    """
    if not all(name in fluxes for name in names):
        return False
    values = [fluxes[name] for name in names]
    # None is `gas_fluxes`'s fourth state: the column had no support, so its
    # amplitude is UNDETERMINED rather than small. Presence in the dict is
    # not enough -- a bound cannot be tested against a quantity that was not
    # measurable, and comparing one raises rather than returning False.
    if any(v is None for v in values):
        return False
    scale = max(values)
    return all(v > _MIN_FLUX_FRACTION * scale for v in values)


def check_ratios(fluxes: dict) -> list[Violation]:
    """Bounds a fitted line set violates. Empty means nothing was checkable.

    Parameters
    ----------
    fluxes : dict
        Component name to fitted line flux, e.g. `LinearFit.gas_fluxes`.
        Names absent or at negligible flux are skipped rather than failed:
        a line that was not measured cannot violate anything.

    Returns
    -------
    violations : list of Violation
    """
    out: list[Violation] = []
    for red, blue, floor in BALMER_MINIMUM:
        if not _usable(fluxes, red, blue):
            continue
        ratio = fluxes[red] / fluxes[blue]
        if ratio < floor:
            out.append(Violation(
                "balmer", (red, blue), ratio, floor,
                f"{red}/{blue} = {ratio:.3f} is below the case B minimum "
                f"{floor}; dust can only raise this ratio, so no reddening "
                f"explains it"))
    for a, b, low, high in DENSITY_DOUBLETS:
        if not _usable(fluxes, a, b):
            continue
        ratio = fluxes[a] / fluxes[b]
        lo, hi = low * (1 - _DENSITY_MARGIN), high * (1 + _DENSITY_MARGIN)
        if not lo <= ratio <= hi:
            out.append(Violation(
                "density", (a, b), ratio, lo if ratio < lo else hi,
                f"{a}/{b} = {ratio:.3f} is outside the density-diagnostic "
                f"range [{low}, {high}] by more than the {_DENSITY_MARGIN:.0%} "
                f"margin a source sitting at a limit needs"))
    for numerator, denominator, ceiling, why in IONIZATION_MAXIMUM:
        top = _resolve(fluxes, numerator)
        bottom = _resolve(fluxes, denominator)
        if top is None or bottom is None or not _usable(fluxes, top, bottom):
            continue
        ratio = fluxes[top] / fluxes[bottom]
        if ratio > ceiling:
            out.append(Violation(
                "ionization", (top, bottom), ratio, ceiling,
                f"{top}/{bottom} = {ratio:.3f} exceeds {ceiling}: {why}"))
    for auroral, nebular, ceiling in AURORAL_MAXIMUM:
        if not _usable(fluxes, auroral, nebular):
            continue
        ratio = fluxes[auroral] / fluxes[nebular]
        if ratio > ceiling:
            out.append(Violation(
                "temperature", (auroral, nebular), ratio, ceiling,
                f"{auroral}/{nebular} = {ratio:.3f} exceeds {ceiling}, which "
                f"no photoionized temperature reaches"))
    return out


def check_presence(detected: Iterable[str], present: Iterable[str],
                   in_band: Iterable[str], *, fluxes: dict | None = None,
                   limits: dict | None = None,
                   n_sigma: float = 3.0) -> list[Violation]:
    """A line claimed without a brighter partner that was reachable.

    Flux-free, and that is the point: every ratio in `BALMER_MINIMUM` is a
    one-sided lower bound, so the redder line is ALWAYS the brighter one. If
    the fainter member was detected and the brighter was in band and was not,
    the set is incoherent whatever the fluxes were.

    THE TWO ROLES TAKE DIFFERENT SETS, and that asymmetry is the whole guard.
    Claiming a detection is a strong statement and takes the high bar;
    asserting a line is missing is also a strong statement, and takes the low
    one. A single set doing both jobs is wrong in one direction or the other:
    at a low bar it fires on noise, at a high bar it calls a 2-sigma line
    absent.

    Parameters
    ----------
    detected : iterable of str
        LINE names whose amplitude clears the significance floor -- the CLAIM
        half of each pair. NNLS cannot return a negative amplitude, so a
        column fed pure noise comes back positive every time; a set built from
        "amplitude > 0" is not a detection set and makes this check fire on
        noise.
    present : iterable of str
        LINE names carrying any positive amplitude at all -- the ABSENCE half.
        Deliberately the lower bar, so a line has to be at exactly zero before
        this reports it missing.
    in_band : iterable of str
        LINE names observable at this redshift. Derive this from
        `GasBasis.support`, NOT from a zero flux: a flux of 0.0 means both
        "not there" and "could not have been there", and reading the second
        as the first reports a violation for a line nothing could have seen.
    fluxes, limits : dict, optional
        Line fluxes, and the 1-sigma amplitude a line of that width could
        hide under at each position (`flux_matched_error` from
        `measure_gas`). Given both, an absence must also be INFORMATIVE: the
        bound's required brightness has to exceed `n_sigma` times the limit
        at the missing line, or the data could never have shown it and its
        absence is not evidence. Omit them for the flux-free behavior.
    n_sigma : float
        How far above the limit the required brightness must sit. 3.0 by
        default, matching the detection floor on the other side of the pair.

    All three are LINE names. Translate a locked group's members through
    `GasBasis.column_of` before asking -- `[OIII]5007` lives inside the
    `[OIII]` column and is not a key in `gas_fluxes`.

    Notes
    -----
    This check answers "is this line set self-consistent", and nothing else.
    It cannot tell a real line from a sky residual or an extraction artifact,
    both of which are genuine excursions in the data -- those need a
    wavelength screen and a second extraction respectively.

    A violation does NOT say the redshift is wrong. On a passive galaxy
    "Halpha absent" is the CORRECT answer -- there is no star formation to
    produce it -- so the anomaly a violation points at is the line that was
    claimed, not the one that is missing.

    Returns
    -------
    violations : list of Violation
    """
    detected, present = set(detected), set(present)
    in_band = set(in_band)
    testable = fluxes is not None and limits is not None
    out: list[Violation] = []
    pairs = [(b, f, f"at least {floor}x brighter", floor)
             for b, f, floor in BALMER_MINIMUM]
    pairs += [(b, f, why, 1.0) for b, f, why in BRIGHTER_PARTNER]
    for brighter, fainter, why, bound in pairs:
        if fainter in detected and brighter in in_band \
                and brighter not in present:
            if testable:
                # An absence is evidence only where the data could have shown
                # the line. The bound needs `brighter` at `bound` times the
                # fainter's flux; if that sits under the noise at its own
                # position, not seeing it says nothing about the gas.
                limit = limits.get(brighter)
                seen = fluxes.get(fainter)
                if seen is None:
                    continue
                need = bound * float(seen)
                if limit is None or not (need >= n_sigma * float(limit)):
                    continue
            out.append(Violation(
                "absence", (brighter, fainter), None, bound,
                f"{fainter} is identified but {brighter} is in band and is "
                f"not; {why}"))
    return out


def presence_coverage(detected: Iterable[str], present: Iterable[str],
                      in_band: Iterable[str]) -> dict:
    """How many of the presence pairs this fit could have tested.

    An empty violation list means two different things and nothing in it
    distinguishes them: every pair was tested and passed, or no pair could be
    tested at all -- every listed line out of band or carrying too few clean
    channels. That silence is a different verdict from a coherent line set
    and should not be reported as one.

    A pair is CHECKABLE when its fainter member is detected and its brighter
    member is in band; only then can the brighter member's absence mean
    anything. Same asymmetry as `check_presence` itself: the claim takes the
    high bar and the absence the low one.

    Returns
    -------
    dict with `defined` (pairs the tables carry), `checkable` (pairs this
    fit could have tested) and `pairs` (their names).
    """
    detected, present = set(detected), set(present)
    in_band = set(in_band)
    pairs = [(b, f) for b, f, _ in BALMER_MINIMUM]
    pairs += [(b, f) for b, f, _ in BRIGHTER_PARTNER]
    checkable = [(b, f) for b, f in pairs
                 if f in detected and b in in_band]
    return {"defined": len(pairs), "checkable": len(checkable),
            "pairs": [f"{b}/{f}" for b, f in checkable]}


def velocity_floor_kms(names: Iterable[str]) -> float | None:
    """The worst rest-wavelength floor among these lines, or None.

    A velocity from a joint fit cannot be better than its worst-known line
    unless the fit is weighted, which this backend does not do.

    **None means UNKNOWN, not zero.** `REST_FLOOR_KMS` covers the optical
    list only; every rest-UV line is absent from it, including ones whose
    floor is large and documented -- HeII1640 is a 7-component blend spanning
    36.6 km/s. So a fit built from UV lines alone, which is what a z > 1
    object gives, returns None here and it reads as "no floor" when it means
    "no line in this fit has a declared one".
    """
    floors = [REST_FLOOR_KMS[n] for n in names if n in REST_FLOOR_KMS]
    return max(floors) if floors else None
