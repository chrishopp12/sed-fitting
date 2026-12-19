#!/usr/bin/env python3
"""
make_brown14_vac.py

Regenerate the Vacuum-Wavelength Brown et al. (2014) Templates
---------------------------------------------------------

Writes the vacuum-wavelength copies of the Brown et al. (2014) atlas that
sedfit ships, `brown14_vac` and the Brown half of `brown14_vac_cosmos160`,
from the atlas as published (`brown14`). The atlas joins rows of different
origin, named in its fourth column, and converts none of them, so each keeps
its source's wavelength scale:

  - observed optical spectra (source 1): ground-based, in air
  - MAGPHYS model rows (source 0): Bruzual & Charlot (2003) populations,
    whose STELIB spectra (STELIB_RANGE_AA) are calibrated against
    ground-based arc lamps, in air; their theoretical extensions outside
    that range are taken as vacuum
  - AKARI (2) and Spitzer IRS (3) spectra: measured in space, in vacuum

So the rest wavelength of an optical-spectrum row above AIR_LIMIT_AA, and of
a model row inside STELIB_RANGE_AA, is converted, and every other row keeps
its published wavelength:

    vacuum = air * n(vacuum), with Morton (2000)'s index of refraction
    n - 1 = 8.34254e-5 + 2.406147e-2 / (130 - s^2) + 1.5998e-4 / (38.9 - s^2),
    s = 1e4 / vacuum [1/micron], iterated to its fixed point.

Fluxes, observed wavelengths and the source column are written as published.
The COSMOS templates in `brown14_vac_cosmos160` are not touched.

Data products:
    sedfit/data/templates/brown14_vac/*_spec.dat
    sedfit/data/templates/brown14_vac_cosmos160/*_spec.dat
        four columns, as published, with the rest wavelength in vacuum

Requirements:
    numpy

Usage:
    python tools/make_brown14_vac.py [--check]

Notes:
    `--check` compares what would be written against the shipped files,
    row by row and by source, and writes nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# ------------------------------------
# Constants
# ------------------------------------

TEMPLATES = Path(__file__).resolve().parent.parent / "sedfit" / "data" / "templates"
PUBLISHED_SET = "brown14"
VACUUM_SETS = ("brown14_vac", "brown14_vac_cosmos160")
AIR_LIMIT_AA = 2000.0
STELIB_RANGE_AA = (3200.0, 9500.0)
SOURCE_COLUMN = 3
MODEL = 0
OPTICAL_SPECTRUM = 1
SOURCE_NAMES = {0: "model", 1: "optical spectrum", 2: "AKARI", 3: "Spitzer IRS"}
ROW_FORMAT = "%14.6f %.6e %.6e %.6e"
NOTE = ("# CONVERTED air -> vacuum (Morton 2000) by sedfit: optical-spectrum rows (source 1) above 2000 A "
        "and model rows (source 0) within 3200-9500 A, the STELIB range of the Bruzual & Charlot (2003) "
        "populations behind MAGPHYS; Akari, Spitzer IRS and the other model rows are vacuum as published "
        "and unchanged.")
MAX_ITERATIONS = 20


# ------------------------------------
# Conversion
# ------------------------------------

def _refractive_index(vacuum_aa: np.ndarray) -> np.ndarray:
    """Morton (2000)'s index of refraction of air at a vacuum wavelength in Angstroms."""
    s2 = (1e4 / vacuum_aa) ** 2
    return 1.0 + 8.34254e-5 + 2.406147e-2 / (130.0 - s2) + 1.5998e-4 / (38.9 - s2)


def air_to_vacuum(air_aa: np.ndarray) -> np.ndarray:
    """Vacuum wavelengths of air wavelengths in Angstroms, by iterating vacuum = air * n(vacuum).

    Parameters
    ----------
    air_aa : np.ndarray
        Air wavelengths in Angstroms.

    Returns
    -------
    vacuum_aa : np.ndarray
        The same wavelengths in vacuum.
    """
    vacuum_aa = np.array(air_aa, dtype=float)
    for _ in range(MAX_ITERATIONS):
        updated = air_aa * _refractive_index(vacuum_aa)
        if np.array_equal(updated, vacuum_aa):
            break
        vacuum_aa = updated
    return vacuum_aa


def vacuum_rows(table: np.ndarray) -> np.ndarray:
    """A published template's rows with the rest wavelengths measured in air converted to vacuum.

    Parameters
    ----------
    table : np.ndarray
        The published rows: rest wavelength [A], f_lambda, observed
        wavelength [A] and source.

    Returns
    -------
    vacuum_table : np.ndarray
        The same rows, with the rest wavelength of each optical-spectrum
        row above AIR_LIMIT_AA and each model row inside STELIB_RANGE_AA in
        vacuum.
    """
    vacuum_table = table.copy()
    wave, source = table[:, 0], table[:, SOURCE_COLUMN]
    optical = (source == OPTICAL_SPECTRUM) & (wave > AIR_LIMIT_AA)
    stelib = (source == MODEL) & (wave >= STELIB_RANGE_AA[0]) & (wave <= STELIB_RANGE_AA[1])
    in_air = optical | stelib
    vacuum_table[in_air, 0] = air_to_vacuum(wave[in_air])
    return vacuum_table


def vacuum_text(published: Path) -> str:
    """The vacuum copy of one published template, as the shipped files write it."""
    lines = published.read_text().splitlines()
    header = [line for line in lines if line.startswith("#")]
    rows = vacuum_rows(np.loadtxt(published, comments="#"))
    body = [ROW_FORMAT % tuple(row) for row in rows]
    return "\n".join(header + [NOTE] + body) + "\n"


# ------------------------------------
# Check
# ------------------------------------

def _compare(published: Path, shipped: Path, new_text: str) -> dict[str, int]:
    """Rows of a shipped copy that the new copy changes, by source and by kind of change."""
    table = np.loadtxt(published, comments="#")
    old = [line for line in shipped.read_text().splitlines() if not line.startswith("#")]
    new = [line for line in new_text.splitlines() if not line.startswith("#")]
    if len(old) != len(new):
        raise ValueError(f"{shipped.name}: {len(old)} rows shipped, {len(new)} new")
    counts: dict[str, int] = {}
    for row, old_line, new_line in zip(table, old, new):
        if old_line == new_line:
            continue
        if old_line.split()[1:] != new_line.split()[1:]:
            raise ValueError(f"{shipped.name}: a column other than the rest wavelength changed: {old_line!r} -> {new_line!r}")
        source = SOURCE_NAMES.get(int(row[SOURCE_COLUMN]), str(int(row[SOURCE_COLUMN])))
        new_wave = float(new_line.split()[0])
        if abs(new_wave - float(old_line.split()[0])) <= 1.5e-6:
            kind = "last digit only"
        elif new_line.split()[0] == f"{row[0]:.6f}":
            kind = "now as published"
        else:
            kind = "now converted"
        counts[f"{source}: {kind}"] = counts.get(f"{source}: {kind}", 0) + 1
    return counts


# ------------------------------------
# Main
# ------------------------------------

def main() -> int:
    """Write the vacuum copies of the Brown templates, or compare them with the shipped ones."""
    parser = argparse.ArgumentParser(description="Regenerate sedfit's vacuum-wavelength Brown et al. (2014) templates.")
    parser.add_argument("--check", action="store_true", help="compare with the shipped files and write nothing")
    args = parser.parse_args()

    published = sorted((TEMPLATES / PUBLISHED_SET).glob("*_spec.dat"))
    if not published:
        print(f"no templates in {TEMPLATES / PUBLISHED_SET}", file=sys.stderr)
        return 1
    totals: dict[str, int] = {}
    for path in published:
        text = vacuum_text(path)
        for name in VACUUM_SETS:
            target = TEMPLATES / name / path.name
            if args.check:
                for key, n in _compare(path, target, text).items():
                    totals[f"{name} {key}"] = totals.get(f"{name} {key}", 0) + n
            else:
                target.write_text(text)
    if args.check:
        print(f"{len(published)} templates; rows that would change:")
        for key in sorted(totals):
            print(f"  {key}: {totals[key]}")
    else:
        print(f"wrote {len(published)} templates into {', '.join(VACUUM_SETS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
