"""The eazy backend: the official closure and the quick engine beside it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from synthetic import (BANDS, PACKAGED_TEMPLATES as _PACKAGED, REG, Z_TRUE,
                       fake_templates as _fake_templates,
                       synth_frame as _synth_frame)

if TYPE_CHECKING:
    from pathlib import Path

    from sedfit.backends.eazy.results import FitResult

pytest.importorskip("eazy")

from sedfit.backends.eazy.fitting import run_official
from sedfit.backends.eazy.quick import (build_channels, design_cube, design_matrix,
                                        load_quick_templates, run_quick,
                                        running_integral, tophat_cube,
                                        tophat_edges)
from sedfit.backends.eazy.results import load_run
from sedfit.backends.eazy.templates import (content_digests, template_summary,
                                            write_templates_param)
from sedfit.core.fitconfig import parse_fit_config, resolve_config
from sedfit.core.policy import MISSING_SENTINEL, apply_policy


def _config(tmp_path, **eazy_overrides) -> dict:
    eazy = {"engine": "eazy-py", "z_min": 0.05, "z_max": 0.15,
            "z_step": 0.005, "z_step_type": "linear", "tef": False,
            "templates": str(_fake_templates(tmp_path)), "n_proc": 0}
    eazy.update(eazy_overrides)
    cfg = parse_fit_config({"schema_version": 2, "backend": "eazy",
                            "name": "closure", "err_floor": 0.0,
                            "min_snr_broadband": 0.0, "eazy": eazy})
    return resolve_config(cfg, target_z_ref=Z_TRUE, reference_redshift=Z_TRUE)


def test_official_closure(tmp_path) -> None:
    frame = _synth_frame()
    cfg = _config(tmp_path, z_fixed=Z_TRUE)
    policy = apply_policy(frame, registry=REG, min_valid_bands=5,
                          min_snr_broadband=0.0, err_floor=0.0)
    result = run_official(cfg, frame, policy, tmp_path / "run", registry=REG)

    assert int(result.nusefilt[0]) == len(BANDS)
    assert abs(float(result.z_chi2[0]) - Z_TRUE) <= 0.011
    assert float(result.chi2_best[0]) < 5.0
    assert result.template_names == ["t0_spec.dat", "t1_spec.dat",
                                     "t2_spec.dat"]
    assert result.chi2_fixed is not None

    back = load_run(tmp_path / "run")
    assert back.z_chi2[0] == result.z_chi2[0]
    assert back.config["eazy"]["z_step"] == 0.005


def test_sentinel_and_nusefilt(tmp_path) -> None:
    frame = _synth_frame()
    cfg = _config(tmp_path)
    policy = apply_policy(frame, registry=REG, bands_include=["CFHT"],
                          min_valid_bands=5, min_snr_broadband=0.0,
                          err_floor=0.0)
    result = run_official(cfg, frame, policy, tmp_path / "run", registry=REG)

    assert int(result.nusefilt[0]) == 5
    catalog = pd.read_csv(tmp_path / "run" / "catalog.csv")
    assert catalog.loc[0, "f_WISE_W1"] == MISSING_SENTINEL
    assert catalog.loc[0, "e_WISE_W1"] == MISSING_SENTINEL
    assert catalog.loc[0, "f_CFHT_u"] != MISSING_SENTINEL


def test_filter_res_contents(tmp_path) -> None:
    frame = _synth_frame()
    cfg = _config(tmp_path)
    policy = apply_policy(frame, registry=REG, min_valid_bands=5,
                          min_snr_broadband=0.0, err_floor=0.0)
    run_official(cfg, frame, policy, tmp_path / "run", registry=REG)

    info = (tmp_path / "run" / "FILTER.RES.info").read_text().splitlines()
    assert len(info) == len(BANDS)
    assert info[0].split()[1] == "CFHT_u"
    translate = (tmp_path / "run" / "zphot.translate").read_text()
    assert "f_WISE_W1 F6" in translate and "e_WISE_W1 E6" in translate


def test_quick_vs_official_agreement(tmp_path) -> None:
    frame = _synth_frame()
    cfg = _config(tmp_path, z_fixed=Z_TRUE)
    policy = apply_policy(frame, registry=REG, min_valid_bands=5,
                          min_snr_broadband=0.0, err_floor=0.0)
    official = run_official(cfg, frame, policy, tmp_path / "official",
                            registry=REG)
    quick = run_quick(cfg, frame, policy, tmp_path / "quick", registry=REG)

    assert int(quick.nusefilt[0]) == int(official.nusefilt[0])
    assert quick.template_names == official.template_names
    # The discontinuous synthetic template maximizes the interpolation
    # deviation between the engines; smooth spectra agree to ~1e-5 in
    # z500, so the bound here is deliberately looser.
    assert abs(float(quick.z_ml[0]) - float(official.z_ml[0])) <= 5e-5
    assert abs(float(quick.z_percentiles[0, 2])
               - float(official.z_percentiles[0, 2])) <= 5e-5
    # The discontinuous template magnifies the quadrature deviation in
    # chi2; smooth spectra agree to ~4e-4 relative.
    assert (abs(float(quick.chi2_best[0]) - float(official.chi2_best[0]))
            <= 1e-2 * max(float(official.chi2_best[0]), 0.1))
    assert (abs(float(quick.chi2_fixed[0]) - float(official.chi2_fixed[0]))
            <= 1e-2 * float(official.chi2_fixed[0]))

    back = load_run(tmp_path / "quick")
    assert back.photz is None
    assert back.z_ml[0] == quick.z_ml[0]


def test_quick_envelope_guards(tmp_path) -> None:
    frame = _synth_frame()
    cfg = _config(tmp_path, fitter="bvls")
    policy = apply_policy(frame, registry=REG, min_valid_bands=5,
                          min_snr_broadband=0.0, err_floor=0.0)
    with pytest.raises(ValueError, match="nnls"):
        run_quick(cfg, frame, policy, tmp_path / "run", registry=REG)


def test_packaged_template_digests() -> None:
    cfg = parse_fit_config({"schema_version": 2, "backend": "eazy",
                            "name": "x", "eazy": {"templates": _PACKAGED}})
    digests = content_digests(cfg["eazy"])
    assert len(digests["templates"]) == 129
    assert len(digests["tef"]) == 1
    assert all(len(h) == 16 for h in digests["templates"].values())


def test_param_mode_digests_hash_spectra(tmp_path) -> None:
    specs = sorted(_fake_templates(tmp_path).glob("*_spec.dat"))
    param = write_templates_param(specs, tmp_path / "set.param")
    cfg = parse_fit_config({"schema_version": 2, "backend": "eazy", "name": "x",
                            "eazy": {"templates": str(param), "tef": False}})
    digests = content_digests(cfg["eazy"])
    assert set(digests["templates"]) == {p.name for p in specs}

    before = dict(digests["templates"])
    specs[0].write_text(specs[0].read_text() + "\n123.0 1.0\n")
    after = content_digests(cfg["eazy"])["templates"]
    assert after[specs[0].name] != before[specs[0].name]


def test_template_summary_fingerprint(tmp_path) -> None:
    default_cfg = parse_fit_config({"schema_version": 2, "backend": "eazy",
                                    "name": "x",
                                    "eazy": {"templates": _PACKAGED}})
    default_sum = template_summary(default_cfg["eazy"],
                                   content_digests(default_cfg["eazy"]))
    assert default_sum["n"] == 129
    assert len(default_sum["set_sha256_16"]) == 16
    assert default_sum["source"] == _PACKAGED

    tdir = _fake_templates(tmp_path)
    other_cfg = parse_fit_config({"schema_version": 2, "backend": "eazy",
                                  "name": "y",
                                  "eazy": {"templates": str(tdir)}})
    other_sum = template_summary(other_cfg["eazy"],
                                 content_digests(other_cfg["eazy"]))
    assert other_sum["n"] == 3
    assert other_sum["source"] == str(tdir)
    assert other_sum["set_sha256_16"] != default_sum["set_sha256_16"]


# ------------------------------------
# Template set resolution
# ------------------------------------

def test_a_packaged_set_resolves_by_name() -> None:
    from sedfit.backends.eazy.templates import (packaged_template_sets,
                                                resolve_template_source)
    names = packaged_template_sets()
    assert "brown14_vac_cosmos160" in names
    for name in names:
        assert resolve_template_source(name).is_dir()


def test_a_path_wins_over_a_packaged_name(tmp_path) -> None:
    from sedfit.backends.eazy.templates import resolve_template_source
    local = tmp_path / "brown14"
    local.mkdir()
    (local / "one_spec.dat").write_text("1000 1.0\n", encoding="utf-8")
    assert resolve_template_source(local) == local


def test_an_unknown_set_names_the_packaged_ones() -> None:
    from sedfit.backends.eazy.templates import resolve_template_source
    with pytest.raises(ValueError, match="packaged sets are"):
        resolve_template_source("no_such_basis")


def test_naming_a_set_matches_naming_its_path() -> None:
    from sedfit.backends.eazy.templates import content_digests
    by_name = content_digests({"templates": "brown14",
                               "template_pattern": "*.dat", "tef": False})
    by_path = content_digests({"templates": str(_PACKAGED),
                               "template_pattern": "*.dat", "tef": False})
    assert by_name == by_path


def _quick_clip_run(
        tmp_path: Path,
        scales: dict[str, float],
        clip: dict | None,
    ) -> FitResult:
    """The synthetic galaxy with some bands scaled, fit by the quick engine."""
    tmp_path.mkdir()
    frame = _synth_frame()
    for band, scale in scales.items():
        row = frame["band"] == band
        frame.loc[row, ["flux_uJy", "flux_err_uJy"]] *= scale
    cfg = _config(tmp_path, engine="quick", clip_channels=clip)
    policy = apply_policy(frame, registry=REG, min_valid_bands=4,
                          min_snr_broadband=0.0, err_floor=0.0)
    return run_quick(cfg, frame, policy, tmp_path / "run", registry=REG)


def test_quick_clips_a_channel_far_off_the_fit(tmp_path: Path) -> None:
    """A band 7 sigma high is dropped, and the fit of the rest is exact."""
    kept = _quick_clip_run(tmp_path / "kept", {"WISE_W1": 1.1}, None)
    assert kept.clipped is None
    assert int(kept.nusefilt[0]) == len(BANDS)
    assert float(kept.chi2_best[0]) > 25.0

    clipped = _quick_clip_run(tmp_path / "clipped", {"WISE_W1": 1.1},
                              {"sigma": 5.0})
    dropped = [band for band, gone in zip(clipped.bands, clipped.clipped[0])
               if gone]
    assert dropped == ["WISE_W1"]
    assert int(clipped.nusefilt[0]) == len(BANDS) - 1
    assert float(clipped.chi2_best[0]) < 5.0
    assert abs(float(clipped.z_chi2[0]) - Z_TRUE) <= 0.011

    summary = pd.read_csv(tmp_path / "clipped" / "run" / "summary.csv")
    assert int(summary.loc[0, "n_clipped"]) == 1
    back = load_run(tmp_path / "clipped" / "run")
    assert (back.clipped == clipped.clipped).all()


def test_quick_clip_stops_at_its_channel_cap(tmp_path: Path) -> None:
    """A round that would drop more than max_channels drops nothing."""
    far = {"WISE_W1": 1.1, "CFHT_z": 0.9}
    capped = _quick_clip_run(tmp_path / "capped", far,
                             {"sigma": 5.0, "max_channels": 1})
    assert not capped.clipped.any()
    both = _quick_clip_run(tmp_path / "both", far, {"sigma": 5.0})
    assert int(both.clipped.sum()) == 2


# ------------------------------------
# The fast engine
# ------------------------------------

def _spherex_bands() -> pd.DataFrame:
    """Sixty SPHEREx top-hat channels across the instrument's range."""
    wave_um = np.geomspace(0.75, 4.95, 60)
    return pd.DataFrame({"band": [f"SPHEREx_{i:03d}" for i in range(len(wave_um))],
                         "wave_um": wave_um, "bandwidth_um": wave_um / 60.0})


def _packaged(run_dir: Path) -> list[tuple]:
    """The packaged Brown et al. templates, as the quick engine loads them."""
    run_dir.mkdir(parents=True, exist_ok=True)
    return load_quick_templates({"templates": _PACKAGED,
                                 "template_pattern": "*.dat"}, run_dir)


def _spherex_frame(tmp_path: Path) -> pd.DataFrame:
    """One packaged template at Z_TRUE through the sixty channels, 2% errors."""
    frame = _spherex_bands()
    fnu = design_matrix(Z_TRUE, _packaged(tmp_path / "truth")[10:11],
                        build_channels(frame, REG))[0]
    flux = 100.0 * fnu / np.median(fnu)
    frame["flux_uJy"] = flux
    frame["flux_err_uJy"] = 0.02 * flux
    frame["scatter_uJy"] = 0.02 * flux
    frame["n_exp"] = 5
    frame["qa_flags"] = np.full(len(frame), np.nan, dtype=object)
    return frame[["band", "flux_uJy", "flux_err_uJy", "scatter_uJy", "wave_um",
                  "bandwidth_um", "n_exp", "qa_flags"]]


def _engine_run(tmp_path: Path, frame: pd.DataFrame, engine: str) -> FitResult:
    """The frame fit by one engine with the packaged templates."""
    work = tmp_path / engine
    work.mkdir()
    cfg = _config(work, engine=engine, templates=_PACKAGED,
                  template_pattern="*.dat")
    policy = apply_policy(frame, registry=REG, min_valid_bands=5,
                          min_snr_broadband=0.0, err_floor=0.0)
    return run_quick(cfg, frame, policy, work / "run", registry=REG)


def test_the_fast_cube_matches_the_quick_cube(tmp_path: Path) -> None:
    """Running integrals reproduce node-by-node quadrature through top-hats."""
    frame = _spherex_bands()
    templates = _packaged(tmp_path)
    zgrid = np.array([0.01, 0.4, 1.2])
    quick = design_cube(zgrid, templates, build_channels(frame, REG))
    lo_AA, hi_AA = tophat_edges(frame, REG)
    fast = tophat_cube(zgrid, running_integral(templates), lo_AA, hi_AA)
    scale = np.abs(quick).max(axis=(0, 2), keepdims=True)
    relative = np.abs(fast - quick) / np.maximum(np.abs(quick), 1e-3 * scale)
    assert np.median(relative) < 1e-5
    assert np.quantile(relative, 0.99) < 1e-3


def test_the_fast_engine_reproduces_the_quick_engine(tmp_path: Path) -> None:
    """Both engines recover a synthetic SPHEREx galaxy at the same redshift."""
    frame = _spherex_frame(tmp_path)
    quick = _engine_run(tmp_path, frame, "quick")
    fast = _engine_run(tmp_path, frame, "fast")
    assert abs(float(fast.z_ml[0]) - float(quick.z_ml[0])) <= 1e-4
    assert abs(float(fast.z_percentiles[0, 2])
               - float(quick.z_percentiles[0, 2])) <= 1e-4
    assert abs(float(fast.z_ml[0]) - Z_TRUE) <= 1e-3
    assert float(fast.chi2_best[0]) < 0.1
    info = (tmp_path / "fast" / "run" / "engine.info").read_text()
    assert info.startswith("engine: fast")


def test_the_fast_engine_refuses_broadband_filters(tmp_path: Path) -> None:
    """Only SPHEREx top-hat channels can be read from running integrals."""
    frame = _synth_frame()
    cfg = _config(tmp_path, engine="fast")
    policy = apply_policy(frame, registry=REG, min_valid_bands=5,
                          min_snr_broadband=0.0, err_floor=0.0)
    with pytest.raises(ValueError, match="SPHEREx top-hat channels only"):
        run_quick(cfg, frame, policy, tmp_path / "run", registry=REG)


def test_template_spectra_are_read_once_per_process(tmp_path: Path) -> None:
    """A second load returns the same read-only arrays without parsing again."""
    first = _packaged(tmp_path / "a")
    second = _packaged(tmp_path / "b")
    assert all(a[1] is b[1] and a[2] is b[2] for a, b in zip(first, second))
    assert not first[0][2].flags.writeable

