"""Frame audit, interloper flag, Lya-only systematic, IGM systematic, chromatic deblend, DAR header."""
import os

import numpy as np
import pytest

from kcwilensfit.pipeline import Pipeline

C = 299792.458
CACHE = os.path.expanduser("~/.cache/kcwilensfit")


def _lib(name):
    p = os.path.join(CACHE, f"spectra_{name}_9.0.npz")
    if not os.path.isfile(p):
        pytest.skip(f"{name} library not cached")
    return np.load(p)


def _feature_signal(name, lo=3700.0, hi=6800.0):
    from scipy.ndimage import gaussian_filter1d, median_filter
    z = _lib(name)
    ia = int(np.argmin(abs(z["ages"] - 10.0)))
    im = int(np.argmin(abs(z["metals"])))
    lam, f = z["lam"], z["templates"][:, ia, im]
    grid = np.exp(np.arange(np.log(lo), np.log(hi), 5e-5))
    s = np.sqrt(max(6.0 ** 2 - float(np.interp(5000, lam, z["fwhm"])) ** 2, 0)) / 2.355
    dl = np.median(np.diff(lam[(lam > lo) & (lam < hi)]))
    g = np.interp(grid, lam, gaussian_filter1d(f, s / dl))
    return g / median_filter(g, 801) - 1.0


def _shift_kms(ref, g):
    lags = np.arange(-60, 61)
    c = np.array([np.sum(ref[80:-80] * np.roll(g, -l)[80:-80]) for l in lags])
    k = int(np.argmax(c))
    p = np.polyfit(lags[k - 3:k + 4], c[k - 3:k + 4], 2)
    return -p[1] / (2 * p[0]) * 5e-5 * C


def test_library_frames_match_constants():
    """Feature positions of each library (vs E-MILES, air) must agree with constants.SPS_NATIVE_FRAME."""
    from kcwilensfit import constants as K
    ref = _feature_signal("emiles")
    for name, frame in K.SPS_NATIVE_FRAME.items():
        dv = _shift_kms(ref, _feature_signal(name))
        if frame == "air":
            assert abs(dv) < 20.0, (name, dv)
        else:
            assert 55.0 < dv < 115.0, (name, dv)       # vacuum = +85 km/s redward of air


def test_best_candidate_keeps_interloper_and_flags():
    from kcwilensfit.redshift import ApertureResult, Candidate, RedshiftEngine, ScanResult
    lo = Candidate(z=0.3, score=9.0, kind="lines", info="", below_deflector=True)
    hi = Candidate(z=1.2, score=4.0, kind="lines", info="")
    sc = ScanResult(aid="x", kind="lines", z=np.array([0.3]), value=np.array([1.0]), candidates=[lo, hi])
    assert RedshiftEngine.best_candidate(sc) is lo
    r = ApertureResult(id="x", role="source", group="", mode="lines")
    RedshiftEngine._flag_below(r, lo)
    assert any("interloper" in f for f in r.flags)


def test_dar_header_ignores_dark_subtraction_key():
    from astropy.io import fits
    from kcwilensfit.dar import header_dar_statement, header_says_corrected
    h = fits.Header()
    h["DARKSUB"] = False
    assert header_dar_statement(h) is None and header_says_corrected(h) is None
    h["DARCOR"] = True
    assert header_says_corrected(h) is True


@pytest.fixture(scope="module")
def pipe_igm(demo):
    cfg = dict(blue_cube=demo["paths"]["blue"], red_cube=demo["paths"]["red"], apertures=demo["apertures"],
               n_bootstrap=0, sweep_degrees="", sweep_add_degrees="", crosscheck_arms=False, source_apply_igm=True)
    p = Pipeline(cfg, log=lambda m: None)
    p.load(); p.estimate_sky(); p.set_apertures(cfg["apertures"]); p.extract()
    return p


def test_lya_only_systematic(pipe_igm, demo):
    eng = pipe_igm.make_engine()
    eng._line_names = lambda: ["Ly-alpha"]
    r = eng.fit("C", z_guess=demo["truth"]["z_src2"], mode="lines")
    assert r.detail.get("lya_only")
    assert abs(r.z_sys_err - (1 + r.z) * 250.0 / C) < 1e-6
    assert any("ONLY detected line" in f for f in r.flags)


def test_igm_shift_is_reported_as_systematic(pipe_igm, demo):
    eng = pipe_igm.make_engine()
    r = eng.fit("C", z_guess=demo["truth"]["z_src2"], mode="continuum")
    assert "igm_shift_z" in r.detail
    assert r.z_sys_err >= abs(r.detail["igm_shift_z"]) - 1e-9
    assert any("IGM systematic" in n for n in r.notes)


@pytest.mark.slow
def test_chromatic_deblend_recovers_redshifts(demo):
    t = demo["truth"]
    cfg = dict(blue_cube=demo["paths"]["blue"], red_cube=demo["paths"]["red"], apertures=demo["apertures"],
               n_bootstrap=0, sweep_degrees="", sweep_add_degrees="", crosscheck_arms=False, deblend_method="chromatic")
    p = Pipeline(cfg, log=lambda m: None)
    p.load(); p.estimate_sky(); p.set_apertures(cfg["apertures"]); p.extract()
    assert p.spectra["deflector"].meta.get("deblend_method") == "chromatic"
    assert set(p.extract_info["chromatic"]) == {"blue", "red"}
    res = p.fit_all()
    assert abs(res["deflector"].z - t["z_defl"]) < 5e-4
    assert abs(res["group:S1"].z - t["z_src1"]) < 5e-4


@pytest.mark.slow
@pytest.mark.parametrize("lib", ["emiles", "fsps", "galaxev", "xsl"])
def test_deflector_z_is_frame_exact_for_every_library(pipe_igm, demo, lib):
    from kcwilensfit import templates as T
    try:
        T.sps_file(lib)
    except Exception:
        pytest.skip(f"{lib} not available")
    t = demo["truth"]
    pipe_igm.cfg["sps_library"] = lib
    pipe_igm.engine = None
    pipe_igm.results = {}
    r = pipe_igm.fit_aperture("deflector", z_guess=t["z_defl"], mode="continuum")
    dv = (r.z - t["z_defl"]) / (1 + t["z_defl"]) * C
    assert abs(dv) < 30.0, (lib, dv)          # a vacuum/air mix-up would give +/-85 km/s


def test_sky_residual_windows_find_oh_like_spikes_but_not_source_structure():
    from kcwilensfit.masks import sky_residual_windows
    rng = np.random.default_rng(2)
    wave = np.arange(7000.0, 8000.0, 1.0)
    cube = rng.normal(0, 1.0, (wave.size, 30, 30))
    for lam in (7300.0, 7650.0):                                   # residual OH-like lines: extra scatter in every spaxel
        cube += (rng.normal(0, 4.0, (1, 30, 30)) * np.exp(-0.5 * ((wave - lam) / 1.5) ** 2)[:, None, None])
    cube[400:405, 5:8, 5:8] += 50.0                                 # a "galaxy line" confined to the source spaxels
    free = np.ones((30, 30), bool); free[5:8, 5:8] = False
    wins, info = sky_residual_windows(wave, cube, free)
    inside = lambda lam: any(a <= lam <= b for a, b in wins)
    assert inside(7300.0) and inside(7650.0)
    assert not inside(7402.0)                                       # the source-only feature is not masked
    assert 0.0 < info["frac"] < 0.1


def test_kc96_is_labelled_vacuum():
    from kcwilensfit.templates import resolve_library
    assert resolve_library("kc96_starburst").native_frame == "vacuum"
