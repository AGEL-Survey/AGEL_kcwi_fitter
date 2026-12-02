from types import SimpleNamespace as N

import numpy as np

from kcwilensfit import plotting as P
from kcwilensfit.extraction import ArmSpectrum
from kcwilensfit.pipeline import Pipeline


def _arm(n=1900, seed=0):
    rng = np.random.default_rng(seed)
    w = np.linspace(3600, 5500, n)
    f = rng.normal(0, 1, n) + 8 * np.exp(-0.5 * ((w - 4500) / 3) ** 2)
    return w, f, ArmSpectrum(w, f, np.ones(n), 1.0)


def test_clean_blanks_spike_and_windows_but_keeps_line():
    w, f, a = _arm()
    a.flux[1850] += 500
    d, bad = P._clean_for_display(a, [(4000.0, 4010.0)])
    assert bad[1850]
    assert bad[(w >= 4000) & (w <= 4010)].all()
    assert np.isfinite(d.flux[np.argmin(abs(w - 4500))])
    assert np.isfinite(a.flux[1850])          # original untouched


def test_single_arm_xlim_ignores_windows_in_missing_arm():
    _, _, a = _arm()
    pipe = N(spectra={"A": N(arms={"blue": a}, role="source", meta={})}, results={})
    fig = P.fig_spectra(pipe, ["A"], windows=[(7580.0, 7700.0)])
    assert fig.axes[0].get_xlim()[1] < 5600


def test_combined_members_hidden_by_default():
    _, _, a = _arm()
    mk = lambda **m: N(arms={"blue": a}, role="source", meta=m)
    pipe = N(spectra={"A": mk(), "B": mk(), "G": mk(members=["A", "B"])}, results={})
    assert P.combined_member_ids(pipe) == {"A", "B"}
    assert len(P.fig_spectra(pipe).axes) == 1


def test_clear_fit_removes_only_that_result():
    p = Pipeline(log=lambda m: None)
    p.results = {"A": N(), "B": N()}
    assert p.clear_fit("A") is True
    assert list(p.results) == ["B"]
    assert p.clear_fit("A") is False


def test_quick_summary_lists_fits_and_unfitted(tmp_path):
    from kcwilensfit.report import quick_summary
    p = Pipeline(log=lambda m: None)
    _, _, a = _arm()
    p.spectra = {"A": N(arms={"blue": a}, role="source", meta={}), "B": N(arms={"blue": a}, role="source", meta={})}
    r = N(role="source", status="secure", z=1.3, z_err=1e-4, sigma=float("nan"), sigma_err=float("nan"),
          kinematics_ok=True, flags=[])
    p.results = {"A": r}
    txt = quick_summary(p, str(tmp_path))
    assert str(tmp_path) in txt and "1.30000" in txt and "B" in txt.split("No recorded fit")[1]


def test_fwhm_fields_blank_by_default_in_gui_spec():
    from kcwilensfit.schema import FIELD_BY_KEY, STAGES
    assert FIELD_BY_KEY["blue_fwhm_A"].blank_default and FIELD_BY_KEY["red_fwhm_A"].blank_default
    assert FIELD_BY_KEY["arm_registration"].stage == "inputs" and "instrument" not in dict(STAGES)


def test_unblanked_spectra_plot_keeps_spike_and_window_data():
    w, f, a = _arm()
    a.flux[1850] += 500
    pipe = N(spectra={"A": N(arms={"blue": a}, role="x", meta={})}, results={})
    fig = P.fig_spectra(pipe, ["A"], windows=[(4000.0, 4010.0)], despike=False, blank_windows=False)
    ydata = np.concatenate([ln.get_ydata() for ln in fig.axes[0].lines if len(ln.get_ydata()) == w.size])
    assert np.nanmax(ydata) > 400
    ln = next(l for l in fig.axes[0].lines if l.get_label() == "blue")
    assert np.isfinite(ln.get_ydata()[(w >= 4000) & (w <= 4010)]).all()


def test_view_limits_match_spectra_plot():
    w, f, a = _arm()
    a.flux[1850] += 500
    sp = N(arms={"blue": a}, role="x", meta={})
    pipe = N(spectra={"A": sp}, results={})
    win = [(4000.0, 4010.0)]
    xl, yl = P.spectra_view_limits(sp, win)
    ax = P.fig_spectra(pipe, ["A"], windows=win).axes[0]
    assert np.allclose(xl, ax.get_xlim()) and np.allclose(yl, ax.get_ylim())


def test_zero_fill_voxels_become_nan(tmp_path):
    from astropy.io import fits
    from kcwilensfit.cubeio import load_arm
    from kcwilensfit.schema import defaults
    rng = np.random.default_rng(1)
    cube = rng.normal(5, 1, (120, 12, 12)).astype("float32")
    cube[100:, :, :] = 0.0                      # zero-filled red edge
    cube[30, 3, 3] = 0.0                        # isolated fill value
    hdr = fits.Header()
    hdr.update(CRVAL3=4000.0, CDELT3=1.0, CRPIX3=1, CTYPE3="AWAV", CUNIT3="Angstrom")
    path = str(tmp_path / "c.fits")
    fits.PrimaryHDU(cube, hdr).writeto(path)
    arm = load_arm("blue", path, defaults())
    assert not (arm.flux == 0).any()
    assert arm.wave.max() < 4100                # the all-zero edge channels are trimmed
    assert np.isnan(arm.flux[30, 3, 3])
    assert any("exactly-zero" in m for m in arm.info)


def test_restore_fits_skips_unknown_and_empty():
    p = Pipeline()
    p.spectra = {"a": object()}
    called = []
    p.fit_aperture = lambda aid, z, mode=None: called.append((aid, z, mode)) or N(z=z, status="secure")
    notes = p.restore_fits({"a": {"z": 0.3, "status": "secure", "method": "lines"},
                            "b": {"z": 0.5, "status": "secure"},
                            "c": {"z": None, "status": "none"}})
    assert called == [("a", 0.3, "lines")]
    assert any("not among" in n for n in notes)


def test_header_seeing_and_raw_frame_info():
    from astropy.io import fits
    from kcwilensfit.cubeio import header_seeing, raw_frame_info
    h = fits.Header()
    h["FILES"] = "redux/kb250929_00045_icubes.fits,redux/kb250929_00046_icubes.fits"
    assert header_seeing(h) == (None, "")
    assert "2025-09-29" in raw_frame_info(h) and "kb250929_00046" in raw_frame_info(h)
    h["DIMMSEE"] = 0.83
    assert header_seeing(h)[0] == 0.83


def test_seeing_fallback_chain():
    p = Pipeline()
    assert p.seeing_fwhm() == 1.0
    p.arms = {"blue": N(seeing_arcsec=0.8)}
    assert p.seeing_fwhm() == 0.8
    p.cfg["seeing_fwhm_arcsec"] = 1.3; p.cfg["seeing_mode"] = "manual"
    assert p.seeing_fwhm() == 1.3


def test_model_amplitude_ratio_flags_collapse():
    from kcwilensfit import ppxf_fit as pf
    d = np.ones(100)
    good = dict(goodpixels=np.arange(100), flux=d, pp=N(bestfit=d * 1.02))
    bad = dict(goodpixels=np.arange(100), flux=d, pp=N(bestfit=d * 0.02))
    assert 0.9 < pf.model_amplitude_ratio(good) < 1.1
    assert pf.model_amplitude_ratio(bad) > 10


def test_measure_seeing_finds_the_star_not_the_galaxy():
    from kcwilensfit.seeing import measure_seeing, FWHM2SIG
    ny = nx = 70
    yy, xx = np.mgrid[:ny, :nx].astype(float)
    pix = 0.3
    s_star = 1.0 / pix * FWHM2SIG                       # 1.0" FWHM
    img = 50 * np.exp(-((xx - 15) ** 2 + (yy - 50) ** 2) / (2 * s_star ** 2))      # star
    img += 80 * np.exp(-((xx - 40) ** 2 + (yy - 30) ** 2) / (2 * (2.5 * s_star) ** 2))   # broad galaxy
    img += np.random.default_rng(3).normal(0, 0.3, img.shape)
    m = measure_seeing(img, np.ones_like(img, bool), pix, 0.3)
    assert abs(m.fwhm_arcsec - 1.0) < 0.1
    only_gal = measure_seeing(img - 50 * np.exp(-((xx - 15) ** 2 + (yy - 50) ** 2) / (2 * s_star ** 2)),
                              np.ones_like(img, bool), pix, 0.3)
    assert only_gal.fwhm_arcsec is None or only_gal.fwhm_arcsec > 1.8


def test_seeing_modes():
    p = Pipeline()
    p.cfg["seeing_mode"] = "manual"; p.cfg["seeing_fwhm_arcsec"] = 1.4
    assert p.seeing_fwhm() == 1.4
    p.cfg["seeing_mode"] = "default"
    assert p.seeing_fwhm() == 1.0
    p.cfg["seeing_mode"] = "measure"          # nothing loaded -> falls back to the default
    assert p.seeing_fwhm() == 1.0


def _seeing_field():
    from kcwilensfit.seeing import FWHM2SIG
    ny = nx = 70
    yy, xx = np.mgrid[:ny, :nx].astype(float)
    pix = 0.3
    s = lambda fwhm: fwhm / pix * FWHM2SIG
    g = lambda x, y, a, fwhm: a * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s(fwhm) ** 2))
    img = g(15, 50, 50, 1.0) + g(55, 15, 40, 1.1) + g(40, 30, 60, 1.6)   # two stars + a marginally resolved galaxy
    img += np.random.default_rng(5).normal(0, 0.3, img.shape)
    return img, np.ones_like(img, bool), pix


def test_measure_seeing_reports_every_candidate_and_marks_the_used_one():
    from kcwilensfit.seeing import measure_seeing
    img, valid, pix = _seeing_field()
    m = measure_seeing(img, valid, pix, 0.3)
    assert len(m.fits) >= 3 and all(f.origin == "peak" for f in m.fits)
    used = [f for f in m.fits if f.used]
    assert len(used) == 1 and abs(used[0].fwhm_arcsec - m.fwhm_arcsec) < 1e-9
    assert m.fwhm_arcsec < 1.2


def test_seeing_stars_are_exclusive_and_combined_by_median():
    from kcwilensfit.seeing import measure_seeing
    img, valid, pix = _seeing_field()
    # naming the two stars and the galaxy: the median, not the minimum, is used, and no peak search is made
    m = measure_seeing(img, valid, pix, 0.3, stars=[(15, 50), (55, 15), (40, 30)])
    assert m.user_stars and len(m.fits) == 3 and all(f.origin == "user" and f.used for f in m.fits)
    assert abs(m.fwhm_arcsec - np.median([f.fwhm_arcsec for f in m.fits])) < 1e-9
    # a position with nothing there is reported as rejected, not silently dropped
    m2 = measure_seeing(img, valid, pix, 0.3, stars=[(15, 50), (30, 60)])
    assert len(m2.fits) == 2 and sum(f.accepted for f in m2.fits) == 1
    assert "S/N" in [f for f in m2.fits if not f.accepted][0].why
    assert measure_seeing(img, valid, pix, 0.3, stars=[(30, 60)]).fwhm_arcsec is None


def test_seeing_stars_parsing_and_validation():
    from kcwilensfit.schema import parse_xy_list, validate, defaults
    assert parse_xy_list("12.5, 40; 3 4\n7,8") == [(12.5, 40.0), (3.0, 4.0), (7.0, 8.0)]
    assert parse_xy_list([[1, 2], (3, 4)]) == [(1.0, 2.0), (3.0, 4.0)] and parse_xy_list("") == []
    c = defaults(); c["blue_cube"] = __file__; c["seeing_stars"] = "1,2,3"
    assert any("PSF stars" in p for p in validate(c))
    c["seeing_stars"] = "1,2; 3,4"
    assert not any("PSF stars" in p for p in validate(c))


def test_fig_seeing_renders_from_pipeline_detail():
    from kcwilensfit.seeing import measure_seeing
    from kcwilensfit import plotting as P
    img, valid, pix = _seeing_field()
    p = Pipeline()
    p.whitelight = {"blue": img}
    p.arms = {"blue": N(valid=valid, pixscale=(pix, pix))}
    p.seeing_detail = {"blue": measure_seeing(img, valid, pix, 0.3)}
    fig = P.fig_seeing(p)
    assert fig is not None and len(fig.axes) >= 4
    assert P.fig_seeing(Pipeline()) is None
