"""Tests for the interactive/line-map features: region editing geometry, narrow-band line maps, forced lines and
fixed redshifts, the 'all libraries' fit, extraction thumbnails and the no-fit line preview."""
import numpy as np
import pytest

from kcwilensfit import linemap as LM
from kcwilensfit import regions_edit as RE
from kcwilensfit.cubeio import Arm
from kcwilensfit.lines import LINES_BY_NAME, observed_wavelengths_air


# ------------------------------------------------------------------ region editing geometry
def test_hit_test_and_pick_prefers_edges_then_small_regions():
    big = dict(shape="circle", x=20, y=20, a=8, b=8, angle=0)
    small = dict(shape="circle", x=20, y=20, a=2, b=2, angle=0)
    assert RE.hit_test(big, 20, 20) == "inside"
    assert RE.hit_test(big, 28, 20) == "edge"
    assert RE.hit_test(big, 40, 40) is None
    assert RE.pick([big, small], 20, 20) == (1, "inside")            # smallest region is on top
    assert RE.pick([big, small], 28, 20) == (0, "edge")
    assert RE.pick([big, small], 28, 20, prefer=1) == (0, "edge")    # prefer only wins its OWN edge
    assert RE.pick([big, small], 22, 20, prefer=1) == (1, "edge")


def test_rotated_ellipse_and_box_hit_test():
    ell = dict(shape="ellipse", x=0, y=0, a=6, b=2, angle=90)         # long axis along y
    assert RE.hit_test(ell, 0, 3, tol=0.5) == "inside"
    assert RE.hit_test(ell, 5, 0) is None
    box = dict(shape="box", x=0, y=0, a=10, b=4, angle=0)             # width 10, height 4
    assert RE.hit_test(box, 4.5, 0) == "inside" or RE.hit_test(box, 4.5, 0) == "edge"
    assert RE.hit_test(box, 0, 5) is None


def test_move_resize_and_draw():
    row = dict(shape="circle", x=10, y=10, a=3, b=3, angle=0)
    m = RE.moved(row, 2, -1)
    assert (m["x"], m["y"], m["a"]) == (12, 9, 3)
    r = RE.resized(row, 10, 15)
    assert r["a"] == pytest.approx(5.0) and r["x"] == 10
    c = RE.from_drag("circle", 5, 5, 8, 9)
    assert (c["x"], c["y"], c["a"]) == (5, 5, pytest.approx(5.0))
    e = RE.from_drag("ellipse", 0, 0, 10, 4)
    assert (e["x"], e["y"], e["a"], e["b"]) == (5, 2, 5, 2)
    b = RE.from_drag("box", 0, 0, 10, 4)
    assert (b["a"], b["b"]) == (10, 4)
    d = RE.from_drag("circle", 3, 3, 3.1, 3.1)                         # a click -> default size
    assert d["a"] == 3.0


def test_sky_box_geometry_stays_inside_image():
    shape = (50, 60)
    box = (10, 22, 30, 42)
    assert RE.box_contains(box, 35, 15) and not RE.box_contains(box, 5, 5)
    assert RE.shift_box(box, 100, 100, shape) == (38, 50, 48, 60)       # clamped, size kept
    assert RE.shift_box(box, -100, -100, shape) == (0, 12, 0, 12)
    cb = RE.centre_box(box, 20, 25, shape)
    assert (cb[1] - cb[0], cb[3] - cb[2]) == (12, 12) and cb[2] <= 20 <= cb[3] and cb[0] <= 25 <= cb[1]
    db = RE.drag_box(5.2, 6.1, 5.9, 6.4, shape)                         # tiny drag -> minimum size
    assert db[1] - db[0] >= 4 and db[3] - db[2] >= 4


# ------------------------------------------------------------------ line maps
def _arm(line_flux=50.0, cont_slope=0.02, lam0=5000.0, sigma_A=1.5, noise=0.0, seed=1):
    ny = nx = 24
    wave = np.arange(4800.0, 5200.0, 1.0)
    yy, xx = np.mgrid[:ny, :nx]
    blob = np.exp(-((xx - 8) ** 2 + (yy - 12) ** 2) / (2 * 2.0 ** 2))               # the line comes from here
    cont_img = 1.0 + 3.0 * np.exp(-((xx - 16) ** 2 + (yy - 12) ** 2) / (2 * 3.0 ** 2))    # continuum from elsewhere
    prof = np.exp(-0.5 * ((wave - lam0) / sigma_A) ** 2) / (sigma_A * np.sqrt(2 * np.pi))
    flux = (cont_img[None] * (1 + cont_slope * (wave[:, None, None] - lam0) / 10.0)
            + line_flux * prof[:, None, None] * blob[None])
    rng = np.random.default_rng(seed)
    flux = flux + rng.normal(0, noise, flux.shape) if noise else flux
    return Arm(name="blue", path="", flux=flux, var=None, header=None, wcs=None, wave=wave, native_frame="air",
               fwhm_A=3.5, pixscale=(0.3, 0.3), valid=np.ones((ny, nx), bool)), blob, cont_img


def test_linemap_recovers_line_and_removes_sloped_continuum():
    arm, blob, cont = _arm()
    m = LM.narrowband_map(arm, 5000.0, 6.0, side=15.0, gap=3.0, noise=np.full(arm.wave.size, 0.1))
    # integrated line flux at the blob peak = 50 (flux x A), the continuum-only region stays ~0
    assert m.line[12, 8] == pytest.approx(50.0, rel=0.03)
    assert abs(m.line[12, 16]) < 0.5                                   # bright continuum, no line
    assert m.windows["blue"][1] < m.windows["line"][0] < m.windows["line"][1] < m.windows["red"][0]
    off = LM.narrowband_map(arm, 5000.0, 6.0, continuum="none", noise=np.full(arm.wave.size, 0.1))
    assert off.line[12, 16] > 10                                       # without continuum removal it is NOT clean


def test_linemap_snr_and_one_sided_continuum():
    arm, blob, cont = _arm(noise=0.2, seed=3)
    noise = np.full(arm.wave.size, 0.2)
    m = LM.narrowband_map(arm, 5000.0, 6.0, noise=noise)
    assert m.snr[12, 8] > 5 and abs(m.snr[12, 16]) < 4
    # near the red edge only the blue side window exists
    edge = LM.narrowband_map(arm, 5190.0, 4.0, noise=noise)
    assert "red" not in edge.windows and "blue" in edge.windows and edge.notes


def test_normalise_modes_and_coherence_and_weights():
    arm, blob, cont = _arm(noise=0.2, seed=5)
    noise = np.full(arm.wave.size, 0.2)
    m = LM.narrowband_map(arm, 5000.0, 6.0, noise=noise)
    img, _ = LM.normalise(m.line, "peak = 1")
    assert np.nanmax(img) == pytest.approx(1.0)
    img, _ = LM.normalise(m.line, "unit sum")
    assert np.nansum(np.clip(img, 0, None)) == pytest.approx(1.0)
    snr, lab = LM.normalise(m.line, "S/N", m.snr)
    assert "S/N" in lab
    # a second line at another wavelength from the SAME place correlates; one from elsewhere does not
    arm2, _, _ = _arm(lam0=5100.0, noise=0.2, seed=6)
    m2 = LM.narrowband_map(arm2, 5100.0, 6.0, noise=noise)
    mask = np.ones(m.line.shape)
    assert LM.coherence(m.line, m2.line, mask) > 0.8
    assert LM.coherence(m.line, cont, mask) < 0.2
    W = LM.weight_image([m], [1.0])
    assert W[12, 8] > W[12, 16] and (W >= 0).all()
    assert LM.aperture_snr(m, blob) > 10


def test_z_from_line_roundtrips():
    ln = LINES_BY_NAME["[O II] 3727"]
    z = 1.3
    lam = observed_wavelengths_air(ln, z)[int(np.argmax([c[1] for c in ln.comps]))]
    assert LM.z_from_line("[O II] 3727", lam) == pytest.approx(z, abs=1e-6)
    lam_c, span = LM.observed_line_center(ln, z)
    assert span > 0 and lam_c > lam - span


def test_save_fits(tmp_path):
    from astropy.io import fits
    arm, _, _ = _arm()
    m = LM.narrowband_map(arm, 5000.0, 6.0, noise=np.full(arm.wave.size, 0.1))
    p = LM.save_fits(m, str(tmp_path / "lm.fits"), None, "test", 1.0)
    with fits.open(p) as h:
        assert [x.name for x in h] == ["PRIMARY", "VAR", "SNR", "CONT"]
        assert h[0].header["LAM0"] == 5000.0 and h[0].data.shape == m.line.shape


# ------------------------------------------------------------------ pipeline / engine
@pytest.fixture(scope="module")
def pipe(demo):
    from kcwilensfit.pipeline import Pipeline
    cfg = dict(blue_cube=demo["paths"]["blue"], red_cube=demo["paths"]["red"], apertures=demo["apertures"],
               n_bootstrap=0, sweep_degrees="", crosscheck_arms=False, n_null_sims=0)
    p = Pipeline(cfg, log=lambda m: None)
    p.load(); p.estimate_sky(); p.set_apertures(cfg["apertures"]); p.extract()
    return p


def test_pipeline_line_map_finds_arc_oii(pipe, demo):
    z = demo["truth"]["z_src1"]
    ln = LINES_BY_NAME["[O II] 3727"]
    lam, span = LM.observed_line_center(ln, z)
    m = pipe.line_map(lam, 0.5 * span + 6.0)
    assert m is not None and m.arm == "red"
    # the line light peaks on the S1 images (A or B), not on the deflector
    cx, cy = demo["center"]
    yy, xx = np.nonzero(m.line == np.nanmax(m.line))
    assert np.hypot(xx[0] - (cx + 8.5), yy[0] - (cy + 3.0)) < 6 or np.hypot(xx[0] - (cx - 8.0), yy[0] - (cy - 4.5)) < 6
    assert pipe.line_map(100.0, 5.0) is None                             # outside both cubes


def test_extraction_thumbnails_and_preview_figures(pipe):
    from kcwilensfit import plotting as P
    fig = P.fig_spectra(pipe, thumbnails=True)
    n_spec = len([a for a in pipe.spectra if a not in P.combined_member_ids(pipe)])
    assert len(fig.axes) == 2 * n_spec                                   # spectrum + cut-out per row
    mu = P.mask_union(pipe, "group:S1")
    assert mu is not None and mu[1].max() > 0.99                         # union of both images' spaxels
    fig2 = P.fig_spectra(pipe, ["A"], z_marks={"A": 1.3}, overlay=(True, False), preview=True)
    assert "PREVIEW" in fig2.axes[0].get_title(loc="left")
    n_lines = len(fig2.axes[0].lines)
    fig3 = P.fig_spectra(pipe, ["A"], z_marks={"A": 1.3}, overlay=(True, True), preview=True)
    assert len(fig3.axes[0].lines) > n_lines                              # absorption lines added


def test_extraction_region_figure_for_fit_tab(pipe):
    from kcwilensfit import plotting as P
    f = P.fig_extraction_region(pipe, "A")
    assert f is not None and len(f.axes) == len(pipe.arms) + 1             # one white-light panel per arm + the zoom
    g = P.fig_extraction_region(pipe, "group:S1")
    assert "A, B" in g._suptitle.get_text()                                # a combined group names its members
    assert P.fig_extraction_region(pipe, "no_such_spectrum") is None


def test_forced_line_and_fixed_redshift(pipe, demo):
    z = demo["truth"]["z_src1"]
    ln = LINES_BY_NAME["[O II] 3727"]
    lam = observed_wavelengths_air(ln, z)[int(np.argmax([c[1] for c in ln.comps]))]
    zf = LM.z_from_line("[O II] 3727", lam)
    r = pipe.fit_aperture("A", zf, "lines", force_lines=["[O II] 3727"])
    assert abs(r.z - z) < 1e-3
    assert r.detail["forced_lines"] == ["[O II] 3727"]
    assert "[O II] 3727" in [x["name"] for x in r.detail["lines"]]
    # a forced line that is NOT there is reported with its measured (insignificant) S/N, never promoted
    r2 = pipe.fit_aperture("A", 0.77, "lines", force_lines=["H-alpha"])
    assert any(x["name"] == "H-alpha" and x["snr"] < 3 for x in r2.detail["lines"])
    assert r2.status != "secure"
    # fixed z: not refined, flagged, error is the tolerance
    off = z + 0.003
    r3 = pipe.fit_aperture("A", off, "lines", z_fixed=True)
    assert abs(r3.z - off) < 30.0 / 2.998e5 * (1 + off) * 1.01
    assert any("FIXED" in f for f in r3.flags)
    assert r3.z_err >= 30.0 / 2.998e5 * (1 + off) * 0.99


def test_line_map_weighted_refit(pipe, demo):
    z = demo["truth"]["z_src1"]
    pipe.fit_aperture("A", z, "lines")
    out = pipe.refit_with_line_map("A", z)
    assert "[O II] 3727" in out["lines_used"]
    assert out["after"]["score"] is not None
    assert isinstance(out["adopted_new"], bool)
    r = pipe.results["A"]
    assert abs(r.z - z) < 1e-3
    assert "line_map_refit" in r.detail
    with pytest.raises(Exception):
        pipe.refit_with_line_map("group:S1", z)                           # a combined group cannot be re-extracted


@pytest.mark.slow
def test_fit_all_libraries(demo):
    from kcwilensfit.pipeline import Pipeline
    cfg = dict(blue_cube=demo["paths"]["blue"], red_cube=demo["paths"]["red"], apertures=demo["apertures"],
               n_bootstrap=0, sweep_degrees="", crosscheck_arms=False, sps_library="all", source_sps_library="all")
    p = Pipeline(cfg, log=lambda m: None)
    p.load(); p.estimate_sky(); p.set_apertures(cfg["apertures"]); p.extract()
    r = p.fit_aperture("deflector", demo["truth"]["z_defl"], "continuum")
    rows = r.detail["library_comparison"]
    assert len(rows) >= 2 and any(x.get("ok") for x in rows)
    best = min((x for x in rows if x.get("ok")), key=lambda x: x["chi2"])
    assert r.detail["library"] == best["library"]
    assert abs(r.z - demo["truth"]["z_defl"]) < 2e-3
    assert any("all template libraries" in n for n in r.notes)


# ------------------------------------------------------------------ moment maps and continuum-window controls
C = 299792.458


def _vel_arm(noise=0.05, seed=2, lam0=5000.0, sig_int=120.0, vgrad=(-100.0, 100.0), amp=30.0, contam_red=0.0, slope=0.01):
    """Cube whose line (observed at lam0, flux amp x A at the peak spaxel) has a velocity gradient along x, an
    intrinsic dispersion ``sig_int`` km/s, the instrument FWHM 3.5 A, and optionally a second line 30 A to the red."""
    ny = nx = 20
    wave = np.arange(4700.0, 5300.0, 0.5)
    yy, xx = np.mgrid[:ny, :nx]
    blob = np.exp(-((xx - 10) ** 2 + (yy - 10) ** 2) / (2 * 3.0 ** 2))
    v = vgrad[0] + (vgrad[1] - vgrad[0]) * xx / (nx - 1)                         # km/s per spaxel
    sig_A = np.hypot(sig_int / C * lam0, 3.5 / 2.3548)
    mu = lam0 * (1 + v / C)
    prof = np.exp(-0.5 * ((wave[:, None, None] - mu[None]) / sig_A) ** 2) / (sig_A * np.sqrt(2 * np.pi))
    flux = 1.0 + slope * (wave[:, None, None] - lam0) + amp * prof * blob[None]
    if contam_red:
        flux = flux + contam_red * np.exp(-0.5 * ((wave[:, None, None] - (lam0 + 30.0)) / 2.0) ** 2)
    rng = np.random.default_rng(seed)
    flux = flux + rng.normal(0, noise, flux.shape)
    arm = Arm(name="blue", path="", flux=flux, var=None, header=None, wcs=None, wave=wave, native_frame="air",
              fwhm_A=3.5, pixscale=(0.3, 0.3), valid=np.ones((ny, nx), bool))
    return arm, v, blob, np.full(wave.size, noise)


def test_moment_maps_recover_velocity_gradient_and_dispersion():
    arm, v_true, blob, noise = _vel_arm()
    mm = LM.moment_maps(arm, 5000.0, 12.0, side=20.0, gap=2.0, noise=noise)
    core = blob > 0.6
    assert mm.detected[core].all()
    assert np.nanmax(np.abs(mm.v[core] - v_true[core])) < 20.0                  # km/s
    sig = mm.sigma_kms[core]
    assert np.isfinite(sig).all() and abs(np.median(sig) - 120.0) < 20.0        # instrument removed
    assert mm.inst_sigma_kms == pytest.approx(C * 3.5 / 2.3548 / 5000.0, rel=1e-3)
    # M0 equals the line-map flux
    lmap = LM.narrowband_map(arm, 5000.0, 12.0, side=20.0, gap=2.0, noise=noise)
    assert np.allclose(mm.m0, lmap.line, equal_nan=True)
    assert mm.m0[10, 10] == pytest.approx(30.0, rel=0.05)


def test_moment_maps_blank_faint_spaxels_and_errors_are_calibrated():
    arm, v_true, blob, noise = _vel_arm(noise=0.3, seed=11, amp=12.0)
    mm = LM.moment_maps(arm, 5000.0, 12.0, side=20.0, gap=2.0, noise=noise, snr_min=5.0)
    assert not mm.detected[0, 0] and np.isnan(mm.v[0, 0]) and np.isnan(mm.sigma_kms[0, 0])   # far from the blob
    assert mm.detected[10, 10]
    # Monte Carlo: scatter of M1-velocity at a mid-S/N spaxel vs the reported error
    vs, errs = [], []
    for sd in range(40):
        a, _, _, nz = _vel_arm(noise=0.3, seed=100 + sd, amp=12.0)
        m = LM.moment_maps(a, 5000.0, 12.0, side=20.0, gap=2.0, noise=nz, snr_min=3.0)
        if m.detected[10, 7]:
            vs.append(m.v[10, 7]); errs.append(m.v_err[10, 7])
    assert len(vs) > 30
    assert 0.5 < np.std(vs) / np.median(errs) < 2.0


def test_aperture_velocity_and_unresolved_dispersion():
    arm, v_true, blob, noise = _vel_arm(sig_int=10.0, vgrad=(50.0, 50.0))
    mm = LM.moment_maps(arm, 5000.0, 12.0, side=20.0, gap=2.0, noise=noise)
    mask = (blob > 0.5).astype(float)
    av = LM.aperture_velocity(mm, mask)
    assert av["n"] >= 3 and abs(av["v"] - 50.0) < 10 and av["rms"] < 10
    assert LM.aperture_velocity(mm, np.zeros_like(mask)) is None
    assert np.isnan(mm.sigma_kms[10, 10]) or mm.sigma_kms[10, 10] < 60          # barely above the instrument width


def test_window_controls_asymmetric_one_sided_and_units():
    arm, v_true, blob, noise = _vel_arm(contam_red=40.0, vgrad=(0.0, 0.0), slope=0.0)
    # a neighbouring line sits at 5030 A: a red window ending at 5022 is clean, one reaching 5035 is contaminated
    ok = LM.narrowband_map(arm, 5000.0, 10.0, noise=noise, blue_gap=2.0, blue_side=15.0, red_gap=2.0, red_side=10.0)
    assert ok.line[10, 10] == pytest.approx(30.0, rel=0.05)
    bad = LM.narrowband_map(arm, 5000.0, 10.0, noise=noise, blue_gap=2.0, blue_side=15.0, red_gap=10.0, red_side=25.0)
    assert bad.windows["red"][1] > 5025
    assert bad.line[10, 10] < ok.line[10, 10] - 20                             # contaminated continuum lowers the line
    one = LM.narrowband_map(arm, 5000.0, 10.0, noise=noise, blue_gap=2.0, blue_side=15.0, red_gap=10.0, red_side=25.0,
                            use_red=False)
    assert "red" not in one.windows and one.notes
    assert one.line[10, 10] == pytest.approx(ok.line[10, 10], rel=0.05)         # one-sided avoids the contaminant
    # asymmetric windows are placed where asked
    asym = LM.narrowband_map(arm, 5000.0, 10.0, noise=noise, blue_gap=1.0, blue_side=8.0, red_gap=4.0, red_side=12.0)
    assert asym.windows["blue"][1] == pytest.approx(4989.0, abs=0.6) and asym.windows["red"][0] == pytest.approx(5014.0, abs=0.6)
    # mean units = sum / window width
    mean = LM.narrowband_map(arm, 5000.0, 10.0, noise=noise, mean=True)
    tot = LM.narrowband_map(arm, 5000.0, 10.0, noise=noise)
    width = tot.n_line * 0.5
    assert mean.units == "mean flux" and np.allclose(mean.line * width, tot.line, equal_nan=True)
    assert np.allclose(mean.var * width ** 2, tot.var, equal_nan=True)


def test_fit_continuum_mode_handles_slope_and_wide_window():
    arm, v_true, blob, noise = _vel_arm(vgrad=(0.0, 0.0), slope=0.05, sig_int=80.0)
    fit = LM.narrowband_map(arm, 5000.0, 20.0, continuum="fit", noise=noise)
    assert "fit" in fit.windows and fit.line[10, 10] == pytest.approx(30.0, rel=0.06)
    assert abs(np.nanmedian(fit.line[0:3, :])) < 1.5                              # empty spaxels stay ~0
    none = LM.narrowband_map(arm, 5000.0, 20.0, continuum="none", noise=noise)
    assert none.line[0, 0] > 30                                                    # ~1 + 0.05*Dlam dominates without subtraction
    narrow = LM.narrowband_map(arm, 5000.0, 3.0, continuum="fit", noise=noise)    # < 12 channels
    assert narrow.notes
    with pytest.raises(ValueError):
        LM.narrowband_map(arm, 5000.0, 10.0, continuum="bogus", noise=noise)


def test_moment_fits_export(tmp_path):
    from astropy.io import fits
    arm, *_ = _vel_arm()
    mm = LM.moment_maps(arm, 5000.0, 12.0, noise=np.full(arm.wave.size, 0.05))
    p = LM.save_moments_fits(mm, str(tmp_path / "mm.fits"), None, "test", 1.0)
    with fits.open(p) as h:
        assert [x.name for x in h][1:] == ["M0", "M0ERR", "SNR", "M1", "VEL", "VELERR", "SIGMA", "SIGRAW", "SIGERR"]
        assert h[0].header["LAM0"] == 5000.0


def test_pipeline_moment_maps_and_refit_velocity(pipe, demo):
    z = demo["truth"]["z_src1"]
    ln = LINES_BY_NAME["[O II] 3727"]
    lam, span = LM.observed_line_center(ln, z)
    mm = pipe.moment_maps(lam, 0.5 * span + 6.0, blue_gap=2.0, blue_side=20.0, red_gap=2.0, red_side=20.0)
    assert mm is not None and mm.arm == "red"
    ap = pipe.masks["red"]["A"]
    av = LM.aperture_velocity(mm, ap)
    assert av is not None and abs(av["v"]) < 150.0                                # no velocity field in the mock
    assert pipe.moment_maps(100.0, 5.0) is None
    pipe.fit_aperture("A", z, "lines")
    out = pipe.refit_with_line_map("A", z)
    assert isinstance(out["velocity"], list)
    for r in out["velocity"]:
        assert {"line", "v", "v_err", "rms", "n"} <= set(r)
