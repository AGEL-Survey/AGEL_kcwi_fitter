"""Tests for 0.2.0 features: group-aware deblend, partial re-extraction, robust y-limits, white-light FITS."""
import pytest
import numpy as np
from astropy.io import fits

from kcwilensfit import __version__
from kcwilensfit.plotting import robust_ylim


def test_version():
    assert __version__ == "0.2.0"


def test_robust_ylim_ignores_spikes():
    f = np.random.default_rng(0).normal(1.0, 0.1, 2000)
    f[::50] = 1e4
    lo, hi = robust_ylim(f)
    assert hi < 5 and lo > -5


def _mk(demo, **kw):
    from kcwilensfit.pipeline import Pipeline
    cfg = dict(blue_cube=demo["paths"]["blue"], red_cube=demo["paths"]["red"], apertures=demo["apertures"],
               n_bootstrap=0, sweep_degrees="", crosscheck_arms=False, **kw)
    p = Pipeline(cfg, log=lambda m: None)
    p.load(); p.estimate_sky(); p.set_apertures(cfg["apertures"])
    return p


def test_deblend_group_members_not_separated():
    from kcwilensfit.extraction import deblend
    from kcwilensfit.cubeio import Arm
    # two identical-position templates in one group would be singular if fitted separately
    ny = nx = 12; nw = 6
    yy, xx = np.mgrid[:ny, :nx]
    t1 = np.exp(-((xx - 4) ** 2 + (yy - 6) ** 2) / 4.); t1 /= t1.sum()
    t2 = np.exp(-((xx - 5) ** 2 + (yy - 6) ** 2) / 4.); t2 /= t2.sum()
    t3 = np.exp(-((xx - 9) ** 2 + (yy - 6) ** 2) / 4.); t3 /= t3.sum()
    flux = (3 * (t1 + t2))[None] * np.ones((nw, 1, 1)) + 5 * t3[None]
    arm = Arm(name="blue", path="", flux=flux.astype(float), var=None, header=None, wcs=None,
              wave=np.linspace(4000, 4100, nw), native_frame="air", fwhm_A=3.0, pixscale=(0.3, 0.3),
              valid=np.ones((ny, nx), bool))
    from kcwilensfit.noise import SkyModel
    import inspect
    sky = SkyModel.__new__(SkyModel)
    sky.bg = np.zeros(nw); sky.noise = np.full(nw, 1e-3); sky.bg_var = None; sky.source = "sky_box"
    sky.correlation_factor = lambda n: 1.0
    masks = [np.ones((ny, nx))] * 3
    specs, diag = deblend(arm, sky, [t1, t2, t3], masks, np.ones((ny, nx), bool), False, False, False,
                          groups=["a", "a", None])
    assert diag["cond"] < 1e3
    # group 'a' total (members summed) recovers 6x(each template's unit light)
    assert np.allclose(specs[0].flux + specs[1].flux, 6.0, rtol=1e-3)
    assert np.allclose(specs[2].flux, 5.0, rtol=1e-3)


def test_partial_reextract_keeps_other_fits(demo):
    p = _mk(demo)
    p.extract()
    ids = [a for a in p.spectra if not a.startswith("group:")]
    keep, redo = ids[0], ids[1]
    from kcwilensfit.redshift import ApertureResult
    for a in (keep, redo):
        p.results[a] = ApertureResult(id=a, role="source", group="", mode="lines", z=1.0, z_err=1e-4, status="tentative")
    kept_obj = p.spectra[keep]
    p.extract(only=[redo])
    assert p.spectra[keep] is kept_obj
    assert keep in p.results and redo not in p.results
    assert set(p.spectra) >= set(ids)


def test_whitelight_fits_has_two_extensions(demo, tmp_path):
    from kcwilensfit.report import save_whitelight_fits
    p = _mk(demo)
    f = save_whitelight_fits(p, str(tmp_path / "wl.fits"))
    with fits.open(f) as h:
        assert [x.name for x in h[1:]] == ["BLUE", "RED"]
        assert h[1].data.shape == p.whitelight["blue"].shape


def test_line_thumbnail_map(demo):
    from kcwilensfit.plotting import line_map
    p = _mk(demo)
    lam = float(np.mean(p.arms["blue"].wave))
    img, arm = line_map(p, lam)
    assert img.shape == p.arms[arm].valid.shape


@pytest.mark.slow
def test_line_figure_with_thumbnails(demo):
    p = _mk(demo)
    p.extract()
    p.fit_all()
    from kcwilensfit.plotting import fig_lines
    n = 0
    for r in p.results.values():
        fig = fig_lines(r, p)
        if fig is not None:
            fig.savefig(str(demo["paths"]["blue"]) + f".lines{n}.png", dpi=60)
            assert len(fig.axes) >= 2
            n += 1
    assert n > 0


def _spec(n=600, sig=0.0002, seed=1):
    from kcwilensfit.extraction import ArmSpectrum
    rng = np.random.default_rng(seed)
    w = 8300 + np.arange(n) * 1.0
    return ArmSpectrum(w, rng.normal(0, sig, n), np.full(n, sig ** 2)), sig


def test_tophat_artefact_removed_but_bright_lines_kept():
    from kcwilensfit.extraction import reject_spikes
    for fwhm in (7.5, 2.5):                       # red-arm-like and blue-arm-like resolution [pix]
        # bright (100 sigma) resolved Gaussian line: must survive
        s, sig = _spec()
        x = np.arange(s.wave.size)
        s.flux += 100 * sig * np.exp(-0.5 * ((x - 300) / (fwhm / 2.3548)) ** 2)
        before = s.flux.copy()
        assert reject_spikes(s, fwhm_pix=fwhm) == 0
        assert np.allclose(s.flux, before)
        # faint line just above threshold: also survives
        s, sig = _spec(seed=2)
        s.flux += 9 * sig * np.exp(-0.5 * ((x - 300) / (fwhm / 2.3548)) ** 2)
        assert reject_spikes(s, fwhm_pix=fwhm) == 0
    # the src5 artefact: 3-pixel top hat, 80 sigma, sharp edges (red-arm resolution)
    s, sig = _spec()
    s.flux[300:303] += 80 * sig
    rep = []
    assert reject_spikes(s, fwhm_pix=7.5, report=rep) >= 3
    assert np.isnan(s.flux[300:303]).all() and len(rep) == 1
    # without the instrumental width nothing multi-pixel is touched (old behaviour)
    s, sig = _spec()
    s.flux[300:303] += 80 * sig
    assert reject_spikes(s) == 0


def test_overlay_marks_uv_lines_blueward_of_lya_and_all_components():
    from matplotlib.figure import Figure
    from kcwilensfit.lines import LINES_BY_NAME, default_line_names, visible_components
    from kcwilensfit.plotting import _line_overlay
    z = 2.5
    names = {l.name for l, _, _ in visible_components(z, 3500, 5600)}
    assert {"Si II 1190", "Si II 1193", "Si III 1206", "Ly-alpha"} <= names
    # a multiplet is reported with all of its in-range components
    comps = {l.name: c for l, _, c in visible_components(z, 3500, 5600)}
    assert len(comps["C IV 1549 (em)"]) == 2
    # a line whose strongest component is out of range but a weaker one is in range is still shown
    lo = 1238.82 * (1 + z)
    assert any(l.name == "N V 1240 (em)" for l, _, _ in visible_components(z, lo + 1, 5600))
    # plot-only lines are not scored by the blind search
    assert "Ly-beta" in LINES_BY_NAME and "Ly-beta" not in default_line_names("both")
    assert "Si II 1190" in default_line_names("absorption")
    ax = Figure().subplots()
    _line_overlay(ax, z, 3500, 5600)
    assert len(ax.lines) >= len(names)


def test_igm_transmission_and_custom_library(tmp_path):
    import numpy as np
    from kcwilensfit.igm import transmission_rest
    from kcwilensfit.templates import build_custom_library, resolve_library
    lam = np.linspace(900, 2000, 500)
    t = transmission_rest(lam, 3.0)
    assert np.all((t > 0) & (t <= 1))
    assert t[lam > 1230].min() > 0.999          # nothing redward of Lya
    assert t[(lam > 1050) & (lam < 1200)].mean() < 0.9   # forest absorbs blueward of Lya
    a = (lam, 1 + 0 * lam); b = (lam, 2 + np.sin(lam / 50.0))
    p = build_custom_library([a, b], str(tmp_path / "lbg.npz"), fwhm=3.0)
    L = resolve_library("custom", p, "vacuum")
    m = L.metadata()
    assert m["n_age"] == 2 and abs(m["fwhm_median"] - 3.0) < 1e-9


def test_source_apply_igm_setting():
    from kcwilensfit.schema import FIELDS, defaults
    from kcwilensfit import ppxf_fit as pf
    assert any(f.key == "source_apply_igm" for f in FIELDS)
    assert defaults()["source_apply_igm"] is False
    assert pf.FitSettings.__dataclass_fields__["apply_igm"].default is False
