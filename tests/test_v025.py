"""Header-reference file (hdrref.py) and the WAVGOOD trim it feeds."""
import numpy as np
from astropy.io import fits

from kcwilensfit import cubeio, hdrref
from kcwilensfit.schema import defaults

REF = """SIMPLE: True -- file does conform to FITS standard
NAXIS3: 200 -- length of data axis 3
HISTORY:   KCWI DERP Version: 1.0.2 DEV 2018/04/00
BGRATNAM: BL -- Blue Grating name
IFUNAM: Medium -- IFU position name
SKYCOR: True -- sky corrected?
SKYMAST: kb_sky.fits -- master sky file
WAVALL0: 4000.0 -- Low inclusive wavelength
WAVALL1: 4199.0 -- High inclusive wavelength
WAVGOOD0: 4020.0 -- Low good wavelength
WAVGOOD1: 4160.0 -- High good wavelength
AVWVSIG: 0.14 -- Avg. bar wave sigma (Ang)
CRVAL3: 4000.0 -- Wavelength zeropoint
DARCOR: True -- DAR corrected?
DARANG: -33.6 -- DAR projection angle (deg)
"""


def _cube(tmp_path, crval=4000.0):
    f = tmp_path / "blue.fits"
    h = fits.PrimaryHDU(np.ones((200, 6, 6), np.float32))
    h.header.update(CTYPE3="AWAV", CUNIT3="Angstrom", CRVAL3=crval, CRPIX3=1.0, CDELT3=1.0)
    h.writeto(f, overwrite=True)
    return str(f)


def test_parse_and_fill(tmp_path):
    p = tmp_path / "ref.txt"; p.write_text(REF)
    ref = hdrref.parse_header_reference(str(p))
    assert ref["SKYCOR"] is True and ref["WAVGOOD0"] == 4020.0 and ref["BGRATNAM"] == "BL"
    assert "DERP Version" in ref["_drp"]
    hd = fits.Header(); hd["SKYCOR"] = False
    got = hdrref.fill_header(hd, ref)
    assert hd["SKYCOR"] is False and "SKYCOR" not in got          # the cube's own keyword always wins
    assert hd["DARCOR"] is True and hd["WAVGOOD1"] == 4160.0


def test_trim_to_wavgood_from_reference(tmp_path):
    p = tmp_path / "ref.txt"; p.write_text(REF)
    cube = _cube(tmp_path)
    cfg = defaults(); cfg["blue_header_ref"] = str(p)
    a = cubeio.load_arm("blue", cube, cfg)
    assert a.wave.min() >= 4020.0 and a.wave.max() <= 4160.0 and a.hdr_ref["SKYCOR"] is True
    from kcwilensfit import dar
    assert "DARCOR = True" in dar.header_dar_statement(a.header)
    cfg["trim_to_wavgood"] = False
    assert cubeio.load_arm("blue", cube, cfg).flux.shape[0] == 200
    assert cubeio.load_arm("blue", cube, defaults()).hdr_ref is None


def test_mismatched_reference_is_ignored(tmp_path):
    p = tmp_path / "ref.txt"; p.write_text(REF)
    cfg = defaults(); cfg["blue_header_ref"] = str(p)
    a = cubeio.load_arm("blue", _cube(tmp_path, crval=5600.0), cfg)
    assert a.hdr_ref is None and any("does not match" in l for l in a.info)
    cfg["blue_header_ref"] = str(tmp_path / "missing.txt")
    assert any("could not be read" in l for l in cubeio.load_arm("blue", _cube(tmp_path), cfg).info)


def test_continuum_plot_draws_model_only_on_fitted_pixels():
    from types import SimpleNamespace as NS
    from kcwilensfit import plotting as P
    lam = np.linspace(4000, 8000, 400)
    gp = np.arange(200, 400)
    pp = NS(bestfit=np.ones(400))
    res = NS(id="d", z=0.5, sigma=200.0, sigma_err=5.0, snr_per_A=10.0,
             artifacts={"ppxf": dict(pp=pp, fs=NS(lam=lam, frame="air"), goodpixels=gp, flux=np.ones(400) * 1.1, chi2=1.0,
                                     degraded_frac=0.5)})
    fig = P.fig_continuum_fit(res)
    ys = fig.axes[0].lines[1].get_ydata()
    assert np.all(np.isnan(ys[:200])) and np.all(ys[200:] == 1.0)


def test_line_plot_defaults_do_not_alter_data():
    import inspect
    from kcwilensfit import plotting as P
    for f in (P.fig_spectra, P.fig_continuum_fit, P.spectra_view_limits):
        sig = inspect.signature(f).parameters
        assert sig["despike"].default is False and sig["blank_windows"].default is False


def test_line_panels_respect_detection_threshold():
    from types import SimpleNamespace as NS
    from kcwilensfit import plotting as P
    ws = np.linspace(5000, 5100, 200)
    ls = NS(wave=ws, flux=np.zeros(200), cont=np.zeros(200))
    lines = [dict(name="Ca II K", kind="stel_abs", snr=9.0, lam_obs=5050.0, z_line=0.1, z_line_err=1e-4),
             dict(name="Ca II H", kind="stel_abs", snr=2.0, lam_obs=5060.0, z_line=0.1, z_line_err=1e-4)]
    res = NS(id="d", artifacts={"line_fit": dict(lines=lines, model=np.ones(200), model_pix=np.arange(200) > 49, z=0.1, z_err=1e-4),
                                "ls": ls})
    pipe = NS(cfg={"detect_snr": 3.0}, arms={})
    titles = [a.get_title() for a in P.fig_lines(res, pipe).axes]
    assert any("Ca II K" in t for t in titles) and not any("Ca II H" in t for t in titles)
    pipe.cfg["detect_snr"] = 10.0
    assert not any("Ca II K" in a.get_title() for a in P.fig_lines(res, pipe).axes)
    ys = P.fig_lines(res, NS(cfg={"detect_snr": 3.0}, arms={})).axes[0].lines
    fit = [l.get_ydata() for l in ys if l.get_color() == "crimson"]
    assert fit and np.isfinite(fit[0]).any()            # the fitted model is drawn (a boolean pixel mask, as linefit stores it)


def test_bootstrap_line_marks_the_fit_that_was_bootstrapped():
    from types import SimpleNamespace as NS
    from kcwilensfit import plotting as P
    rng = np.random.default_rng(0)
    b = dict(ok=True, z_samples=0.69297 + 3e-5 * rng.normal(size=100), sigma_samples=250 + 5 * rng.normal(size=100),
             z_err=3e-5, sigma_err=5.0)
    res = NS(z=0.692928, sigma=254.0, method="lines", artifacts={"bootstrap": b, "ppxf": dict(z=0.69297, sigma=252.0)})
    fig = P.fig_bootstrap(res)
    xs = [l.get_xdata()[0] for l in fig.axes[0].lines]
    assert abs(xs[0] - 0.69297) < 1e-9 and any(abs(x - 0.692928) < 1e-9 for x in xs[1:])
