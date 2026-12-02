"""Instrumental LSF from sky lines: arm FWHM, per-column (slice) variation and its sigma systematic."""
import numpy as np
import pytest
from astropy.io import fits

from kcwilensfit import lsf as L
from kcwilensfit.pipeline import Pipeline

F2S = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
C = 299792.458


def _add_sky(cube, wave, fwhm_cols, lines, amp, rng):
    out = cube.astype(np.float64).copy()
    for lam in lines:
        for ix, fw in enumerate(fwhm_cols):
            prof = amp * np.exp(-0.5 * ((wave - lam) / (fw * F2S)) ** 2)
            out[:, :, ix] += prof[:, None]
    return out


def test_column_lsf_recovers_per_slice_fwhm():
    rng = np.random.default_rng(3)
    wave = np.arange(5600.0, 6600.0, 1.0)
    fw = 6.0 + 1.0 * np.sin(np.linspace(0, 3, 24))                       # true FWHM of the 24 slices
    cube = rng.normal(0, 1.0, (wave.size, 8, 24))
    cube = _add_sky(cube, wave, fw, [6300.304, 6363.776], 300.0, rng)
    m = L.measure_arm_fwhm(wave, cube)
    assert m["n"] == 2 and abs(m["fwhm_A"] - np.mean(fw)) < 0.15
    col = L.measure_column_lsf(wave, cube)
    assert col["native_slices"] and col["lam"].size == 2
    assert np.nanmax(np.abs(col["fwhm"] - fw[None, :])) < 0.5
    # an aperture on the broad slices only: the assumed (mean) FWHM is too small -> sigma_fit too high
    w = np.zeros(24); w[np.argsort(fw)[-6:]] = 1.0
    r = L.lsf_sigma_systematic(col, w, float(np.mean(fw)), 250.0)
    assert r["sigma_shift_kms"] > 0 and r["sigma_sys_kms"] > r["err_sigma_kms"] - 1e-9
    # an aperture on all slices equally and the matching assumed FWHM: nothing to correct
    r0 = L.lsf_sigma_systematic(col, np.ones(24), float(np.sqrt(np.mean((fw * F2S) ** 2)) / F2S), 250.0)
    assert abs(r0["sigma_shift_kms"]) < 5.0


@pytest.mark.slow
def test_pipeline_lsf_options_end_to_end(demo, tmp_path):
    t = demo["truth"]
    rng = np.random.default_rng(5)
    paths = {}
    for name in ("blue", "red"):
        with fits.open(demo["paths"][name]) as h:
            hdu = next(x for x in h if x.data is not None and x.data.ndim == 3)
            cube = np.asarray(hdu.data, float); hdr = hdu.header.copy()
            nw = cube.shape[0]
            wave = (hdr["CRVAL3"] + (np.arange(nw) + 1 - hdr.get("CRPIX3", 1.0)) * hdr.get("CD3_3", hdr.get("CDELT3")))
        if hdr.get("CTYPE3", "").upper().startswith("WAVE"):
            from kcwilensfit.wavelength import vac_to_air
            wave = vac_to_air(wave)
        nx = cube.shape[2]
        fwhm_cols = 6.5 + 1.2 * np.linspace(-1, 1, nx)                  # broad on one side of the field
        sd = np.nanstd(cube, axis=0)
        amp = 400.0 * np.median(sd[sd > 0])
        lines = [5577.339, 4046.563] if name == "blue" else [6300.304, 6363.776]
        sky = _add_sky(np.nan_to_num(cube), wave, fwhm_cols, lines, amp, rng)
        out = tmp_path / f"{name}_sky.fits"
        fits.PrimaryHDU(sky.astype(np.float32), header=hdr).writeto(out)
        paths[name] = str(out)
    cfg = dict(blue_cube=demo["paths"]["blue"], red_cube=demo["paths"]["red"], apertures=demo["apertures"],
               n_bootstrap=0, sweep_degrees="", sweep_add_degrees="", crosscheck_arms=False,
               lsf_source="skylines", lsf_variation="per_slice", blue_sky_cube=paths["blue"], red_sky_cube=paths["red"])
    p = Pipeline(cfg, log=lambda m: None)
    p.load()
    for name in ("blue", "red"):
        assert abs(p.arms[name].fwhm_A - 6.5) < 0.4, (name, p.arms[name].fwhm_A)      # mean of the column FWHMs
        assert name in p.lsf_cols
    p.estimate_sky(); p.set_apertures(cfg["apertures"]); p.extract()
    r = p.fit_aperture("deflector", z_guess=t["z_defl"], mode="continuum")
    assert "lsf_variation" in r.detail and np.isfinite(r.sigma_sys)
    assert any("LSF variation" in n for n in r.notes)
    # default options: nothing is measured or added
    p2 = Pipeline({**cfg, "lsf_source": "table", "lsf_variation": "none"}, log=lambda m: None)
    p2.load()
    assert not p2.lsf_cols and p2.arms["red"].fwhm_A != p.arms["red"].fwhm_A
