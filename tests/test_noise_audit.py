"""Noise model: empirical correlation curve, background error, rebinned variance, chi2 calibration."""
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import gaussian_filter

from kcwilensfit import noise as nz
from kcwilensfit import ppxf_fit as pf
from kcwilensfit.cubeio import Arm
from kcwilensfit.extraction import extract_sum


def _arm(nw=120, ny=60, nx=60, corr_sigma=1.2, bg_grad=0.0, seed=0):
    """Cube of spatially correlated Gaussian noise (unit per-spaxel variance) plus an optional bg gradient."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(nw, ny, nx))
    if corr_sigma > 0:
        f = gaussian_filter(f, (0, corr_sigma, corr_sigma))
        f /= f.std()
    f = f + bg_grad * np.linspace(-1, 1, nx)[None, None, :]
    return Arm("blue", "", f.astype(np.float32), None, fits.Header(), None, 4000.0 + np.arange(nw), "air", 2.5,
               (0.3, 0.3), np.ones((ny, nx), bool))


def _empirical_ratio(arm, s, sigma1, step=3):
    sums = [arm.flux[:, y:y + s, x:x + s].sum(axis=(1, 2)) for y in range(0, 60 - s + 1, step)
            for x in range(0, 60 - s + 1, step)]
    return float(np.mean(np.var(np.array(sums), axis=0, ddof=1))) / (s * s * sigma1 ** 2)


def test_correlation_curve_matches_truth_and_saturates():
    arm = _arm()
    sky = nz.estimate_sky(arm, (2, 14, 2, 14), "sky_box", "median", True, np.ones((60, 60), bool))
    assert sky.corr_n is not None and sky.corr_n[0] == 1
    for s in (2, 4, 8):
        truth = _empirical_ratio(arm, s, float(np.median(sky.noise)))
        got = sky.correlation_factor(s * s) ** 2
        assert abs(got / truth - 1) < 0.25, (s, got, truth)
    # a power law would keep growing: the empirical curve flattens, and extrapolation stays modest
    assert sky.correlation_factor(400) ** 2 < 1.5 * sky.correlation_factor(144) ** 2


def test_independent_noise_gives_no_inflation():
    arm = _arm(corr_sigma=0.0)
    sky = nz.estimate_sky(arm, (2, 14, 2, 14), "sky_box", "median", True, np.ones((60, 60), bool))
    assert abs(sky.correlation_factor(25) ** 2 - 1.0) < 0.25


def test_background_error_includes_offset_of_a_biased_box():
    arm = _arm(corr_sigma=0.0, bg_grad=0.15)                    # background rises across the field
    stat_only = nz.estimate_sky(arm, (2, 14, 2, 14), "sky_box", "median", True)
    sky = nz.estimate_sky(arm, (2, 14, 2, 14), "sky_box", "median", True, np.ones((60, 60), bool))
    assert sky.bg_info is not None
    assert np.median(sky.bg_var) > 20 * np.median(stat_only.bg_var)    # box sits at the field edge, offset ~0.15
    assert np.allclose(sky.bg_stat_var, stat_only.bg_var)


def test_extracted_variance_predicts_empty_aperture_scatter():
    arm = _arm(nw=80)
    sky = nz.estimate_sky(arm, (2, 14, 2, 14), "sky_box", "median", True, np.ones((60, 60), bool))
    mask = np.zeros((60, 60)); mask[0:5, 0:5] = 1.0
    fl, pv = [], []
    for y in range(16, 54, 5):
        for x in range(16, 54, 5):
            m = np.roll(np.roll(mask, y, 0), x, 1)
            a = extract_sum(arm, sky, m, None, True, True)
            fl.append(a.flux); pv.append(a.var)
    ratio = np.mean(np.array(fl) ** 2) / np.mean(pv)
    assert 0.6 < ratio < 1.6


def test_rebinned_variance_matches_monte_carlo():
    # white noise on a linear grid, log-rebinned: the propagated variance must match the real scatter
    import ppxf.ppxf_util as util
    rng = np.random.default_rng(3)
    wave = 4000.0 + 1.1 * np.arange(1500)
    sig = 2.0
    outs = []
    for _ in range(400):
        o, ln, vs = util.log_rebin(wave, rng.normal(0, sig, wave.size), velscale=70.0)
        outs.append(o)
    emp = np.var(np.array(outs), axis=0)
    o2, ln, vs = util.log_rebin(wave, np.full(wave.size, sig ** 2), velscale=70.0)
    naive = o2
    fixed = o2 * pf._rebin_variance_factor(wave, 70.0, o2.size)
    sl = slice(20, -20)
    assert abs(np.mean(emp[sl] / fixed[sl]) - 1) < 0.1
    assert np.mean(emp[sl] / naive[sl]) < 0.95            # the unfixed variance was too large


def test_smoothing_factor_lowers_expected_chi2():
    lam = 3000.0 * np.exp(70.0 / 299792.458 * np.arange(1500))      # log grid, 70 km/s pixels
    flux = np.random.default_rng(0).normal(size=lam.size)
    fw = np.full(lam.size, 2.0)
    _, _, _, frac, rho = pf._degrade_galaxy_to_template(lam, flux, np.ones(lam.size), fw, np.full(lam.size, 5.0),
                                                        velscale=70.0)
    assert frac == 1.0 and 0.05 < rho.mean() < 0.3
    # undegraded case: no change
    _, _, _, frac0, rho0 = pf._degrade_galaxy_to_template(lam, flux, np.ones(lam.size), fw, np.full(lam.size, 1.0),
                                                          velscale=70.0)
    assert frac0 == 0.0 and np.all(rho0 == 1.0)
    # the analytic factor reproduces the real variance reduction of smoothed white noise
    import ppxf.ppxf_util as util
    rng = np.random.default_rng(1)
    extra = np.sqrt(5.0 ** 2 - 2.0 ** 2) / np.sqrt(4 * np.log(4))
    sm = np.array([util.varsmooth(lam, rng.normal(size=lam.size), np.full(lam.size, extra)) for _ in range(40)])
    assert abs(np.var(sm[:, 100:-100]) / rho[100:-100].mean() - 1) < 0.35
