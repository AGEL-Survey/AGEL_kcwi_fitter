"""Instrumental line-spread function (LSF) from night-sky emission lines.

Two jobs, both needing a cube that still contains the sky (NOT sky-subtracted: the sky-subtracted ``icubes`` carry only
residuals, whose widths are not the LSF):

1. ``measure_arm_fwhm`` -- the instrumental FWHM of an arm, from isolated sky lines in the median spectrum.  This is the
   alternative (``lsf_source = 'skylines'``) to the nominal table value lambda_c / R(grating, slicer) of ``constants.py``.
2. ``measure_column_lsf`` / ``lsf_sigma_systematic`` -- the LSF varies from slice to slice and across the field
   (``lsf_variation = 'per_slice'``).  The sky lines are fitted separately in every spatial column of the cube.  In a
   native DRP cube the x axis IS the slice index (24 slices); in a cube resampled onto a sky grid ('_wcs' products) a
   column is a mixture of slices, so the map is smoothed and the result is reported as 'column-wise', not 'per-slice'.
   The aperture-weighted LSF is compared with the single value the fit assumed, and the difference becomes an
   additional systematic on sigma (propagated by ``redshift.RedshiftEngine._fit_continuum``).

Why a width mismatch matters: the fit matches the templates to the instrumental resolution it is TOLD
(sigma_adopted) while the data carry the true one (sigma_true); the fitted dispersion then satisfies
sigma_fit^2 = sigma_gal^2 + sigma_true^2 - sigma_adopted^2, so
sigma_gal = sqrt(sigma_fit^2 - (sigma_true^2 - sigma_adopted^2)).  For an aperture that samples several slices
the effective LSF is the light-weighted MIXTURE of the slice LSFs, whose variance is the weighted mean of the
slice variances.

Only isolated lines with secure air wavelengths are used (Hg street-lamp lines and [O I]); the OH bands are blended
doublets at KCRM resolution.  Extra isolated lines (air wavelengths) can be added by the user.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit

C_KMS = 299792.458
FWHM2SIG = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

# (air wavelength [A], name)  -- NIST / Osterbrock+1996; same set as skylines.SKY_LINES
SKY_LSF_LINES: List[Tuple[float, str]] = [
    (4046.563, "Hg I"), (4358.328, "Hg I"), (5460.735, "Hg I"),
    (5577.339, "[O I]"), (6300.304, "[O I]"), (6363.776, "[O I]"),
]
MIN_SNR = 10.0


def _gauss(x, a, c, s, b, m):
    return a * np.exp(-0.5 * ((x - c) / s) ** 2) + b + m * (x - c)


def fit_sky_line(wave: np.ndarray, spec: np.ndarray, lam0: float, half: float = 12.0, min_snr: float = MIN_SNR
                 ) -> Optional[Dict]:
    """Gaussian + linear baseline around ``lam0``; None unless the line is clean and significant."""
    sel = (wave > lam0 - half) & (wave < lam0 + half)
    if sel.sum() < 12 or wave.min() > lam0 - half or wave.max() < lam0 + half:
        return None
    x, y = wave[sel], np.asarray(spec[sel], float)
    ok = np.isfinite(y)
    if ok.sum() < 12:
        return None
    x, y = x[ok], y[ok]
    edge = np.r_[y[:4], y[-4:]]
    base = float(np.median(edge))
    noise = float(1.4826 * np.median(np.abs(edge - base))) or float(np.std(edge)) or 1e-30
    amp0 = float(y.max() - base)
    if amp0 < 3.0 * noise:
        return None
    try:
        p, cv = curve_fit(_gauss, x, y, p0=[amp0, x[np.argmax(y)], 2.5, base, 0.0], maxfev=8000)
    except Exception:
        return None
    err = np.sqrt(np.clip(np.diag(cv), 0, None))
    sig = abs(float(p[2]))
    if not np.all(np.isfinite(err)) or abs(p[1] - lam0) > 4.0 or not (0.4 < sig < 8.0) or p[0] <= 0:
        return None
    snr = float(p[0] / err[0]) if err[0] > 0 else 0.0
    if snr < min_snr:
        return None
    return dict(lam=float(lam0), centre=float(p[1]), fwhm=float(sig / FWHM2SIG), fwhm_err=float(err[2] / FWHM2SIG), snr=snr)


def _lines(extra: Sequence[float] = ()) -> List[Tuple[float, str]]:
    return list(SKY_LSF_LINES) + [(float(l), "user") for l in extra]


def measure_arm_fwhm(wave_air: np.ndarray, cube: np.ndarray, extra_lines: Sequence[float] = (),
                     min_snr: float = MIN_SNR) -> Dict:
    """Instrumental FWHM [A] of one arm from the median spectrum of a sky-containing cube (nw, ny, nx)."""
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            spec = np.nanmedian(cube.reshape(cube.shape[0], -1), axis=1)
    rows = []
    for lam, nm in _lines(extra_lines):
        r = fit_sky_line(wave_air, spec, lam, min_snr=min_snr)
        if r is not None:
            r["name"] = nm
            rows.append(r)
    out = dict(lines=rows, n=len(rows), fwhm_A=None, err_A=None, spread_A=None)
    if rows:
        f = np.array([r["fwhm"] for r in rows]); e = np.array([max(r["fwhm_err"], 0.02 * r["fwhm"]) for r in rows])
        w = 1.0 / e ** 2
        m = float(np.sum(w * f) / np.sum(w))
        out.update(fwhm_A=m, err_A=float(max(np.sqrt(1.0 / np.sum(w)), (np.std(f, ddof=1) / np.sqrt(len(f))) if len(f) > 1 else 0.0)),
                   spread_A=float(np.std(f, ddof=1)) if len(f) > 1 else 0.0)
    return out


def measure_column_lsf(wave_air: np.ndarray, cube: np.ndarray, extra_lines: Sequence[float] = (),
                       min_snr: float = 6.0, smooth_cols: int = 0) -> Dict:
    """FWHM of every sky line in every spatial column x of the cube (median over y).

    Returns ``lam`` (nline,), ``fwhm`` (nline, nx) [A] and ``err`` (NaN where a column's fit failed), plus
    ``native_slices`` = True when nx <= 40 (the x axis is then the KCWI slice index)."""
    nw, ny, nx = cube.shape
    import warnings
    lines = _lines(extra_lines)
    # which lines does the arm cover and the median spectrum show?
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(cube.reshape(nw, -1), axis=1)
    use = [(lam, nm) for lam, nm in lines if fit_sky_line(wave_air, med, lam, min_snr=MIN_SNR) is not None]
    fw = np.full((len(use), nx), np.nan)
    er = np.full((len(use), nx), np.nan)
    for ix in range(nx):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            col = np.nanmedian(cube[:, :, ix], axis=1)
        for k, (lam, nm) in enumerate(use):
            r = fit_sky_line(wave_air, col, lam, min_snr=min_snr)
            if r is not None:
                fw[k, ix], er[k, ix] = r["fwhm"], max(r["fwhm_err"], 0.02 * r["fwhm"])
    if smooth_cols and nx > 2 * smooth_cols:
        for k in range(len(use)):
            f = fw[k].copy()
            for ix in range(nx):
                lo, hi = max(0, ix - smooth_cols), min(nx, ix + smooth_cols + 1)
                g = np.isfinite(f[lo:hi])
                if g.sum():
                    fw[k, ix] = np.nanmean(f[lo:hi])
    return dict(lam=np.array([u[0] for u in use]), names=[u[1] for u in use], fwhm=fw, err=er,
                native_slices=bool(nx <= 40), nx=nx)


def lsf_sigma_systematic(col: Dict, col_weights: np.ndarray, adopted_fwhm_A: float, sigma_fit_kms: float,
                         min_cols: int = 3) -> Optional[Dict]:
    """Additional systematic [km/s] on sigma from the slice-to-slice LSF, for an aperture whose light falls on spatial
    columns with weights ``col_weights`` (nx,).

    sigma_true^2 is the light-weighted mean of the column variances (the variance of a mixture of Gaussians with a common
    centre); the shift is evaluated at each measured line and averaged with inverse-variance weights."""
    w = np.clip(np.nan_to_num(np.asarray(col_weights, float)), 0, None)
    if col["lam"].size == 0 or w.sum() <= 0:
        return None
    rows = []
    for k, lam in enumerate(col["lam"]):
        f, e = col["fwhm"][k], col["err"][k]
        g = np.isfinite(f) & (w > 0)
        if g.sum() < min_cols or w[g].sum() < 0.5 * w.sum():
            continue
        ww = w[g] / w[g].sum()
        var_cols = (f[g] * FWHM2SIG) ** 2                                   # sigma^2 [A^2] of each column
        s2_true = float(np.sum(ww * var_cols))
        # error of the weighted mean variance: line-fit errors + spread across columns (finite sampling of slices)
        e_fit = float(np.sqrt(np.sum((ww * 2.0 * (f[g] * FWHM2SIG) * (e[g] * FWHM2SIG)) ** 2)))
        e_spread = float(np.std(var_cols, ddof=1) / np.sqrt(max(g.sum(), 1))) if g.sum() > 1 else 0.0
        s2_adopt = (adopted_fwhm_A * FWHM2SIG) ** 2
        conv = (C_KMS / lam) ** 2                                           # A^2 -> (km/s)^2
        rows.append(dict(lam=float(lam), fwhm_mean=float(np.sqrt(s2_true) / FWHM2SIG),
                         fwhm_spread=float(np.std(f[g], ddof=1)) if g.sum() > 1 else 0.0,
                         delta_var=float((s2_true - s2_adopt) * conv), err_var=float(np.hypot(e_fit, e_spread) * conv)))
    if not rows:
        return None
    d = np.array([r["delta_var"] for r in rows]); e = np.array([max(r["err_var"], 1.0) for r in rows])
    wt = 1.0 / e ** 2
    delta = float(np.sum(wt * d) / np.sum(wt)); err = float(np.sqrt(1.0 / np.sum(wt)))
    sig = max(float(sigma_fit_kms), 1.0)
    shift = delta / (2.0 * sig)                       # sigma_fit - sigma_gal to first order (positive: sigma_fit too high)
    sigma_corr = float(np.sqrt(max(sig ** 2 - delta, 0.0)))
    return dict(rows=rows, delta_var_kms2=delta, err_var_kms2=err, sigma_shift_kms=float(shift),
                sigma_if_lsf_applied=sigma_corr,
                err_sigma_kms=float(err / (2.0 * sig)),
                sigma_sys_kms=float(np.hypot(shift, err / (2.0 * sig))),
                native_slices=bool(col.get("native_slices", False)))


def aperture_column_weights(mask: np.ndarray, light: Optional[np.ndarray] = None) -> np.ndarray:
    """(nx,) light weight of an aperture on each spatial column: sum over y of mask * max(light, 0)."""
    m = np.asarray(mask, float)
    if light is not None:
        l = np.clip(np.nan_to_num(np.asarray(light, float)), 0, None)
        if l.shape == m.shape and l.sum() > 0:
            m = m * l
    return m.sum(axis=0)
