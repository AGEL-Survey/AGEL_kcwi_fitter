"""Narrow-band line maps: isolate the light of ONE spectral line from an IFU cube.

Method (the same one QFitsView offers interactively: a line window whose summed flux has the average of
continuum windows on either side removed; see the MaNGA QFitsView tutorial and the MPE "cube spectrum"
page).  Here it is done per spaxel and with errors:

* line window   ``|lam - lam0| <= half``                              (summed, times the channel width)
* continuum     mean flux of a blue and a red side window of width ``side`` placed ``gap`` outside the line
                window; the continuum under the line is the straight line through the two means (one side
                only if the other is outside the data)
* ``line(x,y) = sum_k [f_k - c_k] dlam``  [flux units x A]; variance from the per-channel variance
  (variance cube, or the sky-box noise) plus the error of the continuum means.

Neighbouring spaxels are correlated (resampled slicer data), so the S/N of a single spaxel is right but
sums over many spaxels are optimistic; use the aperture-level errors for numbers you quote.

The map is also used to *improve a fit*: :func:`weight_image` turns the S/N maps of the lines detected at
the fitted redshift into spatial weights, so a re-extraction concentrates on the spaxels where the line
light actually is (instead of weighting by the continuum), and :func:`coherence` checks that two lines
claimed for one redshift come from the same place on the sky.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from .lines import LINES_BY_NAME, Line, observed_wavelengths_air

NORM_MODES = ("none", "peak = 1", "unit sum", "S/N")


@dataclass
class LineMap:
    arm: str
    lam0: float
    half: float
    line: np.ndarray                 # (ny, nx) continuum-subtracted flux x A; NaN where undefined
    cont: np.ndarray                 # continuum level under the line [flux / A]
    var: np.ndarray                  # variance of ``line``
    n_line: int                      # channels in the line window
    windows: Dict[str, Tuple[float, float]] = field(default_factory=dict)   # 'line', 'blue', 'red' -> (lo, hi)
    notes: List[str] = field(default_factory=list)
    units: str = "flux x A"

    @property
    def snr(self) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.where(self.var > 0, self.line / np.sqrt(self.var), np.nan)


def observed_line_center(line: Line, z: float) -> Tuple[float, float]:
    """(centre, full span) in observed AIR Angstrom of a multiplet at ``z``: the strength-weighted mean of its
    components and the distance between the outermost ones."""
    lam = observed_wavelengths_air(line, z)
    w = np.array([c[1] for c in line.comps], float)
    return float(np.sum(w * lam) / np.sum(w)), float(lam.max() - lam.min())


def z_from_line(name: str, lam_obs_air: float) -> float:
    """Redshift that puts the STRONGEST component of catalogue line ``name`` at the observed air wavelength."""
    from .wavelength import air_to_vac
    ln = LINES_BY_NAME[name]
    k = int(np.argmax([c[1] for c in ln.comps]))
    return float(air_to_vac(lam_obs_air) / ln.comps[k][0] - 1.0)


def pick_arm(arms: dict, lam0: float, half: float) -> Optional[str]:
    """Arm that covers the most of ``lam0 +- half`` (None if fewer than 3 channels are covered)."""
    best, cov = None, 0
    for name, arm in arms.items():
        n = int(((arm.wave >= lam0 - half) & (arm.wave <= lam0 + half)).sum())
        if n > cov:
            best, cov = name, n
    return best if cov >= 3 else None


CONTINUUM_MODES = ("sidebands", "fit", "none")


def _side_stats(arm, lo, hi, dl, bg, noise, use_var_cube):
    """(centre, mean image, variance-of-mean image, (first, last) wavelength) of a continuum window, or None if
    fewer than 40 % of its width (and 3 channels) lie inside the data (a sliver is no continuum estimate)."""
    import warnings
    w = arm.wave
    ny, nx = arm.flux.shape[1:]
    s = (w >= lo) & (w <= hi)
    if s.sum() < max(3, int(0.4 * (hi - lo) / dl)):
        return None
    j0, j1 = np.flatnonzero(s)[[0, -1]]
    sub = np.asarray(arm.flux[j0:j1 + 1], float)
    if bg is not None:
        sub = sub - np.asarray(bg, float)[j0:j1 + 1, None, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(sub, axis=0)
        if use_var_cube and arm.var is not None:
            vm = np.nanmean(np.asarray(arm.var[j0:j1 + 1], float), axis=0) / sub.shape[0]
        elif noise is not None:
            vm = np.full((ny, nx), float(np.nanmean(np.asarray(noise, float)[j0:j1 + 1] ** 2)) / sub.shape[0])
        else:
            vm = np.nanvar(sub, axis=0) / sub.shape[0]
    return float(w[j0:j1 + 1].mean()), m, vm, (float(w[j0]), float(w[j1]))


def _fit_continuum_cube(cube, lam_l, frac: float = 0.10, min_out: int = 5):
    """QFitsView / ``velmap.dpuser`` continuum: a straight line fitted per spaxel to the outer ``frac`` (at least
    ``min_out`` channels) of the window at each end, subtracted; then re-fitted to the channels within 1 sigma of
    that first fit (sigma = robust MAD scatter of the window about it) and that fit used.  Returns (continuum cube,
    number of channels used in the second fit)."""
    n = cube.shape[0]
    nout = max(min_out, int(round(frac * n)))
    x = (lam_l - lam_l.mean())[:, None, None]

    def fit(mask):
        M = mask & np.isfinite(cube)
        y = np.where(M, cube, 0.0)
        S0, Sx, Sxx = M.sum(0), (M * x).sum(0), (M * x * x).sum(0)
        Sy, Sxy = y.sum(0), (y * x).sum(0)
        den = S0 * Sxx - Sx ** 2
        with np.errstate(all="ignore"):
            slope = (S0 * Sxy - Sx * Sy) / den
            icpt = (Sy - slope * Sx) / S0
        bad = (S0 < 3) | ~(den > 0)
        return np.where(bad, np.nan, icpt + slope * x), S0

    outer = np.zeros(n, bool)
    outer[:nout] = True
    outer[-nout:] = True
    c1, _ = fit(np.broadcast_to(outer[:, None, None], cube.shape))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = cube - c1
        # robust scatter (MAD): the script uses the plain std of the whole window, which includes the line itself, so
        # the line's wings survive the 1-sigma clip and pull the continuum up (~10 % low line flux in our test)
        med = np.nanmedian(res, axis=0)
        dev = 1.4826 * np.nanmedian(np.abs(res - med[None]), axis=0)
        c2, s0 = fit(np.abs(res - med[None]) < np.maximum(dev, 1e-30)[None])
        c2 = np.where(np.isfinite(c2), c2, c1)
    return c2, s0


def _prepare(arm, lam0, half, continuum, side, gap, noise, use_var_cube, bg, blue_gap=None, blue_side=None,
             red_gap=None, red_side=None, use_blue=True, use_red=True):
    """Cube slice of the line window with its per-channel variance and the continuum under it (shared by the
    line map and the moment maps).  Returns a dict, or None if no channel lies in the window."""
    w = arm.wave
    dl = float(np.median(np.diff(w)))
    sel = (w >= lam0 - half) & (w <= lam0 + half)
    if sel.sum() < 1:
        return None
    ny, nx = arm.flux.shape[1:]
    i0, i1 = np.flatnonzero(sel)[[0, -1]]
    cube = np.asarray(arm.flux[i0:i1 + 1], float)
    if bg is not None:
        cube = cube - np.asarray(bg, float)[i0:i1 + 1, None, None]
    lam_l = w[i0:i1 + 1]
    if use_var_cube and arm.var is not None:
        var_ch = np.asarray(arm.var[i0:i1 + 1], float)
    else:
        sig = np.asarray(noise, float)[i0:i1 + 1] if noise is not None else np.full(lam_l.size, np.nan)
        var_ch = np.broadcast_to((sig ** 2)[:, None, None], cube.shape)
    notes: List[str] = []
    windows = {"line": (float(lam_l[0]), float(lam_l[-1]))}
    cont_c = np.zeros_like(cube)
    cvar = np.zeros((ny, nx))
    if continuum == "sidebands":
        bgp = side if blue_side is None else blue_side
        rgp = side if red_side is None else red_side
        bgap = gap if blue_gap is None else blue_gap
        rgap = gap if red_gap is None else red_gap
        blue = _side_stats(arm, lam0 - half - bgap - bgp, lam0 - half - bgap, dl, bg, noise, use_var_cube) if use_blue else None
        red = _side_stats(arm, lam0 + half + rgap, lam0 + half + rgap + rgp, dl, bg, noise, use_var_cube) if use_red else None
        if blue:
            windows["blue"] = blue[3]
        if red:
            windows["red"] = red[3]
        if blue and red:
            t = (lam_l - blue[0]) / (red[0] - blue[0])
            cont_c = blue[1][None] * (1 - t)[:, None, None] + red[1][None] * t[:, None, None]
            t_ = np.clip(t, -1, 2)
            cvar = np.mean((1 - t_) ** 2) * blue[2] + np.mean(t_ ** 2) * red[2]
        elif blue or red:
            one = blue or red
            cont_c = np.broadcast_to(one[1][None], cube.shape)
            cvar = one[2]
            why = "switched off" if not (use_blue and use_red) else "outside the data"
            notes.append(f"only one continuum window is used ({why}): flat continuum from the {'blue' if blue else 'red'} side")
        else:
            notes.append("no continuum window available: NO continuum subtracted")
    elif continuum == "fit":
        if lam_l.size < 12:
            notes.append("window has fewer than 12 channels: the outer-10 % continuum fit needs a wider window; no continuum subtracted")
        else:
            cont_c, s0 = _fit_continuum_cube(cube, lam_l)
            with np.errstate(all="ignore"):
                cvar = np.nanmean(var_ch, axis=0) / np.maximum(s0, 1)
            windows["fit"] = (float(lam_l[0]), float(lam_l[-1]))
            notes.append("continuum = straight line fitted to the outer 10 % of the window at each end, "
                         "re-fitted to channels within 1 sigma (QFitsView velmap script, with a robust sigma); its error is approximate")
    elif continuum != "none":
        raise ValueError(f"continuum must be one of {CONTINUUM_MODES}")
    return dict(cube=cube, lam=lam_l, var_ch=var_ch, cont=cont_c, cvar=np.asarray(cvar, float), windows=windows,
                notes=notes, dl=dl)


def _line_sum(p, valid):
    """(line sum x dlam, its variance, mean continuum level) from a prepared window."""
    import warnings
    cube, lam_l, dl = p["cube"], p["lam"], p["dl"]
    resid = cube - p["cont"]
    ok = np.isfinite(resid)
    nok = ok.sum(axis=0)
    line = np.where(nok >= max(1, int(0.5 * lam_l.size)), np.nansum(np.where(ok, resid, 0.0), axis=0) * dl, np.nan)
    # channels that were NaN are missing from the sum: rescale to the full window so maps stay comparable
    line = line * np.where(nok > 0, lam_l.size / np.maximum(nok, 1), np.nan)
    with np.errstate(all="ignore"):
        v = np.nansum(np.where(ok, p["var_ch"], 0.0), axis=0) * dl ** 2 + (lam_l.size * dl) ** 2 * p["cvar"]
    v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN columns outside the footprint
        c_lvl = np.nanmean(p["cont"], axis=0)
    return np.where(valid, line, np.nan), np.where(valid, v, np.nan), np.where(valid, c_lvl, np.nan)


def narrowband_map(arm, lam0: float, half: float, side: float = 15.0, gap: float = 3.0,
                   continuum: str = "sidebands", noise: Optional[np.ndarray] = None,
                   use_var_cube: bool = False, bg: Optional[np.ndarray] = None, *,
                   blue_gap: Optional[float] = None, blue_side: Optional[float] = None,
                   red_gap: Optional[float] = None, red_side: Optional[float] = None,
                   use_blue: bool = True, use_red: bool = True, mean: bool = False) -> LineMap:
    """Continuum-subtracted narrow-band image of ``arm`` around ``lam0`` (observed air Angstrom).

    Continuum windows (``continuum='sidebands'``): the blue one spans ``[lam0-half-blue_gap-blue_side,
    lam0-half-blue_gap]``, the red one ``[lam0+half+red_gap, lam0+half+red_gap+red_side]``; each defaults to
    ``gap`` / ``side`` and can be switched off (``use_blue`` / ``use_red``: a one-sided flat continuum).
    ``continuum='fit'`` is the QFitsView-script variant (see :func:`_fit_continuum_cube`) and ``'none'`` subtracts
    nothing.  ``mean=True`` returns the mean flux over the line window (QFitsView's units) instead of the sum x dlam.
    ``noise``: per-channel 1-sigma per spaxel (e.g. ``SkyModel.noise``); ``use_var_cube``: use ``arm.var``;
    ``bg``: per-channel background spectrum subtracted first."""
    ny, nx = arm.flux.shape[1:]
    nan = np.full((ny, nx), np.nan)
    p = _prepare(arm, lam0, half, continuum, side, gap, noise, use_var_cube, bg, blue_gap, blue_side, red_gap, red_side,
                 use_blue, use_red)
    if p is None:
        return LineMap(arm.name, lam0, half, nan, nan, nan, 0, notes=["no channels in the line window"])
    line, v, c_lvl = _line_sum(p, arm.valid)
    units = "flux x A"
    if mean:
        width = p["lam"].size * p["dl"]
        line, v, units = line / width, v / width ** 2, "mean flux"
    return LineMap(arm.name, float(lam0), float(half), line, c_lvl, v, int(p["lam"].size), p["windows"], p["notes"], units)


@dataclass
class MomentMaps:
    """Moment maps of one line (see :func:`moment_maps`)."""
    arm: str
    lam0: float                     # reference wavelength: velocities are relative to it
    half: float
    m0: np.ndarray                  # flux x A, unclipped continuum-subtracted sum (= the line map)
    m0_err: np.ndarray
    snr: np.ndarray                 # m0 / m0_err
    m1: np.ndarray                  # flux-weighted mean wavelength [A]
    v: np.ndarray                   # velocity relative to lam0 [km/s]
    v_err: np.ndarray
    sigma_kms: np.ndarray           # line dispersion corrected for the instrument (NaN if unresolved)
    sigma_raw_kms: np.ndarray       # uncorrected
    sigma_err: np.ndarray
    detected: np.ndarray            # bool: snr >= snr_min
    windows: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    inst_sigma_kms: float = float("nan")
    snr_min: float = 3.0


def moment_maps(arm, lam0: float, half: float, side: float = 15.0, gap: float = 3.0, continuum: str = "sidebands",
                noise: Optional[np.ndarray] = None, use_var_cube: bool = False, bg: Optional[np.ndarray] = None,
                clip_sigma: float = 1.0, snr_min: float = 3.0, fwhm_A: Optional[float] = None,
                **window_kw) -> MomentMaps:
    """Flux, velocity and dispersion maps of one line (moments 0, 1, 2) from the cube.

    After the continuum is subtracted (same windows and options as :func:`narrowband_map`), channels whose value is
    not above ``clip_sigma`` times the channel noise are set to zero (QFitsView's ``velmap`` script clips at 1 sigma
    of the window scatter; here the known noise is used, which does not grow with the line itself).  Then, per
    spaxel and over the remaining positive channels ``y_i`` at wavelengths ``lam_i``::

        M0 = unclipped sum of the continuum-subtracted flux x dlam          (unbiased flux)
        M1 = sum(y lam) / sum(y)                      v = c (M1 - lam0) / lam0
        M2 = sqrt( sum(y (lam - M1)^2) / sum(y) )     sigma = c M2 / lam0, minus the instrumental sigma in quadrature

    Errors are first-order propagation of the channel variances with the clipping treated as fixed.  Spaxels with
    M0 S/N < ``snr_min`` are blanked in the velocity and dispersion maps.  Caveats: the clipping biases M2 low and
    M1 toward the line centre at low S/N (trust dispersions at S/N >~ 5-10); neighbouring spaxels are correlated, so
    the errors per spaxel are right but not for sums; a blend or neighbouring line inside the window corrupts M1/M2;
    the dispersion of an unresolved line is NaN (below the instrumental width)."""
    from .wavelength import C_KMS
    ny, nx = arm.flux.shape[1:]
    nan = np.full((ny, nx), np.nan)
    p = _prepare(arm, lam0, half, continuum, side, gap, noise, use_var_cube, bg, **window_kw)
    fw = float(fwhm_A) if fwhm_A else float(arm.fwhm_A)
    inst = float(C_KMS * fw / 2.3548200450309493 / lam0)
    if p is None:
        return MomentMaps(arm.name, lam0, half, nan, nan, nan, nan, nan, nan, nan, nan, nan, np.zeros((ny, nx), bool),
                          notes=["no channels in the line window"], inst_sigma_kms=inst, snr_min=snr_min)
    m0, m0v, _ = _line_sum(p, arm.valid)
    lam = p["lam"][:, None, None]
    var = np.asarray(p["var_ch"], float)
    y = p["cube"] - p["cont"]
    sig = np.sqrt(var)
    with np.errstate(all="ignore"):
        keep = np.isfinite(y) & (y > clip_sigma * sig) if np.isfinite(sig).any() else np.isfinite(y) & (y > 0)
        yy = np.where(keep, y, 0.0)
        s = yy.sum(0)
        m1 = (yy * lam).sum(0) / s
        d = lam - m1[None]
        m2sq = (yy * d ** 2).sum(0) / s
        vv = np.where(keep, var, 0.0)
        var_m1 = (vv * d ** 2).sum(0) / s ** 2
        var_m2sq = (vv * (d ** 2 - m2sq[None]) ** 2).sum(0) / s ** 2
        m2 = np.sqrt(np.where(m2sq > 0, m2sq, np.nan))
        m2_err = np.sqrt(var_m2sq) / (2 * m2)
        snr = m0 / np.sqrt(m0v)
        det = np.isfinite(snr) & (snr >= snr_min) & (s > 0) & arm.valid
        v_kms = C_KMS * (m1 - lam0) / lam0
        v_err = C_KMS * np.sqrt(var_m1) / lam0
        raw = C_KMS * m2 / lam0
        raw_err = C_KMS * m2_err / lam0
        corr = np.sqrt(np.where(raw ** 2 > inst ** 2, raw ** 2 - inst ** 2, np.nan))
        corr_err = raw * raw_err / corr
    blank = lambda a: np.where(det, a, np.nan)
    notes = list(p["notes"])
    n_det = int(det.sum())
    if n_det == 0:
        notes.append(f"no spaxel reaches M0 S/N >= {snr_min:g}: velocity and dispersion maps are empty")
    return MomentMaps(arm.name, float(lam0), float(half), m0, np.sqrt(m0v), snr, blank(m1), blank(v_kms), blank(v_err),
                      blank(corr), blank(raw), blank(corr_err), det, p["windows"], notes, inst, float(snr_min))


def aperture_velocity(mm: MomentMaps, mask: np.ndarray, min_pix: int = 3) -> Optional[dict]:
    """Inverse-variance mean velocity [km/s] of the detected spaxels inside an aperture mask, its error (spaxels
    treated as independent: optimistic), the rms scatter between spaxels (a velocity gradient shows up here) and
    the number of spaxels.  None if fewer than ``min_pix`` spaxels qualify."""
    sel = (mask > 0.01) & mm.detected & np.isfinite(mm.v) & np.isfinite(mm.v_err) & (mm.v_err > 0)
    if sel.sum() < min_pix:
        return None
    v, e = mm.v[sel], mm.v_err[sel]
    w = 1.0 / e ** 2
    mean = float(np.sum(w * v) / np.sum(w))
    return dict(v=mean, v_err=float(np.sqrt(1.0 / np.sum(w))), rms=float(np.std(v)), n=int(sel.sum()))


def normalise(img: np.ndarray, mode: str = "none", snr: Optional[np.ndarray] = None,
              units: str = "flux x A") -> Tuple[np.ndarray, str]:
    """Scale a line map for display / comparison: returns (image, colour-bar label)."""
    if mode == "S/N" and snr is not None:
        return snr, "S/N per spaxel"
    f = img[np.isfinite(img)]
    if f.size == 0 or mode == "none":
        return img, units
    if mode == "peak = 1":
        p = float(np.nanmax(f))
        return (img / p if p > 0 else img), "line flux / peak"
    if mode == "unit sum":
        s = float(np.sum(f[f > 0]))
        return (img / s if s > 0 else img), "fraction of positive line flux"
    raise ValueError(f"unknown normalisation {mode!r}")


def weight_image(maps: Sequence[LineMap], signs: Sequence[float], smooth: float = 1.0) -> np.ndarray:
    """Spatial extraction weights from line S/N maps: sum over lines of ``max(sign * S/N, 0)``, smoothed.

    ``sign`` is +1 for an emission line and -1 for an absorption line.  Returns a non-negative image
    (zeros where nothing is detected)."""
    acc = None
    for m, s in zip(maps, signs):
        snr = np.nan_to_num(m.snr * s, nan=0.0, posinf=0.0, neginf=0.0)
        snr = np.clip(snr, 0.0, None)
        acc = snr if acc is None else acc + snr
    if acc is None:
        raise ValueError("no line maps given")
    if smooth > 0:
        acc = gaussian_filter(acc, smooth)
    return acc


def coherence(a: np.ndarray, b: np.ndarray, mask: np.ndarray, min_pix: int = 6) -> float:
    """Pearson correlation of two line maps over the spaxels where ``mask > 0.01``; NaN if too few."""
    sel = (mask > 0.01) & np.isfinite(a) & np.isfinite(b)
    if sel.sum() < min_pix:
        return float("nan")
    x, y = a[sel], b[sel]
    if np.std(x) <= 0 or np.std(y) <= 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def aperture_snr(m: LineMap, mask: np.ndarray) -> float:
    """S/N of the line flux summed over the aperture (spaxels treated as independent: optimistic)."""
    sel = (mask > 0.01) & np.isfinite(m.line) & np.isfinite(m.var)
    if not sel.any():
        return float("nan")
    wgt = mask[sel]
    return float(np.sum(wgt * m.line[sel]) / np.sqrt(np.sum(wgt ** 2 * m.var[sel])))


def save_fits(m: LineMap, path: str, wcs=None, line: str = "", z: Optional[float] = None) -> str:
    """Write a line map to FITS: primary = continuum-subtracted flux x A, extensions VAR, SNR, CONT.
    The arm's 2-D celestial WCS is copied when given."""
    from astropy.io import fits
    hdr = fits.Header()
    if wcs is not None:
        try:
            hdr.update(wcs.to_header())
        except Exception:
            pass
    for k, v, c in (("LAM0", m.lam0, "line centre, observed air A"), ("HALFW", m.half, "line half-window [A]"),
                    ("NCHAN", m.n_line, "channels summed"), ("ARM", m.arm, "cube arm"),
                    ("BUNIT", "flux*A", "flux units of the cube times Angstrom")):
        hdr[k] = (v, c)
    for nm, w in m.windows.items():
        hdr[f"WIN_{nm[:4].upper()}"] = (f"{w[0]:.2f}-{w[1]:.2f}", f"{nm} window [A]")
    if line:
        hdr["LINE"] = (line, "catalogue line")
    if z is not None:
        hdr["REDSHIFT"] = (float(z), "redshift used to place the line")
    hdul = fits.HDUList([fits.PrimaryHDU(m.line.astype(np.float32), hdr)])
    for nm, arr in (("VAR", m.var), ("SNR", m.snr), ("CONT", m.cont)):
        hdul.append(fits.ImageHDU(arr.astype(np.float32), hdr, name=nm))
    hdul.writeto(path, overwrite=True)
    return path


def save_moments_fits(mm: MomentMaps, path: str, wcs=None, line: str = "", z: Optional[float] = None) -> str:
    """Write moment maps to FITS: extensions M0 (flux x A), M0ERR, SNR, M1 (A), VEL (km/s), VELERR, SIGMA (km/s,
    instrument removed), SIGRAW, SIGERR.  Velocity and dispersion are blank where M0 S/N < SNRMIN."""
    from astropy.io import fits
    hdr = fits.Header()
    if wcs is not None:
        try:
            hdr.update(wcs.to_header())
        except Exception:
            pass
    for k, v, c in (("LAM0", mm.lam0, "velocity zero point, obs air A"),
                    ("HALFW", mm.half, "line half-window [A]"), ("ARM", mm.arm, "cube arm"),
                    ("SNRMIN", mm.snr_min, "S/N threshold for VEL/SIGMA maps"),
                    ("INSTSIG", mm.inst_sigma_kms, "instrumental sigma removed [km/s]")):
        hdr[k] = (v, c)
    if line:
        hdr["LINE"] = (line, "catalogue line")
    if z is not None:
        hdr["REDSHIFT"] = (float(z), "redshift used to place the line")
    hdul = fits.HDUList([fits.PrimaryHDU(header=hdr)])
    for nm, arr in (("M0", mm.m0), ("M0ERR", mm.m0_err), ("SNR", mm.snr), ("M1", mm.m1), ("VEL", mm.v),
                    ("VELERR", mm.v_err), ("SIGMA", mm.sigma_kms), ("SIGRAW", mm.sigma_raw_kms), ("SIGERR", mm.sigma_err)):
        hdul.append(fits.ImageHDU(np.asarray(arr, np.float32), hdr, name=nm))
    hdul.writeto(path, overwrite=True)
    return path
