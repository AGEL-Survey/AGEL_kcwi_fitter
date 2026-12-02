"""Measure the seeing (PSF FWHM) from the data itself.

Compact, high-S/N peaks in the white-light image (field stars, point-like lensed images, or apertures the user
marked ``profile='psf'``) are fitted with a circular 2-D Gaussian plus a constant background. Anything extended
(a galaxy, an arc) can only make the fitted width *larger* than the PSF, so the smallest FWHM among the clean
fits is the best estimate, and the spread of the others is reported as a sanity check.

Nothing here can tell a star from a compact galaxy or an arc clump, so the full candidate list is kept (each fit
with its position, FWHM, S/N and why it was accepted or rejected) for ``plotting.fig_seeing``, and the user can
name the PSF stars outright (``stars=``), which skips the automatic peak search.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

FWHM2SIG = 1.0 / 2.3548200450309493


@dataclass
class SeeingFit:
    x: float
    y: float
    fwhm_arcsec: float
    snr: float
    accepted: bool
    why: str = ""
    origin: str = "peak"       # 'peak' (found automatically) | 'aperture' (profile 'psf') | 'user' (seeing_stars)
    used: bool = False         # this fit sets the reported FWHM


@dataclass
class SeeingMeasurement:
    fwhm_arcsec: Optional[float]
    fits: List[SeeingFit] = field(default_factory=list)
    message: str = ""
    user_stars: bool = False    # the candidates were named by the user and combined by their median


def _gauss(p, x, y):
    a, x0, y0, s, c = p
    return a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s * s)) + c


def fit_peak(img: np.ndarray, valid: np.ndarray, x: float, y: float, pixscale: float, noise: float,
             half: int = 7, min_snr: float = 15.0) -> SeeingFit:
    from scipy.optimize import least_squares
    ny, nx = img.shape
    xi, yi = int(round(x)), int(round(y))
    if xi - half < 0 or yi - half < 0 or xi + half >= nx or yi + half >= ny:
        return SeeingFit(x, y, np.nan, 0.0, False, "too close to the edge of the field")
    sl = (slice(yi - half, yi + half + 1), slice(xi - half, xi + half + 1))
    cut, ok = img[sl], valid[sl] & np.isfinite(img[sl])
    if ok.mean() < 0.9:
        return SeeingFit(x, y, np.nan, 0.0, False, "cutout touches invalid spaxels")
    yy, xx = np.mgrid[sl]
    c0 = float(np.nanmedian(cut[ok]))
    p0 = [float(cut[half, half] - c0), float(xi), float(yi), 1.3, c0]
    lo = [0.0, xi - 2, yi - 2, 0.5 / pixscale * FWHM2SIG, -np.inf]
    hi = [np.inf, xi + 2, yi + 2, 6.0, np.inf]
    try:
        r = least_squares(lambda p: ((_gauss(p, xx, yy) - cut) / noise)[ok], p0, bounds=(lo, hi))
    except Exception as e:                                    # pragma: no cover
        return SeeingFit(x, y, np.nan, 0.0, False, f"fit failed ({type(e).__name__})")
    a, x0, y0, s, c = r.x
    fwhm = s / FWHM2SIG * pixscale
    snr = a / noise
    resid = np.sqrt(np.mean((_gauss(r.x, xx, yy) - cut)[ok] ** 2)) / max(a, 1e-30)
    if snr < min_snr:
        return SeeingFit(x0, y0, fwhm, snr, False, f"peak S/N {snr:.0f} < {min_snr:.0f}")
    if s <= lo[3] * 1.02 or s >= hi[3] * 0.98:
        return SeeingFit(x0, y0, fwhm, snr, False, "width hit the fit bound")
    if resid > 0.15:
        return SeeingFit(x0, y0, fwhm, snr, False, f"not Gaussian-like (rms residual {100 * resid:.0f}% of peak): extended")
    return SeeingFit(x0, y0, fwhm, snr, True)


def measure_seeing(img: np.ndarray, valid: np.ndarray, pixscale: float, noise: Optional[float] = None,
                   extra_centers: Sequence[Tuple[float, float]] = (), max_peaks: int = 12,
                   stars: Optional[Sequence[Tuple[float, float]]] = None) -> SeeingMeasurement:
    """Seeing FWHM [arcsec] from the compact sources in a white-light image. ``extra_centers`` (x, y) are
    tried first (e.g. apertures the user marked as point sources).

    ``stars`` (x, y), if given, are the ONLY candidates: no peak search is made, and since the user vouches for
    them the median of the clean fits is used (the minimum is only a bound when the sources may be extended).
    A star still has to pass the S/N, edge and Gaussian-shape checks; one that fails is listed with the reason."""
    from .apertures import detect_peaks
    if noise is None or not np.isfinite(noise) or noise <= 0:
        f = img[valid & np.isfinite(img)]
        noise = float(1.4826 * np.median(np.abs(f - np.median(f)))) or 1e-30
    user = stars is not None and len(stars) > 0
    if user:
        centers = [(float(x), float(y), "user") for x, y in stars]
    else:
        centers = [(float(x), float(y), "aperture") for x, y in extra_centers]
        centers += [(a.x, a.y, "peak") for a in detect_peaks(img, valid, noise, 5.0, max_peaks=max_peaks, smooth_sigma=1.0)]
    fits: List[SeeingFit] = []
    for x, y, origin in centers:
        if not user and any(np.hypot(x - o.x, y - o.y) < 3.0 for o in fits):
            continue
        f = fit_peak(img, valid, x, y, pixscale, noise)
        f.origin = origin
        fits.append(f)
    good = [f for f in fits if f.accepted]
    kind = "named star(s)" if user else "compact source(s)"
    if not good:
        return SeeingMeasurement(None, fits, f"no clean {kind} among {len(fits)} candidates "
                                             + ("(see the reasons in the log / Seeing tab)" if user else
                                                "(no star / point-like image bright enough)"), user)
    if user:
        best = float(np.median([f.fwhm_arcsec for f in good]))
        for f in good:
            f.used = True
        msg = (f"{len(good)} of {len(fits)} named star(s) clean; median FWHM {best:.2f}\" "
               f"({', '.join(f'{f.fwhm_arcsec:.2f}' for f in good)})")
        return SeeingMeasurement(best, fits, msg, True)
    best = min(f.fwhm_arcsec for f in good)
    for f in good:
        f.used = f.fwhm_arcsec == best
    msg = f"{len(good)} clean compact source(s) of {len(fits)} peaks; smallest FWHM {best:.2f}\""
    if len(good) > 1:
        msg += f" (others {', '.join(f'{f.fwhm_arcsec:.2f}' for f in good if f.fwhm_arcsec != best)}\")"
    return SeeingMeasurement(best, fits, msg)
