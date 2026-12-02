"""Differential atmospheric refraction (DAR) check.

Why: refraction moves a source along the parallactic direction by an amount that depends on wavelength
(~1" between 3500 and 6500 A at airmass 1.5).  The Keck DRP can resample the cube to undo this, but not all
products ('*_icube') are corrected.  An uncorrected cube makes a fixed aperture see a different part of the
source at each wavelength -- a continuum slope and, for extended sources, wavelength-dependent aperture losses
and lens-light contamination -- which a multiplicative polynomial partly hides and partly turns into biased
template weights.

Two independent tests, neither relying on a header keyword name:
  * header: scan keys/HISTORY/COMMENT for a DAR statement; compute the expected shift from AIRMASS.
  * data: centroid of the brightest compact source in wavelength bins; a linear drift larger than the
    tolerance means the cube is not DAR-corrected (or the correction is wrong).
"""
from __future__ import annotations

from typing import Dict, Optional

import warnings

import numpy as np

# Edlen/Owens refractivity at Maunakea summit conditions (~4150 m, ~610 mbar, ~0 C), in air
_P_MBAR, _T_C = 610.0, 0.0


def refractivity(wave_A: np.ndarray) -> np.ndarray:
    """(n-1) of air at the summit, from the standard-air dispersion formula scaled to P, T."""
    s2 = (1e4 / np.asarray(wave_A, float)) ** 2
    n15 = 1e-8 * (8342.13 + 2406030.0 / (130.0 - s2) + 15997.0 / (38.9 - s2))      # 15 C, 760 mmHg
    p_mmhg = _P_MBAR * 0.750062
    return n15 * (p_mmhg / 760.0) * (288.15 / (273.15 + _T_C))


def expected_dar_arcsec(header, wave_A: np.ndarray) -> Optional[np.ndarray]:
    """Refraction offset [arcsec] relative to the mid wavelength, along the parallactic direction."""
    try:
        am = float(header.get("AIRMASS"))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(am) or am < 1.0:
        return None
    tanz = np.sqrt(max(am * am - 1.0, 0.0)) / am            # plane-parallel: tan z = sqrt(sec^2 - 1)
    r = refractivity(wave_A) * tanz * 206265.0
    return r - np.interp(0.5 * (wave_A.min() + wave_A.max()), wave_A, r)


def header_dar_statement(header) -> Optional[str]:
    """What the Keck DRP recorded about DAR: ``DARCOR`` (True/False) with ``DARANG``/``DAREFWL`` when present, else a
    'CorrectDar' entry in the HISTORY, else None.  (Only exact keys: ``DARKSUB`` is the dark subtraction.)"""
    if "DARCOR" in header:
        extra = "".join(f", {k}={header[k]!r}" for k in ("DARANG", "DAREFWL", "DARORD") if k in header)
        return f"DARCOR = {header['DARCOR']!r}{extra}"
    try:
        for line in header.get("HISTORY", []):
            if "correctdar" in str(line).lower():
                return f"HISTORY: {str(line).strip()}"
    except Exception:
        pass
    return None


def header_says_corrected(header) -> Optional[bool]:
    """True/False from DARCOR (or a CorrectDar HISTORY entry); None if the header says nothing."""
    if "DARCOR" in header:
        v = header["DARCOR"]
        return bool(v) if not isinstance(v, str) else v.strip().upper() in ("T", "TRUE", "1", "YES")
    return True if header_dar_statement(header) else None


def measure_drift(flux: np.ndarray, wave_A: np.ndarray, valid: np.ndarray, nbin: int = 8,
                  half: int = 4) -> Optional[Dict]:
    """Centroid [pix] of the brightest compact source versus wavelength (x, y), fitted with a straight line."""
    nw, ny, nx = flux.shape
    edges = np.linspace(0, nw, nbin + 1).astype(int)
    img_all = np.nanmedian(flux, axis=0)
    img_all = np.where(valid & np.isfinite(img_all), img_all, np.nan)
    if not np.isfinite(img_all).any():
        return None
    y0, x0 = np.unravel_index(np.nanargmax(img_all), img_all.shape)
    ys, xs = np.mgrid[max(0, y0 - half):min(ny, y0 + half + 1), max(0, x0 - half):min(nx, x0 + half + 1)]
    lam, cx, cy = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im = np.nanmedian(flux[a:b], axis=0)[ys, xs]
        bg = np.nanmedian(im)
        w = np.clip(im - bg, 0, None)
        w[~np.isfinite(w)] = 0
        if w.sum() <= 0 or np.nanmax(im) < 5 * (1.4826 * np.nanmedian(np.abs(im - bg)) + 1e-30):
            continue
        lam.append(float(np.mean(wave_A[a:b]))); cx.append(float((w * xs).sum() / w.sum())); cy.append(float((w * ys).sum() / w.sum()))
    if len(lam) < 4:
        return None
    lam = np.array(lam)
    px = np.polyfit(lam, cx, 1); py = np.polyfit(lam, cy, 1)
    span = lam.max() - lam.min()
    dx, dy = px[0] * span, py[0] * span
    return dict(dx_pix=float(dx), dy_pix=float(dy), total_pix=float(np.hypot(dx, dy)), span_A=float(span),
                peak=(int(y0), int(x0)), n_bins=len(lam))


def check_dar(arm, tol_pix: float = 0.5) -> list:
    """Provenance lines for ``arm`` (an ``Arm``); lines starting '[WARNING]' need attention."""
    out = []
    hs = header_dar_statement(arm.header)
    exp = expected_dar_arcsec(arm.header, arm.wave)
    exp_span = None if exp is None else float(exp.max() - exp.min())
    ps = float(arm.pixscale[1])
    out.append("DAR header: " + (hs if hs else "no DAR statement found")
               + ("" if exp_span is None else f"; expected refraction across this arm {exp_span:.2f} arcsec = {exp_span / ps:.2f} pix"
                  f" at AIRMASS={arm.header.get('AIRMASS')}"))
    try:
        m = measure_drift(arm.flux, arm.wave, arm.valid)
    except Exception as e:
        m = None
        out.append(f"DAR data test failed ({e})")
    if m is None:
        out.append("DAR data test: no bright compact source to centroid")
        return out
    msg = (f"DAR data test: centroid of the brightest source (spaxel y={m['peak'][0]}, x={m['peak'][1]}) moves "
           f"({m['dx_pix']:+.2f}, {m['dy_pix']:+.2f}) pix over {m['span_A']:.0f} A")
    claimed = header_says_corrected(arm.header)
    big = m["total_pix"] > tol_pix and (exp_span is None or m["total_pix"] > 0.5 * exp_span / ps)
    if big and claimed is False:
        out.append("[WARNING] " + msg + f" (> {tol_pix:g} pix) and the header says the cube is NOT DAR-corrected: fixed apertures "
                   "sample different parts of the source at different wavelengths; use a DAR-corrected product or "
                   "wavelength-dependent aperture centres.")
    elif big and claimed:
        out.append("[note] " + msg + f" (> {tol_pix:g} pix) although the header says the cube is DAR-corrected (DARCOR): either a "
                   "residual of the correction or, more likely for a lens, a real colour gradient (a red deflector beside blue arcs "
                   "shifts the centroid with wavelength); this test cannot tell which -- check with a field star if the aperture "
                   "is small")
    elif big:
        out.append("[WARNING] " + msg + f" (> {tol_pix:g} pix); the header does not say whether DAR was corrected.")
    else:
        out.append(msg + " -- consistent with a DAR-corrected cube")
    return out
