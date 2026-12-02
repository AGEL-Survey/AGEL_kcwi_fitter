"""Wavelength zero-point check from night-sky lines.

Why: the redshift is only as good as the wavelength axis.  The Keck DRP may or may not have applied its
heliocentric correction (header ``VCORR``), the two arms can have been reduced separately, and a sign or
convention slip is worth ~ +-30 km/s (dz ~ 1e-4) -- as large as the formal error on a bright deflector.
Sky lines sit at fixed *observatory-frame* wavelengths, so where they land in each cube tells you which
velocity correction (if any) is baked into its wavelength axis, and whether the two arms agree.

Method: the residual sky lines show up as a spike in the spaxel-to-spaxel scatter (sky-subtracted cubes) and as
emission in the median spectrum (un-subtracted ones).  We build the robust scatter profile around each
catalogue line, fit a Gaussian + linear baseline, and keep only clean detections.  Only isolated lines with
secure wavelengths are used (the O I lines and the Hg street-lamp lines); the OH bands are blended doublets at
KCRM resolution and are deliberately left out.

Sign convention: ``offset_kms`` = c (observed - catalogue)/catalogue, in the AIR frame.  A cube whose wavelengths
were scaled by (1 + v/c) shows sky lines at offset +v.  It is the velocity you must ADD to the wavelengths
(``manual_vcorr_kms``) with the opposite sign to bring the sky lines back to their observatory-frame positions.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import curve_fit

C_KMS = 299792.458

# (air wavelength [A], name).  Wavelengths: NIST / Osterbrock et al. (1996) / Hanuschik (2003).
SKY_LINES = [
    (3650.153, "Hg I"),
    (4046.563, "Hg I"),
    (4358.328, "Hg I"),
    (5460.735, "Hg I"),
    (5577.339, "[O I]"),
    (6300.304, "[O I]"),
    (6363.776, "[O I]"),
]

SYSTEMATIC_FLOOR_KMS = 5.0     # centroid/pixel-phase systematics, so one line never claims better than this
MIN_SNR = 6.0
MAX_CENTROID_ERR_A = 0.5
HALF_WINDOW_A = 12.0
MATCH_TOL_A = 4.0


def _gauss(x, a, c, s, b, m):
    return a * np.exp(-0.5 * ((x - c) / s) ** 2) + b + m * (x - c)


def scatter_profile(flux: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Robust spaxel-to-spaxel scatter (1.4826 MAD) at the selected channels; exact zeros count as missing."""
    f = np.asarray(flux[sel], dtype=np.float64).reshape(int(np.sum(sel)), -1)
    f[f == 0] = np.nan
    f[~np.isfinite(f)] = np.nan
    ok = np.isfinite(f).sum(axis=1) >= 20
    med = np.nanmedian(f, axis=1)
    mad = 1.4826 * np.nanmedian(np.abs(f - med[:, None]), axis=1)
    mad[~ok] = np.nan
    return mad


def measure_sky_zero_point(wave_air: np.ndarray, flux: np.ndarray, lines=None) -> Dict:
    """Fit the catalogue sky lines in an (nw, ny, nx) cube whose wavelength axis (AIR) is ``wave_air``.

    Returns ``{"lines": [...], "offset_kms", "err_kms", "n", "scatter_kms"}`` (offset is None if no line passed)."""
    lines = SKY_LINES if lines is None else lines
    wave_air = np.asarray(wave_air, float)
    out: List[dict] = []
    for lam, name in lines:
        rec = {"lam": lam, "name": name, "used": False, "why": ""}
        out.append(rec)
        sel = (wave_air > lam - HALF_WINDOW_A) & (wave_air < lam + HALF_WINDOW_A)
        if sel.sum() < 12 or wave_air.min() > lam - HALF_WINDOW_A or wave_air.max() < lam + HALF_WINDOW_A:
            rec["why"] = "outside the cube's wavelength range"; continue
        x = wave_air[sel]
        y = scatter_profile(flux, sel)
        good = np.isfinite(y)
        if good.sum() < 12:
            rec["why"] = "no data"; continue
        x, y = x[good], y[good]
        edge = np.r_[y[:4], y[-4:]]
        base = float(np.median(edge)); noise = float(1.4826 * np.median(np.abs(edge - base))) or float(np.std(edge)) or 1e-30
        amp0 = float(y.max() - base)
        rec["peak_snr"] = amp0 / noise
        if amp0 < MIN_SNR * noise:
            rec["why"] = f"no clear residual (peak {amp0 / noise:.1f} sigma)"; continue
        try:
            p, cv = curve_fit(_gauss, x, y, p0=[amp0, x[np.argmax(y)], 1.6, base, 0.0], maxfev=8000)
            err = float(np.sqrt(cv[1, 1]))
        except Exception:
            rec["why"] = "fit failed"; continue
        sig = abs(float(p[2]))
        if not np.isfinite(err) or err > MAX_CENTROID_ERR_A:
            rec["why"] = f"centroid error {err:.2f} A too large"; continue
        if abs(p[1] - lam) > MATCH_TOL_A or not (0.5 < sig < 5.0) or p[0] <= 0:
            rec["why"] = f"implausible fit (centre {p[1]:.2f}, sigma {sig:.2f} A)"; continue
        v = C_KMS * (p[1] - lam) / lam
        rec.update(used=True, centre=float(p[1]), centre_err=err, sigma_A=sig, offset_kms=float(v),
                   err_kms=float(max(C_KMS * err / lam, SYSTEMATIC_FLOOR_KMS)), why="")
    use = [r for r in out if r["used"]]
    res = {"lines": out, "offset_kms": None, "err_kms": None, "n": len(use), "scatter_kms": None}
    if use:
        v = np.array([r["offset_kms"] for r in use]); e = np.array([r["err_kms"] for r in use])
        w = 1.0 / e ** 2
        mean = float(np.sum(w * v) / np.sum(w)); err = float(np.sqrt(1.0 / np.sum(w)))
        if len(use) > 1:
            scat = float(np.std(v, ddof=1))
            # lines that disagree more than their errors imply: inflate by the observed scatter
            err = float(max(err, scat / np.sqrt(len(use))))
            res["scatter_kms"] = scat
        res.update(offset_kms=mean, err_kms=err)
    return res


def expected_helio_kms(header) -> Optional[float]:
    """Heliocentric velocity correction for the pointing and date in a KCWI header (km/s; the value to ADD to an
    observed radial velocity), computed with astropy for Keck.  None if the header lacks what is needed."""
    try:
        import astropy.units as u
        from astropy.coordinates import EarthLocation, SkyCoord
        from astropy.time import Time
        ra, dec = header.get("RA"), header.get("DEC")
        date = str(header.get("DATE-OBS", "")).strip()
        if not ra or not dec or not date:
            return None
        t = Time(date if "T" in date else date + "T08:00:00")      # mid-night UT when only a date is given
        c = SkyCoord(ra, dec, unit=(u.hourangle, u.deg)) if ":" in str(ra) else SkyCoord(float(ra), float(dec), unit="deg")
        v = c.radial_velocity_correction("heliocentric", obstime=t, location=EarthLocation.of_site("keck"))
        return float(v.to(u.km / u.s).value)
    except Exception:
        return None


def describe(name: str, zp: Dict, header_vcorr: Optional[float], applied_kms: float) -> List[str]:
    """Human-readable lines for the arm's provenance log."""
    used = [r for r in zp["lines"] if r["used"]]
    if not used:
        return [f"sky-line zero point: no usable sky line in the {name} cube (checked "
                + ", ".join(f"{r['name']} {r['lam']:.1f}" for r in zp["lines"] if not r["why"].startswith("outside")) + ")"]
    L = [f"sky-line zero point: {zp['offset_kms']:+.1f} +- {zp['err_kms']:.1f} km/s from {len(used)} line(s) "
         + "; ".join(f"{r['name']} {r['lam']:.1f}: {r['offset_kms']:+.0f}" for r in used)
         + "  (wavelengths as read from the file, before any correction)"]
    if header_vcorr is not None:
        L.append(f"    (header VCORR is {header_vcorr:+.1f} km/s; a cube that really carries it would show its sky lines "
                 f"shifted by about that amount)")
    return L


def compare_arms(zp_blue: Dict, zp_red: Dict, applied_blue: float = 0.0, applied_red: float = 0.0) -> Dict:
    """Residual blue - red velocity offset AFTER any correction the pipeline applied.  Positive = blue wavelengths
    are too red relative to the red cube, so blue-arm redshifts come out too high by (1+z) * delta / c."""
    if zp_blue.get("offset_kms") is None or zp_red.get("offset_kms") is None:
        return {"delta_kms": None}
    d = (zp_blue["offset_kms"] + applied_blue) - (zp_red["offset_kms"] + applied_red)
    e = float(np.hypot(zp_blue["err_kms"], zp_red["err_kms"]))
    return {"delta_kms": float(d), "err_kms": e, "nsigma": float(abs(d) / e) if e > 0 else float("inf")}
