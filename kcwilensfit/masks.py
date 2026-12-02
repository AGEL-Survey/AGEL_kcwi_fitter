"""Wavelength masks (observed frame, AIR) assembled from physical classes of contaminants."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from . import constants as K
from .lines import LINES, LINES_BY_NAME, observed_wavelengths_air
from .schema import parse_windows
from .wavelength import C_KMS

Window = Tuple[float, float]

# Forbidden / nebular lines that stellar templates cannot reproduce (vacuum rest wavelengths).
FORBIDDEN_NEBULAR = ["[O II] 3727", "[Ne III] 3869", "[O III] 5007", "[N II] 6585", "[S II] 6718", "[O I] 6302"]
BALMER = ["H8 3890", "H-delta", "H-gamma", "H-beta", "H-alpha"]
# emission lines masked in ONE aperture's fit because another plane's source emits them
STRONG_EMISSION = ["Ly-alpha", "C IV 1549 (em)", "He II 1640", "O III] 1663", "C III] 1908",
                   "Mg II 2799 (em)", "[O II] 3727", "[Ne III] 3869", "H-delta", "H-gamma", "H-beta",
                   "[O III] 5007", "[O I] 6302", "H-alpha", "[N II] 6585", "[S II] 6718"]


def default_windows(cfg: dict) -> List[Window]:
    """Sky / telluric windows selected by the config's mask_* switches."""
    out: List[Window] = []
    for group in ("airglow", "oh_forest", "light_pollution", "telluric"):
        if cfg.get(f"mask_{group}", True):
            out += list(K.MASK_GROUPS[group])
    out += parse_windows(cfg.get("extra_mask_windows", ""))
    return out


def line_windows(names: Iterable[str], z: float, half_kms: float, wmin: float, wmax: float) -> List[Window]:
    """Observed-air windows ``+- half_kms`` around every component of the named lines at redshift z."""
    out: List[Window] = []
    for n in names:
        line = LINES_BY_NAME.get(n)
        if line is None:
            continue
        for lam in observed_wavelengths_air(line, z):
            h = lam * half_kms / C_KMS
            if lam + h >= wmin and lam - h <= wmax:
                out.append((float(lam - h), float(lam + h)))
    return out


def merge_windows(windows: Sequence[Window]) -> List[Window]:
    if not windows:
        return []
    w = sorted((min(a, b), max(a, b)) for a, b in windows)
    out = [list(w[0])]
    for lo, hi in w[1:]:
        if lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(x) for x in out]


def in_windows(wave: np.ndarray, windows: Sequence[Window]) -> np.ndarray:
    m = np.zeros(wave.shape, bool)
    for lo, hi in windows:
        m |= (wave >= lo) & (wave <= hi)
    return m


def sky_residual_windows(wave: np.ndarray, flux: np.ndarray, free: np.ndarray, nsigma: float = 5.0,
                         min_ratio: float = 1.25, pad: int = 1):
    """Data-driven mask of sky-subtraction residuals: channels where the spaxel-to-spaxel scatter of the SOURCE-FREE
    spaxels exceeds its running-median baseline by more than ``nsigma`` robust sigmas (and at least ``min_ratio``).

    Why: the OH Meinel bands (roughly 6800-9000 A) are hundreds of lines; none can be catalogued reliably here, and the DRP
    sky subtraction leaves residuals at every one of them, strongest in the red.  Using only the spaxels that contain no
    source keeps real galaxy structure (Ca H&K, Halpha, arcs) from being masked.  Returns (windows [air A], info)."""
    from scipy.ndimage import median_filter
    import warnings
    nw = wave.size
    cols = flux[:, free]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(cols, axis=1)
        prof = 1.4826 * np.nanmedian(np.abs(cols - med[:, None]), axis=1)
    ok = np.isfinite(prof) & (prof > 0)
    if ok.sum() < 50:
        return [], dict(n_windows=0, frac=0.0, note="too few usable channels")
    fill = np.where(ok, prof, np.nanmedian(prof[ok]))
    base = median_filter(fill, size=101, mode="nearest")
    ex = fill / base
    mad = 1.4826 * float(np.median(np.abs(ex[ok] - 1.0)))
    thr = max(min_ratio, 1.0 + nsigma * mad)
    bad = ok & (ex > thr)
    if pad:
        from scipy.ndimage import binary_dilation
        bad = binary_dilation(bad, iterations=int(pad))
    dl = float(np.median(np.diff(wave)))
    wins, i = [], 0
    while i < nw:
        if bad[i]:
            j = i
            while j + 1 < nw and bad[j + 1]:
                j += 1
            wins.append((float(wave[i] - 0.5 * dl), float(wave[j] + 0.5 * dl)))
            i = j + 1
        else:
            i += 1
    return merge_windows(wins), dict(n_windows=len(wins), frac=float(bad.mean()), threshold=float(thr), mad=float(mad))
