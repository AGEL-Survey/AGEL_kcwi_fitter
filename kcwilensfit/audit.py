"""Noise audit: does the pipeline's predicted error on an extracted spectrum match what the data do?

Three checks, all against source-free parts of the same cube (so they need no model of the noise):

1. **Correlation curve** -- Var[sum of N spaxels] / (N sigma_1^2) measured over the whole source-free field
   (empirical), compared with the curve the pipeline applies (``SkyModel.correlation_factor``).
2. **Empty-aperture test** -- every aperture's mask is slid to source-free positions of the field and
   extracted with the same code (uniform weights, background subtracted, correlation corrected).  The
   scatter of those spectra, per wavelength, is compared with the variance the pipeline predicts:
   ``var_ratio`` (about their mean; should be ~1) and ``mse_ratio`` (about zero, i.e. including any
   mean background offset; should also be ~1 because the offset is treated as an error).
3. **Background offset** -- median over wavelength of (mean empty-aperture flux) / (predicted sigma).

A ratio well above 1 means the error bars are too small; well below 1, too large.  With few trials
(large apertures in a small field) the ratios are noisy; the number of trials is reported.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.ndimage import shift as _shift

from . import noise as nz
from .extraction import extract_sum


def empty_aperture_test(arm, sky, mask: np.ndarray, field_ok: np.ndarray, min_trials: int = 10) -> dict:
    """Slide ``mask`` over the source-free field; compare the scatter of the extracted fluxes with the prediction."""
    ys, xs = np.nonzero(mask > 0.01)
    area = float(len(ys))
    h = int(max(np.ptp(ys), np.ptp(xs)) + 1)
    step = max(3, h // 2)
    ny, nx = mask.shape
    fl, pv = [], []
    for dy in range(-ny + 1, ny, step):
        for dx in range(-nx + 1, nx, step):
            m = _shift(mask, (dy, dx), order=1, mode="constant")
            sel = m > 0.01
            if sel.sum() < 0.9 * area or not field_ok[sel].all():
                continue
            a = extract_sum(arm, sky, m, None, True, True)
            fl.append(a.flux)
            pv.append(a.var)
    out = dict(n_trials=len(fl), npix=float(mask.sum()))
    if len(fl) < min_trials:
        out["note"] = f"only {len(fl)} source-free positions fit this aperture (need {min_trials})"
        return out
    fl, pv = np.array(fl), np.array(pv)
    pred = np.nanmedian(pv, axis=0)
    ok = np.isfinite(pred) & (pred > 0)
    emp_var = np.nanvar(fl, axis=0, ddof=1)
    mse = np.nanmean(fl ** 2, axis=0)
    out.update(var_ratio=float(np.nanmedian(emp_var[ok] / pred[ok])),
               mse_ratio=float(np.nanmedian(mse[ok] / pred[ok])),
               bias_sigma=float(np.nanmedian(np.nanmean(fl, axis=0)[ok] / np.sqrt(pred[ok]))))
    return out


def audit_noise(pipe) -> dict:
    """Run the audit on every arm / aperture of an extracted ``Pipeline``."""
    res: Dict[str, dict] = {}
    for name, arm in pipe.arms.items():
        sky = pipe.sky[name]
        ok = pipe.field_ok.get(name)
        if ok is None:
            ok = nz.source_free_mask(pipe.whitelight[name], arm.valid)
        entry = dict(source=sky.source, alpha=sky.alpha, curve_kind="empirical field curve" if sky.corr_n is not None
                     else "sky-box power law", n_source_free=int(ok.sum()))
        # (1) correlation curve: empirical vs the factor actually applied
        try:
            n_e, r_e = nz.measure_correlation_curve(arm, sky.bg, sky.noise, sky.source == "variance_cube", ok)
            entry["curve"] = [dict(N=float(n), empirical=float(r), applied=float(sky.correlation_factor(n) ** 2))
                              for n, r in zip(n_e, r_e)]
        except Exception as e:                                   # pragma: no cover - tiny fields
            entry["curve_error"] = str(e)
        if sky.bg_info is not None:
            entry["bg_error_inflation"] = float(np.sqrt(np.nanmedian(sky.bg_var) / np.nanmedian(sky.bg_stat_var)))
        # (2)+(3) empty-aperture test for every aperture
        aps = {}
        for ap in pipe.apertures:
            m = pipe.masks.get(name, {}).get(ap.id)
            if m is not None and ap.id in pipe.spectra and name in pipe.spectra[ap.id].arms:
                aps[ap.id] = empty_aperture_test(arm, sky, m, ok)
        entry["apertures"] = aps
        res[name] = entry
    return res


def format_audit(audit: dict) -> List[str]:
    L: List[str] = []
    for arm, e in audit.items():
        L.append(f"[{arm}] noise from {e['source']}; correlation model: {e['curve_kind']} (alpha={e['alpha']:.2f}); "
                 f"{e['n_source_free']} source-free spaxels")
        if "bg_error_inflation" in e:
            L.append(f"    background error is x{e['bg_error_inflation']:.1f} its statistical value "
                     "(offset of the sky box from the field mean)")
        if e.get("curve"):
            L.append("    N (spaxels):        " + "  ".join(f"{c['N']:5.0f}" for c in e["curve"]))
            L.append("    Var ratio, data:    " + "  ".join(f"{c['empirical']:5.2f}" for c in e["curve"]))
            L.append("    Var ratio, applied: " + "  ".join(f"{c['applied']:5.2f}" for c in e["curve"]))
        for aid, a in e["apertures"].items():
            if "var_ratio" in a:
                L.append(f"    {aid:12s} {a['npix']:6.1f} spaxels, {a['n_trials']:4d} empty positions: "
                         f"scatter/predicted variance = {a['var_ratio']:.2f}, incl. offset = {a['mse_ratio']:.2f}, "
                         f"mean offset = {a['bias_sigma']:+.2f} sigma")
            else:
                L.append(f"    {aid:12s} {a.get('note', 'not tested')}")
    L.append("ratios near 1: error bars are right; >1: too small; <1: too large (noisy when few positions).")
    return L
