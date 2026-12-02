"""Chromatic (wavelength-dependent) spectral deblending -- the alternative to the 'standard' deblend.

Why: the standard deblend fits ONE spatial profile per object, in ONE white-light band, and uses it at every
wavelength.  Three things make that an approximation for a lens + arcs:

* the PSF is chromatic (seeing FWHM ~ lambda^-0.2) -- the lens-galaxy wings that leak into an arc change shape with
  wavelength, so a fixed profile over- or under-subtracts lens light at the ends of the arm;
* the lens galaxy has colour gradients (its profile in the blue is not its profile in the red);
* the standard profile band is the red half of the red arm, where the blue star-forming arcs are faintest, so the
  arcs' shapes -- and the relative weights of the lensed images of one source -- are poorly constrained.

Method (per arm, in the arm's own pixel frame, so no blue/red registration enters the profile):

1. The arm is cut into ``nbins`` wavelength bins.  In each bin a white-light image is built and ALL components are
   fitted simultaneously (PSF-convolved Sersic / point / mask, as in the standard method) with the PSF sigma scaled
   as ``(lambda / lambda_ref)^exponent`` (exponent -0.2: Kolmogorov seeing).
2. A component that is not detected in a bin (amplitude S/N < ``min_snr``) cannot constrain its own shape there: it
   borrows the shape of the nearest bin where it IS detected (or of the full-arm fit), with this bin's PSF.  The
   same rule fixes the relative weights of the merged images of a group -- they come from bins where every
   member is detected, not from a band where an arc may be invisible.
3. The templates are rendered at the bin centres and interpolated linearly in wavelength; the linear solve of the
   standard method is then done in chunks of channels with the interpolated templates.

Everything downstream (aperture fractions, correlated-noise correction, background-error term, group merging,
spike rejection, fits) is the standard code, applied chunk by chunk.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .apertures import Aperture
from .cubeio import Arm, white_light
from .extraction import ArmSpectrum, deblend
from .noise import SkyModel
from .profiles import Component, ProfileFit, fit_profiles


@dataclass
class ChromaticModel:
    arm: str
    centres: np.ndarray                  # (nbin,) bin-centre wavelengths [A, air]
    edges: np.ndarray                    # (nbin+1,)
    components: List[List[Component]]    # [bin][component], after the borrow-from-neighbour rule
    amplitudes: np.ndarray               # (nbin, K) fitted amplitudes (white-light flux)
    snr: np.ndarray                      # (nbin, K) amplitude S/N in each bin
    borrowed: np.ndarray                 # (nbin, K) bool: shape taken from another bin / the full-arm fit
    psf_sigma: np.ndarray                # (nbin,) PSF sigma [pix] used in each bin
    anchor: ProfileFit                   # full-arm white-light fit (also the region window)
    chi2red: np.ndarray                  # (nbin,)
    flags: List[str] = field(default_factory=list)


def _band_image(arm: Arm, lo: float, hi: float, box) -> Tuple[np.ndarray, float]:
    img = white_light(arm, lo, hi)
    y0, y1, x0, x1 = box
    sub = img[y0:y1, x0:x1]
    sig = float(1.4826 * np.nanmedian(np.abs(sub - np.nanmedian(sub))))
    if not np.isfinite(sig) or sig <= 0:
        sig = float(np.nanstd(sub)) or 1e-6
    return img - np.nanmedian(sub), sig


def fit_chromatic_profiles(arm: Arm, name: str, apertures: Sequence[Aperture], psf_sigma_pix: float, box,
                           nbins: int = 5, pad: int = 8, fit_background: bool = False, exponent: float = -0.2,
                           min_snr: float = 3.0) -> ChromaticModel:
    """Fit the spatial components in ``nbins`` wavelength bins of one arm (see the module docstring)."""
    w = arm.wave
    lam_ref = float(0.5 * (w.min() + w.max()))
    nbins = int(max(1, nbins))
    edges = np.linspace(float(w.min()), float(w.max()), nbins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    shape = arm.flux.shape[1:]
    img0, sig0 = _band_image(arm, float(w.min()), float(w.max()), box)
    anchor = fit_profiles(img0, arm.valid, apertures, psf_sigma_pix, sig0, name, pad, fit_background)
    K = len(apertures)
    fits: List[ProfileFit] = []
    amps = np.zeros((nbins, K))
    snr = np.zeros((nbins, K))
    psfs = np.zeros(nbins)
    chi = np.zeros(nbins)
    for b in range(nbins):
        psfs[b] = psf_sigma_pix * (centres[b] / lam_ref) ** exponent
        img, sg = _band_image(arm, edges[b], edges[b + 1], box)
        pf = fit_profiles(img, arm.valid, apertures, psfs[b], sg, name, pad, fit_background)
        fits.append(pf)
        chi[b] = pf.chi2red
        for k, c in enumerate(pf.components):
            t = c.render(shape)
            amps[b, k] = float(pf.amplitudes[k])
            snr[b, k] = float(pf.amplitudes[k] * np.sqrt(np.sum(t ** 2)) / sg)
    comps: List[List[Component]] = []
    borrowed = np.zeros((nbins, K), bool)
    flags: List[str] = []
    for b in range(nbins):
        row = []
        for k in range(K):
            c = fits[b].components[k]
            if snr[b, k] < min_snr and c.kind != "mask":
                ok = [j for j in range(nbins) if snr[j, k] >= min_snr]
                src = fits[min(ok, key=lambda j: abs(j - b))].components[k] if ok else anchor.components[k]
                c = Component(ap=c.ap, kind=src.kind, params=dict(src.params), frame_arm=name, psf_sigma=float(psfs[b]))
                borrowed[b, k] = True
            row.append(c)
        comps.append(row)
    for k in range(K):
        n_b = int(borrowed[:, k].sum())
        if n_b:
            flags.append(f"{name} arm, '{apertures[k].id}': shape borrowed in {n_b}/{nbins} wavelength bins where it is "
                         f"not detected (amplitude S/N < {min_snr:g})")
    for f in anchor.flags:
        flags.append(f"{name} arm: {f}")
    return ChromaticModel(name, centres, edges, comps, amps, snr, borrowed, psfs, anchor, chi, flags)


def _group_weights(model: ChromaticModel, groups: Sequence[Optional[str]], min_snr: float) -> np.ndarray:
    """(nbin, K) relative amplitudes of the members of each group, using only bins where EVERY member is detected
    (the bin with the best summed S/N stands in for the others)."""
    amp = np.abs(np.nan_to_num(model.amplitudes))
    W = amp.copy()
    for g in {g for g in groups if g}:
        mem = [k for k, gk in enumerate(groups) if gk == g]
        if len(mem) < 2:
            continue
        good = np.all(model.snr[:, mem] >= min_snr, axis=1)
        best = int(np.argmax(model.snr[:, mem].sum(axis=1)))
        for b in range(amp.shape[0]):
            if not good[b]:
                W[b, mem] = amp[best, mem]
    return W


def deblend_chromatic(arm: Arm, sky: SkyModel, model: ChromaticModel, ap_masks: Sequence[np.ndarray], region: np.ndarray,
                      subtract_background: bool, fit_background: bool, correct_correlation: bool,
                      groups: Sequence[Optional[str]], min_snr: float = 3.0, chunk: int = 0
                      ) -> Tuple[List[ArmSpectrum], dict]:
    """Deblend with templates that vary smoothly with wavelength (see the module docstring)."""
    shape = arm.flux.shape[1:]
    nb, K = len(model.centres), len(model.components[0])
    T = np.array([[model.components[b][k].render(shape) for k in range(K)] for b in range(nb)])   # (nb, K, ny, nx)
    W = _group_weights(model, groups, min_snr)
    nw = arm.wave.size
    chunk = int(chunk) if chunk and chunk > 0 else int(max(8, nw // 150))
    flux = [np.full(nw, np.nan) for _ in range(K)]
    var = [np.full(nw, np.nan) for _ in range(K)]
    cond, rimgs, n_pix = 0.0, [], 0
    for a in range(0, nw, chunk):
        b_ = min(nw, a + chunk)
        lam = float(np.mean(arm.wave[a:b_]))
        if nb == 1:
            i0 = i1 = 0; t = 0.0
        else:
            j = int(np.clip(np.searchsorted(model.centres, lam) - 1, 0, nb - 2))
            i0, i1 = j, j + 1
            t = float(np.clip((lam - model.centres[i0]) / (model.centres[i1] - model.centres[i0]), 0.0, 1.0))
        tem = [(1.0 - t) * T[i0, k] + t * T[i1, k] for k in range(K)]
        wts = (1.0 - t) * W[i0] + t * W[i1]
        arm_c = dataclasses.replace(arm, flux=arm.flux[a:b_], var=None if arm.var is None else arm.var[a:b_],
                                    wave=arm.wave[a:b_])
        sky_c = dataclasses.replace(sky, bg=sky.bg[a:b_], noise=sky.noise[a:b_],
                                    bg_var=None if sky.bg_var is None else sky.bg_var[a:b_],
                                    bg_stat_var=None if sky.bg_stat_var is None else sky.bg_stat_var[a:b_])
        specs, diag = deblend(arm_c, sky_c, tem, ap_masks, region, subtract_background, fit_background,
                              correct_correlation, groups=[g or None for g in groups], weights=list(wts))
        for k, s in enumerate(specs):
            flux[k][a:b_] = s.flux
            var[k][a:b_] = s.var
        cond = max(cond, float(diag["cond"]))
        rimgs.append(diag["resid_img"])
        n_pix = diag["n_pix"]
    out = [ArmSpectrum(arm.wave.copy(), flux[k], var[k], npix=float(ap_masks[k].sum())) for k in range(K)]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        resid_img = np.nanmedian(np.array(rimgs), axis=0)
    return out, dict(cond=cond, resid_img=resid_img, n_pix=n_pix)
