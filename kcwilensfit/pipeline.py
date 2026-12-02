"""The pipeline object: holds the state and exposes one method per stage.

Stages (each can be run from the GUI, from Python, or all at once with :meth:`run_all`)::

    load()          cubes -> air-wavelength arrays, footprints, white-light images, registration
    estimate_sky()  source-free box -> background, noise, noise correlation
    set_apertures() / apertures_from_regions() / suggest_apertures()
    extract()       aperture sums or spectral deblending -> per-aperture spectra (+ combined images)
    fit_all() / scan() / fit_aperture()   redshifts and kinematics
    summarize()     redshift ladder + lensing-geometry consistency
    save()          spectra, tables, figures, report, the exact settings used
"""
from __future__ import annotations

import copy
import json
import os
import time
import traceback
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import cubeio, noise as nz
from .apertures import (Aperture, aperture_mask, detect_peaks, overlap_fraction, parse_ds9_regions)
from .cubeio import Arm, load_arm, white_light
from .extraction import (ArmSpectrum, ExtractedSpectrum, correlated_sum, deblend, extract_sum, inverse_variance_combine,
                         parse_subtraction_rules, reject_spikes, subtract_spectrum)
from .profiles import Component, ProfileFit, fit_profiles
from .redshift import ApertureResult, Cancelled, RedshiftEngine, ScanResult
from .registration import Registration, build_registration
from .schema import (FIELD_BY_KEY, defaults, normalise_aperture, parse_range, parse_xy_list, validate)

ProgressCB = Optional[Callable[[float, str], None]]
from .wavelength import C_KMS

FWHM2SIG = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


class PipelineError(RuntimeError):
    pass


class Pipeline:
    def __init__(self, cfg: Optional[dict] = None, log: Optional[Callable[[str], None]] = None):
        self.cfg: dict = defaults()
        if cfg:
            self.update_config(cfg)
        self.log = log or (lambda m: print(m, flush=True))
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.arms: Dict[str, Arm] = {}
        self.sky_compare: dict = {}
        self.whitelight: Dict[str, np.ndarray] = {}
        self.field_ok: Dict[str, np.ndarray] = {}                # arm -> source-free valid spaxels
        self.registration: Registration = Registration()
        self.sky: Dict[str, nz.SkyModel] = {}
        self.apertures: List[Aperture] = []
        self.masks: Dict[str, Dict[str, np.ndarray]] = {}       # arm -> id -> fractional mask
        self.spectra: Dict[str, ExtractedSpectrum] = {}
        self.extract_info: dict = {}
        self.profile_fit: Optional[ProfileFit] = None
        self.sky_resid_windows: List[Tuple[float, float]] = []
        self.sky_resid_info: Dict[str, dict] = {}
        self.lsf_info: Dict[str, dict] = {}
        self.lsf_cols: Dict[str, dict] = {}
        self.engine: Optional[RedshiftEngine] = None
        self.results: Dict[str, ApertureResult] = {}
        self.system_rows: List[dict] = []
        self.system_messages: List[str] = []
        self.timings: Dict[str, float] = {}
        self._seeing_meas = None
        self.seeing_detail: Dict[str, object] = {}      # arm -> seeing.SeeingMeasurement (every candidate, for the plot)
        self.seeing_source = ""

    def update_config(self, new: dict) -> None:
        for k, v in new.items():
            if k.startswith("seeing"):
                self._seeing_meas = None
            if k == "apertures":
                self.cfg["apertures"] = [normalise_aperture(a) for a in v]
            else:
                self.cfg[k] = v

    # ------------------------------------------------------------------ helpers
    @property
    def ref_arm(self) -> str:
        """Arm whose pixel grid defines aperture coordinates (blue if present)."""
        return "blue" if "blue" in self.arms else "red"

    @property
    def fwhm(self) -> Dict[str, float]:
        return {k: a.fwhm_A for k, a in self.arms.items()}

    def _need(self, what: str, ok: bool):
        if not ok:
            raise PipelineError(f"Stage '{what}' needs the earlier stages to be run first.")

    def arm_aperture(self, ap: Aperture, arm: str) -> Aperture:
        """Aperture expressed in ``arm``'s pixel frame."""
        a = self.arms.get(arm)
        if ap.has_sky and self.cfg.get("sky_regions_use_wcs", True) and a is not None and a.wcs is not None:
            from .apertures import aperture_in_arm
            ref = self.arms[self.ref_arm]
            return aperture_in_arm(ap, a.wcs, a.pixscale[1], ref.wcs)
        if arm == self.ref_arm:
            return ap
        return self.registration.to_red(ap) if arm == "red" else ap

    def _frame_shift(self, frame_arm: str, arm: str) -> Tuple[float, float, float]:
        """(dx, dy, scale) mapping pixel coordinates of ``frame_arm`` to ``arm``."""
        if frame_arm == arm:
            return 0.0, 0.0, 1.0
        r = self.registration
        if frame_arm == "blue" and arm == "red":
            return r.dx, r.dy, r.scale
        if frame_arm == "red" and arm == "blue":
            return -r.dx / r.scale, -r.dy / r.scale, 1.0 / r.scale
        return 0.0, 0.0, 1.0

    # ------------------------------------------------------------------ stage 1
    def load(self, progress: ProgressCB = None) -> None:
        self._seeing_meas = None
        t0 = time.time()
        problems = [p for p in validate(self.cfg) if "Aperture" not in p]
        if problems:
            raise PipelineError("Configuration problems:\n  - " + "\n  - ".join(problems))
        cfg = self.cfg
        self.reset()
        sib = None
        if cfg.get("red_cube") and cfg.get("blue_cube"):
            from astropy.io import fits as _f
            try:
                sib_red = _f.getheader(os.path.expanduser(cfg["red_cube"]))
                sib_blue = _f.getheader(os.path.expanduser(cfg["blue_cube"]))
            except Exception:
                sib_red = sib_blue = None
        else:
            sib_red = sib_blue = None
        if cfg.get("blue_cube"):
            self.log("Loading blue cube ...")
            self.arms["blue"] = load_arm("blue", cfg["blue_cube"], cfg, cfg.get("blue_var_cube", ""), sibling_header=sib_red)
        if progress:
            progress(0.4, "blue loaded")
        if cfg.get("red_cube"):
            self.log("Loading red cube ...")
            self.arms["red"] = load_arm("red", cfg["red_cube"], cfg, cfg.get("red_var_cube", ""), sibling_header=sib_blue)
        for name, arm in self.arms.items():
            self.log(f"--- {name} arm: cube {arm.flux.shape} (nw,ny,nx), {arm.pixscale[1]:.3f}\"/pix")
            for line in arm.info:
                self.log("    " + line)
            self.whitelight[name] = white_light(arm)
            if cfg.get("check_dar", True):
                from .dar import check_dar
                try:
                    for line in check_dar(arm):
                        self.log(("" if line.startswith("[") else "    ") + line)
                except Exception as e:
                    self.log(f"    [note] DAR check skipped ({e})")
        self.sky_compare = {}
        if len(self.arms) == 2:
            from .skylines import compare_arms
            a, b = self.arms["blue"], self.arms["red"]
            if a.sky_zp and b.sky_zp:
                self.sky_compare = compare_arms(a.sky_zp, b.sky_zp, a.vcorr_applied_kms, b.vcorr_applied_kms)
                d = self.sky_compare.get("delta_kms")
                if d is None:
                    self.log("[note] sky-line zero points could not be compared (no usable line in one arm)")
                else:
                    z0 = 0.7
                    msg = (f"blue - red wavelength zero point from sky lines: {d:+.1f} +- {self.sky_compare['err_kms']:.1f} km/s "
                           f"(= dz {d * (1 + z0) / 299792.458:+.1e} at z = 0.7)")
                    if abs(d) > 10 and self.sky_compare["nsigma"] > 2:
                        self.log("[WARNING] " + msg + ". The two arms are on different velocity frames: blue-vs-red redshift "
                                 "differences below this are not meaningful. Set velocity_correction to 'sky_helio' "
                                 "(or 'sky') to put both arms on the same frame.")
                    else:
                        self.log("[ok] " + msg)
            if a.flux.shape[1:] != b.flux.shape[1:]:
                self.log("[note] the two cubes have different spatial shapes; registration mode 'wcs' is recommended.")
        self.registration = build_registration(
            self.arms.get("blue"), self.arms.get("red"), self.whitelight.get("blue"), self.whitelight.get("red"),
            cfg["arm_registration"], (cfg["arm_dx"], cfg["arm_dy"]))
        r = self.registration
        if len(self.arms) == 2:
            d = r.diagnostics
            self.log(f"Registration: {r.mode} (dx={r.dx:+.2f}, dy={r.dy:+.2f} pix) -- {r.note}")
            if "wcs_dx" in d:
                self.log(f"    header-WCS offset would be ({d['wcs_dx']:+.2f}, {d['wcs_dy']:+.2f}) pix; "
                         f"cross-correlation ({d.get('xcorr_dx', float('nan')):+.2f}, {d.get('xcorr_dy', float('nan')):+.2f}) "
                         f"pix, sharpness {d.get('xcorr_sharpness', float('nan')):.2f}")
        self.timings["load"] = time.time() - t0
        self._setup_lsf()
        if progress:
            progress(1.0, "cubes loaded")

    # ------------------------------------------------------------------ stage 2
    def suggest_sky_box(self) -> Dict[str, tuple]:
        self._need("sky", bool(self.arms))
        out = {}
        size = int(self.cfg["sky_box_size"])
        # keep the box away from anything bright in EITHER arm: use the ref arm image masked by bright pixels
        for name, img in self.whitelight.items():
            avoid = None
            out[name] = nz.suggest_sky_box(img, self.arms[name].valid, size, avoid)
        return out

    # ------------------------------------------------------------------ instrumental line-spread function
    def _setup_lsf(self) -> None:
        """Optional LSF measurements from sky-containing cubes (see lsf.py): ``lsf_source`` and ``lsf_variation``."""
        from . import lsf as L
        from .cubeio import load_sky_cube
        from .schema import parse_float_list
        cfg = self.cfg
        self.lsf_info, self.lsf_cols = {}, {}
        src, var = cfg.get("lsf_source", "table"), cfg.get("lsf_variation", "none")
        if src == "table" and var == "none":
            return
        extra = parse_float_list(cfg.get("lsf_extra_lines", ""))
        for name, arm in self.arms.items():
            path = cfg.get(f"{name}_sky_cube", "")
            if not path:
                self.log(f"[warning] LSF options need the {name}-arm cube WITH the sky (not sky-subtracted): "
                         f"'{name}_sky_cube' is empty, so the {name} arm keeps the nominal table FWHM and no per-slice systematic")
                continue
            try:
                wave, cube = load_sky_cube(path, name, cfg)
            except Exception as e:
                self.log(f"[warning] {name} sky cube could not be read ({e}); table FWHM kept")
                continue
            info = {}
            if src == "skylines":
                typed = float(cfg.get(f"{name}_fwhm_A", 0.0) or 0.0)
                if typed > 0:
                    self.log(f"    {name}: a typed FWHM ({typed:.3f} A) takes precedence over the sky-line measurement")
                else:
                    m = L.measure_arm_fwhm(wave, cube, extra)
                    if m["fwhm_A"] is None:
                        self.log(f"[warning] no clean sky line in the {name} sky cube: table FWHM {arm.fwhm_A:.3f} A kept")
                    else:
                        old = arm.fwhm_A
                        arm.fwhm_A = float(m["fwhm_A"])
                        txt = ", ".join(f"{r['name']} {r['lam']:.1f}: {r['fwhm']:.2f}" for r in m["lines"])
                        arm.info.append(f"instrumental FWHM = {arm.fwhm_A:.3f} +- {m['err_A']:.3f} A MEASURED from sky lines ({txt}); "
                                        f"the nominal table value was {old:.3f} A")
                        self.log(f"    {name}: instrumental FWHM from sky lines = {arm.fwhm_A:.3f} +- {m['err_A']:.3f} A "
                                 f"(table: {old:.3f} A; lines: {txt})")
                        if m["spread_A"] and m["spread_A"] > 0.2 * arm.fwhm_A:
                            self.log(f"[warning] the {name} sky lines disagree by {m['spread_A']:.2f} A: the LSF changes with wavelength; "
                                     "one value per arm is a compromise")
                        info = dict(measured=m, nominal=old)
            if var == "per_slice":
                if cube.shape[1:] != arm.flux.shape[1:]:
                    self.log(f"[warning] the {name} sky cube has spatial shape {cube.shape[1:]} but the science cube "
                             f"{arm.flux.shape[1:]}: per-slice LSF skipped for this arm")
                else:
                    col = L.measure_column_lsf(wave, cube, extra, smooth_cols=0 if cube.shape[2] <= 40 else 2)
                    if col["lam"].size == 0:
                        self.log(f"[warning] no clean sky line in the {name} sky cube: per-slice LSF skipped")
                    else:
                        self.lsf_cols[name] = col
                        f = col["fwhm"]
                        self.log(f"    {name}: LSF per {'slice' if col['native_slices'] else 'column (resampled cube: slices are mixed)'}: "
                                 f"{col['lam'].size} sky line(s), FWHM range {np.nanmin(f):.2f}-{np.nanmax(f):.2f} A "
                                 f"(adopted {arm.fwhm_A:.3f} A)")
                        info["per_column"] = dict(lam=col["lam"].tolist(), native_slices=col["native_slices"],
                                                  fwhm_median=float(np.nanmedian(f)), fwhm_min=float(np.nanmin(f)),
                                                  fwhm_max=float(np.nanmax(f)))
            if info:
                self.lsf_info[name] = info

    def lsf_sigma_hook(self, aid: str, sigma_fit: float, arm_share: Dict[str, float]) -> Optional[dict]:
        """Additional sigma systematic from slice-to-slice LSF for aperture ``aid`` (None when the option is off)."""
        from . import lsf as L
        if not getattr(self, "lsf_cols", None):
            return None
        parts, shift, errs2, wsum = {}, 0.0, 0.0, 0.0
        for name, col in self.lsf_cols.items():
            m = self.masks.get(name, {}).get(aid)
            if m is None:
                continue
            wl = self.whitelight.get(name)
            light = None if wl is None else wl - np.nanmedian(wl)
            r = L.lsf_sigma_systematic(col, L.aperture_column_weights(m, light), self.arms[name].fwhm_A, sigma_fit)
            if r is None:
                continue
            sh = float(arm_share.get(name, 0.0))
            parts[name] = dict(r, share=sh)
            shift += sh * r["sigma_shift_kms"]; errs2 += (sh * r["err_sigma_kms"]) ** 2; wsum += sh
        if not parts or wsum <= 0:
            return None
        shift /= wsum; err = float(np.sqrt(errs2)) / wsum
        return dict(sigma_shift_kms=float(shift), err_kms=float(err), sigma_sys_kms=float(np.hypot(shift, err)),
                    per_arm={k: dict(fwhm_mean=[r["fwhm_mean"] for r in v["rows"]], lines=[r["lam"] for r in v["rows"]],
                                     sigma_shift_kms=v["sigma_shift_kms"], share=v["share"], native_slices=v["native_slices"])
                             for k, v in parts.items()})

    def _find_sky_residuals(self) -> None:
        """Automatic mask of sky-subtraction residual channels (``mask_sky_residuals``), per arm, from source-free spaxels."""
        from .masks import merge_windows, sky_residual_windows
        self.sky_resid_windows, self.sky_resid_info = [], {}
        if not self.cfg.get("mask_sky_residuals", True):
            return
        allw = []
        for name, arm in self.arms.items():
            try:
                free = nz.source_free_mask(self.whitelight[name], arm.valid)
                y0, y1, x0, x1 = self.sky[name].box
                free[y0:y1, x0:x1] = True                         # the sky box is source-free by construction
                wins, info = sky_residual_windows(arm.wave, arm.flux, free, float(self.cfg.get("sky_residual_nsigma", 5.0)))
            except Exception as e:
                self.log(f"[note] sky-residual masking skipped for the {name} arm ({type(e).__name__}: {e})")
                continue
            self.sky_resid_info[name] = info
            allw += wins
            self.log(f"{name} arm: {info['n_windows']} sky-residual window(s) masked automatically "
                     f"({100 * info['frac']:.1f}% of the channels; scatter > {info.get('threshold', float('nan')):.2f} x baseline)")
            if info["frac"] > 0.3:
                self.log(f"    [warning] more than 30% of the {name} channels are flagged: the sky subtraction is poor in this cube")
        self.sky_resid_windows = merge_windows(allw)

    def estimate_sky(self) -> None:
        self._seeing_meas = None
        self._need("sky", bool(self.arms))
        cfg = self.cfg
        t0 = time.time()
        boxes: Dict[str, tuple] = {}
        if cfg["sky_box_mode"] == "auto":
            boxes = self.suggest_sky_box()
            # the same sky patch must be source-free in both arms: use the ref-arm box for both when registered 1:1
            if len(self.arms) == 2 and self.registration.mode == "identity":
                boxes["red"] = boxes[self.ref_arm]
        else:
            txt_b, txt_r = cfg.get("sky_box_blue", ""), cfg.get("sky_box_red", "")
            for name in self.arms:
                txt = txt_b if name == "blue" else (txt_r or txt_b)
                if not txt:
                    raise PipelineError(f"sky_box_mode='manual' but no box was given for the {name} arm")
                boxes[name] = nz.parse_box(txt)
        for name, arm in self.arms.items():
            field_ok = nz.source_free_mask(self.whitelight[name], arm.valid)
            self.sky[name] = nz.estimate_sky(arm, boxes[name], cfg["noise_source"], "median",
                                             bool(cfg["correct_noise_correlation"]), field_ok)
            self.field_ok[name] = field_ok
            s = self.sky[name]
            how = "empirical curve over the source-free field" if s.corr_n is not None else "sky-box power law"
            self.log(f"{name} sky box (y0,y1,x0,x1) = {s.box}: {s.n_pix} spaxels; noise from {s.source}; "
                     f"correlation exponent alpha = {s.alpha:.2f} (0.5 = independent), "
                     f"calibration x{s.ratio1:.2f}  ->  a 20-spaxel sum is x{s.correlation_factor(20):.2f} noisier than sqrt(N) ({how})")
            med_bg = float(np.nanmedian(s.bg))
            med_nz = float(np.nanmedian(s.noise))
            self.log(f"    background median {med_bg:.3g}, per-spaxel noise median {med_nz:.3g}")
            if s.bg_info is not None:
                infl = float(np.sqrt(np.nanmedian(s.bg_var) / np.nanmedian(s.bg_stat_var)))
                self.log(f"    background error: offset of the sky box from the field mean ({s.bg_info['n_boxes']} source-free boxes) raises it "
                         f"x{infl:.1f} above the sky box's own statistical error")
            # sanity: box must be source-free
            wl = self.whitelight[name]
            y0, y1, x0, x1 = s.box
            sub = wl[y0:y1, x0:x1]
            if np.isfinite(sub).any():
                thresh = np.nanmedian(wl) + 3 * 1.4826 * np.nanmedian(np.abs(wl[np.isfinite(wl)] - np.nanmedian(wl)))
                if np.nanmax(sub) > thresh * 3 and np.nanmax(sub) > 5 * np.nanmedian(np.abs(sub)):
                    self.log(f"    [warning] the {name} sky box contains a bright pixel -- check it is source-free.")
        self._find_sky_residuals()
        self.timings["sky"] = time.time() - t0

    # ------------------------------------------------------------------ stage 3
    def set_apertures(self, aps: Sequence) -> None:
        self._seeing_meas = None
        out = []
        for a in aps:
            out.append(a if isinstance(a, Aperture) else Aperture.from_dict(a))
        ids = [a.id for a in out]
        if len(ids) != len(set(ids)):
            raise PipelineError("aperture ids must be unique")
        self.apertures = out
        self.cfg["apertures"] = [a.to_dict() for a in out]
        self.masks = {}

    def apertures_from_regions(self, path: str) -> List[str]:
        self._need("apertures", bool(self.arms))
        arm = self.arms[self.ref_arm]
        aps, warns = parse_ds9_regions(os.path.expanduser(path), arm.wcs, arm.pixscale[1])
        return aps, warns

    def suggest_apertures(self, nsigma: float = 5.0, max_peaks: int = 6) -> List[Aperture]:
        self._need("apertures", bool(self.arms))
        arm = self.arms[self.ref_arm]
        img = self.whitelight[self.ref_arm]
        noise = None
        if self.ref_arm in self.sky:
            y0, y1, x0, x1 = self.sky[self.ref_arm].box
            noise = float(1.4826 * np.nanmedian(np.abs(img[y0:y1, x0:x1] - np.nanmedian(img[y0:y1, x0:x1]))))
        return detect_peaks(img, arm.valid, noise, nsigma, max_peaks=max_peaks)

    def build_masks(self) -> None:
        self._need("apertures", bool(self.arms) and bool(self.apertures))
        self.masks = {}
        for name, arm in self.arms.items():
            self.masks[name] = {}
            for ap in self.apertures:
                m = aperture_mask(arm.flux.shape[1:], self.arm_aperture(ap, name))
                self.masks[name][ap.id] = m
        # sanity checks
        for ap in self.apertures:
            for name in self.arms:
                m = self.masks[name][ap.id]
                if m.sum() < 1.0:
                    self.log(f"[warning] aperture '{ap.id}' covers < 1 spaxel in the {name} arm")
                v = self.arms[name].valid
                frac_valid = float((m * v).sum() / max(m.sum(), 1e-9))
                if frac_valid < 0.8:
                    self.log(f"[warning] {100*(1-frac_valid):.0f}% of aperture '{ap.id}' lies outside the {name} IFU footprint")
        if "blue" in self.sky:
            for name in self.arms:
                y0, y1, x0, x1 = self.sky[name].box
                for ap in self.apertures:
                    mm = self.masks[name][ap.id][y0:y1, x0:x1]
                    if mm.sum() > 0:
                        self.log(f"[warning] aperture '{ap.id}' overlaps the {name} sky box -- background subtraction would "
                                 "remove part of its own light. Re-pick the sky box.")
        ids = [a.id for a in self.apertures]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                f = overlap_fraction(self.masks[self.ref_arm][ids[i]], self.masks[self.ref_arm][ids[j]])
                if f > 0.05:
                    self.log(f"    apertures '{ids[i]}' and '{ids[j]}' overlap ({f:.0%} of the smaller one): "
                             + ("the deblend will separate them." if self.cfg["extraction_method"] == "deblend"
                                else "'sum' extraction does NOT correct this -- consider extraction_method='deblend'."))

    # ------------------------------------------------------------------ stage 4
    def _profile_band(self) -> Tuple[str, Tuple[float, float]]:
        txt = str(self.cfg.get("profile_band_A", "") or "").strip()
        if txt:
            lo, hi = parse_range(txt)
        else:
            arm = "red" if "red" in self.arms else "blue"
            w = self.arms[arm].wave
            lo, hi = float(np.percentile(w, 50)), float(w.max())
        # choose the arm with the largest overlap with the band
        best, bo = None, -1.0
        for name, arm in self.arms.items():
            ov = min(hi, arm.wave.max()) - max(lo, arm.wave.min())
            if ov > bo:
                best, bo = name, ov
        if bo <= 0:
            raise PipelineError(f"profile band {lo:.0f}-{hi:.0f} A lies outside both cubes")
        return best, (lo, hi)

    def extract(self, progress: ProgressCB = None, only: Optional[Sequence[str]] = None) -> None:
        """Extract spectra for all apertures, or only for the aperture ids in ``only``.

        With ``only``, every other region keeps its existing spectrum AND its recorded fit; the fits of
        the re-extracted regions (and of any combined group they belong to) are discarded because they
        belong to the old spectra.  Ids in ``only`` that are not apertures are ignored; apertures with no
        spectrum yet are always extracted."""
        self._need("extraction", bool(self.sky) and bool(self.apertures))
        cfg = self.cfg
        t0 = time.time()
        self.build_masks()
        method = cfg["extraction_method"]
        old_spectra = self.spectra
        old_info = self.extract_info
        ap_ids = [a.id for a in self.apertures]
        redo = None
        if only is not None:
            redo = {a for a in only if a in ap_ids} | {a for a in ap_ids if a not in old_spectra}
            if not redo:
                raise PipelineError("none of the requested regions are defined apertures")
        self.spectra = {}
        self.extract_info = dict(method=method, flags=[], per_aperture={})
        sub_bg = bool(cfg["subtract_background"])
        corr = bool(cfg["correct_noise_correlation"])
        if method == "sum":
            for k, ap in enumerate(self.apertures):
                arms = {}
                for name, arm in self.arms.items():
                    wimg = self.whitelight[name] if cfg["weighting"] == "intensity" else None
                    if wimg is not None:
                        wimg = wimg - np.nanmedian(self.whitelight[name][self.arms[name].valid])
                    arms[name] = extract_sum(arm, self.sky[name], self.masks[name][ap.id], wimg, sub_bg, corr)
                self.spectra[ap.id] = ExtractedSpectrum(ap.id, ap.role, ap.group, arms, dict(method="sum"))
                if progress:
                    progress((k + 1) / len(self.apertures), f"extracted {ap.id}")
        elif method == "deblend":
            self._extract_deblend(progress)
        else:
            raise PipelineError(f"unknown extraction method {method!r}")
        self._record_counts()
        self._apply_manual_subtractions()
        kept: set = set()
        if redo is not None:
            for sid in ap_ids:
                if sid not in redo:
                    self.spectra[sid] = old_spectra[sid]            # untouched (already post-processed)
                    kept.add(sid)
            gone = set(redo)
            for sp in old_spectra.values():
                if sp.meta.get("members") and set(sp.meta["members"]) & redo:
                    gone.add(sp.id)
            for sid in list(self.results):
                if sid in gone:
                    self.results.pop(sid)
            self.log(f"Re-extracted {sorted(redo)}; kept the spectra and fits of {sorted(kept)}.")
            self.extract_info["flags"] = list(old_info.get("flags", [])) + self.extract_info["flags"]
        # post-processing: spike rejection, quality numbers
        for sid, sp in self.spectra.items():
            if sid in kept:
                continue
            if cfg.get("reject_spikes", True):
                n, spans = 0, []
                for an, a in sp.arms.items():
                    pix = float(np.median(np.diff(a.wave)))
                    n += reject_spikes(a, fwhm_pix=self.fwhm[an] / pix if an in self.fwhm and pix > 0 else None, report=spans)
                sp.meta["spikes_rejected"] = n
                sp.meta["spike_ranges_A"] = spans
                if spans:
                    self.log(f"    {sid}: masked narrow artefacts at " + ", ".join(f"{lo:.1f}-{hi:.1f} A" for lo, hi in spans))
            sp.meta["snr"] = {a: s.median_snr() for a, s in sp.arms.items()}
            self.extract_info["per_aperture"][sid] = dict(snr=sp.meta["snr"],
                                                         npix={a: s.npix for a, s in sp.arms.items()},
                                                         counts=sp.meta.get("counts"))
        for sid in kept:
            if sid in old_info.get("per_aperture", {}):
                self.extract_info["per_aperture"][sid] = old_info["per_aperture"][sid]
        if cfg["combine_groups"]:
            self._combine_groups()
        for sid, sp in self.spectra.items():
            msg = ", ".join(f"{a}: S/N/pix={s:.2f}" for a, s in sp.meta["snr"].items())
            cnt = sp.meta.get("counts") or {a: dict(area=s.npix, touched=int(round(s.npix))) for a, s in sp.arms.items()}
            spax = ", ".join(f"{a}: {c['area']:.1f} spaxels ({c['touched']} touched)" for a, c in cnt.items())
            sub = ""
            for r in sp.meta.get("subtracted", []):
                sub += f"  [minus {r['scale']:.3f} x {r['contaminator']}{' (auto)' if r['auto'] else ''}]"
            self.log(f"  {sid:12s} [{sp.role}]  {spax}  |  {msg}"
                     + (f"  (spikes masked: {sp.meta.get('spikes_rejected', 0)})" if sp.meta.get("spikes_rejected") else "") + sub)
        self.timings["extract"] = time.time() - t0
        self.engine = None
        if redo is not None:
            self.summarize_after_extract()

    def summarize_after_extract(self) -> None:
        """Rebuild the engine (bound to the surviving fits) and the system checks after a partial re-extraction."""
        if self.results:
            self.make_engine()
            self.summarize()
        else:
            self.system_rows, self.system_messages = [], []

    def _record_counts(self) -> None:
        """Number of spaxels behind every extracted spectrum (area = sum of fractional coverage;
        'touched' = spaxels with any coverage inside the IFU footprint)."""
        for ap in self.apertures:
            sp = self.spectra.get(ap.id)
            if sp is None:
                continue
            cnt = {}
            for name, arm in self.arms.items():
                m = self.masks[name][ap.id]
                cnt[name] = dict(area=float(m.sum()), touched=int(((m > 0.01) & arm.valid).sum()),
                                 inside=float((m * arm.valid).sum()))
            sp.meta["counts"] = cnt

    def _estimate_leakage(self, con_id: str, tgt_id: str) -> Tuple[float, str]:
        """Fraction of the contaminator's aperture flux that falls inside the target aperture, from the
        contaminator's own spatial profile (PSF-convolved Sersic) fitted to a white-light image with
        every OTHER aperture's pixels excluded."""
        aps = {a.id: a for a in self.apertures}
        frame_arm, band = self._profile_band()
        arm = self.arms[frame_arm]
        img = white_light(arm, band[0], band[1])
        y0, y1, x0, x1 = self.sky[frame_arm].box
        sub = img[y0:y1, x0:x1]
        sigma_img = float(1.4826 * np.nanmedian(np.abs(sub - np.nanmedian(sub)))) or 1e-6
        img = img - np.nanmedian(sub)
        valid = arm.valid.copy()
        for k, m in self.masks[frame_arm].items():
            if k != con_id:
                valid &= ~(m > 0.01)              # other regions' light must not drive the profile
        con_fr = self.arm_aperture(aps[con_id], frame_arm)
        con_fr = Aperture.from_dict({**con_fr.to_dict(), "profile": "sersic"})
        psf_sigma = self._psf_sigma(arm)
        pfit = fit_profiles(img, valid, [con_fr], psf_sigma, sigma_img, frame_arm, int(self.cfg["deblend_pad_pix"]))
        P = pfit.components[0].render(arm.flux.shape[1:])
        own = float((P * self.masks[frame_arm][con_id]).sum())
        leak = float((P * self.masks[frame_arm][tgt_id]).sum())
        if own <= 0:
            raise PipelineError(f"cannot estimate the leakage of '{con_id}' into '{tgt_id}': its model has no flux in its own aperture")
        p = pfit.components[0].params
        return leak / own, f"Sersic r_e={p['re']:.1f} pix, n={p['n']:.1f}, chi2_red={pfit.chi2red:.1f}"

    def _apply_manual_subtractions(self) -> None:
        rules = parse_subtraction_rules(self.cfg.get("manual_subtractions", ""))
        if not rules:
            return
        ids = [a.id for a in self.apertures]
        for tgt, con, _ in rules:
            for k in (tgt, con):
                if k not in ids:
                    raise PipelineError(f"manual subtraction refers to unknown aperture '{k}' (available: {ids})")
        raw = {k: sp.copy() for k, sp in self.spectra.items()}       # contaminators are used as originally extracted
        if self.cfg["extraction_method"] == "deblend":
            self.log("[note] manual subtraction on top of 'deblend': the overlap is already modelled, so this removes "
                     "only what is left over -- check the result.")
        for tgt, con, scale in rules:
            auto = scale is None
            how = ""
            if auto:
                scale, how = self._estimate_leakage(con, tgt)
            for arm in self.spectra[tgt].arms:
                subtract_spectrum(self.spectra[tgt].arms[arm], raw[con].arms[arm], float(scale))
            rec = dict(contaminator=con, scale=float(scale), auto=auto, how=how)
            self.spectra[tgt].meta.setdefault("subtracted", []).append(rec)
            self.log(f"  manual subtraction: '{tgt}' -= {scale:.3f} x '{con}'" + (f"  (auto: {how})" if auto else ""))
            if scale < 0 or scale > 1.5:
                self.log(f"[warning] subtraction scale {scale:.3f} is outside the physically expected 0-1 range")

    def _extract_deblend_chromatic(self, progress: ProgressCB = None) -> None:
        """Wavelength-dependent, per-arm deblend (``deblend_method = 'chromatic'``; see chromatic.py)."""
        from .chromatic import deblend_chromatic, fit_chromatic_profiles
        cfg = self.cfg
        nb, min_snr = int(cfg.get("chromatic_nbins", 5)), float(cfg.get("chromatic_min_snr", 3.0))
        expo = float(cfg.get("chromatic_psf_exponent", -0.2))
        out: Dict[str, Dict[str, ArmSpectrum]] = {ap.id: {} for ap in self.apertures}
        diags, info = {}, {}
        for name, arm in self.arms.items():
            psf_sigma = self._psf_sigma(arm)
            aps_arm = [self.arm_aperture(ap, name) for ap in self.apertures]
            self.log(f"Chromatic deblend, {name} arm: fitting the spatial profiles in {nb} wavelength bins "
                     f"(PSF sigma {psf_sigma:.2f} pix at {arm.central_wave:.0f} A, scaled as lambda^{expo:g}) ...")
            model = fit_chromatic_profiles(arm, name, aps_arm, psf_sigma, self.sky[name].box, nb,
                                           int(cfg["deblend_pad_pix"]), bool(cfg["deblend_fit_background"]), expo, min_snr)
            for b, c in enumerate(model.centres):
                self.log(f"    bin {b + 1}/{nb} ({model.edges[b]:.0f}-{model.edges[b + 1]:.0f} A): chi2_red={model.chi2red[b]:.2f}; "
                         + "; ".join(f"{ap.id}: S/N {model.snr[b, k]:.0f}" + ("*" if model.borrowed[b, k] else "")
                                     for k, ap in enumerate(self.apertures)))
            if model.borrowed.any():
                self.log("    (* = not detected in that bin: shape borrowed from the nearest bin where it is)")
            self.extract_info["flags"] += model.flags
            for f in model.flags:
                self.log("    [warning] " + f)
            if name == self.ref_arm or self.profile_fit is None:
                self.profile_fit = model.anchor
                self.extract_info["profile_chi2red"] = model.anchor.chi2red
            y_lo, y_hi, x_lo, x_hi = model.anchor.window
            shape = arm.flux.shape[1:]
            region = np.zeros(shape, bool)
            region[max(0, y_lo):min(shape[0], y_hi), max(0, x_lo):min(shape[1], x_hi)] = True
            masks = [self.masks[name][ap.id] for ap in self.apertures]
            specs, diag = deblend_chromatic(arm, self.sky[name], model, masks, region, bool(cfg["subtract_background"]),
                                            bool(cfg["deblend_fit_background"]), bool(cfg["correct_noise_correlation"]),
                                            [ap.group or None for ap in self.apertures], min_snr)
            for ap, sp_ in zip(self.apertures, specs):
                out[ap.id][name] = sp_
            diags[name] = diag
            info[name] = dict(edges=[float(x) for x in model.edges], snr=model.snr.round(2).tolist(),
                              borrowed=model.borrowed.tolist(), psf_sigma_pix=[float(x) for x in model.psf_sigma])
            self.log(f"    {name}: chromatic deblend of {len(self.apertures)} components over {diag['n_pix']} spaxels, "
                     f"template condition number {diag['cond']:.1f}")
            if diag["cond"] > 1e4:
                self.extract_info["flags"].append(f"deblend matrix is ill-conditioned in the {name} arm ({diag['cond']:.0f})")
            if progress:
                progress(0.5 + 0.5 * (list(self.arms).index(name) + 1) / len(self.arms), f"deblended {name}")
        self.extract_info["deblend"] = {k: dict(cond=v["cond"], n_pix=v["n_pix"]) for k, v in diags.items()}
        self.extract_info["resid_img"] = {k: v["resid_img"] for k, v in diags.items()}
        self.extract_info["chromatic"] = info
        kinds = {c.ap.id: c.kind for c in self.profile_fit.components}
        for ap in self.apertures:
            self.spectra[ap.id] = ExtractedSpectrum(ap.id, ap.role, ap.group, out[ap.id],
                                                    dict(method="deblend", deblend_method="chromatic", profile=kinds.get(ap.id, "")))

    def _extract_deblend(self, progress: ProgressCB = None) -> None:
        cfg = self.cfg
        if str(cfg.get("deblend_method", "standard")) == "chromatic":
            return self._extract_deblend_chromatic(progress)
        frame_arm, band = self._profile_band()
        arm = self.arms[frame_arm]
        img = white_light(arm, band[0], band[1])
        valid = arm.valid
        # noise of the band image: scatter of the sky box in that image
        y0, y1, x0, x1 = self.sky[frame_arm].box
        sub = img[y0:y1, x0:x1]
        sigma_img = float(1.4826 * np.nanmedian(np.abs(sub - np.nanmedian(sub))))
        if not np.isfinite(sigma_img) or sigma_img <= 0:
            sigma_img = float(np.nanstd(sub)) or 1e-6
        img_sub = img - np.nanmedian(sub)
        psf_sigma = self._psf_sigma(arm)
        aps_frame = [self.arm_aperture(ap, frame_arm) for ap in self.apertures]
        self.log(f"Fitting spatial profiles on the {band[0]:.0f}-{band[1]:.0f} A white-light image of the {frame_arm} arm "
                 f"(PSF sigma {psf_sigma:.2f} pix) ...")
        pfit = fit_profiles(img_sub, valid, aps_frame, psf_sigma, sigma_img, frame_arm, int(cfg["deblend_pad_pix"]),
                            bool(cfg["deblend_fit_background"]))
        self.profile_fit = pfit
        self.extract_info["profile_chi2red"] = pfit.chi2red
        self.extract_info["flags"] += pfit.flags
        for c in pfit.components:
            if c.kind == "sersic":
                p = c.params
                self.log(f"    {c.ap.id:10s} sersic: r_e={p['re']:.2f} pix ({p['re'] * arm.pixscale[1]:.2f}\"), n={p['n']:.2f}, "
                         f"q={p['q']:.2f}, PA={p['pa']:.0f}")
            else:
                self.log(f"    {c.ap.id:10s} {c.kind}")
        self.log(f"    profile fit chi2_red = {pfit.chi2red:.2f}" + ("" if pfit.success else "  [optimiser did not converge]"))
        for f in pfit.flags:
            self.log("    [warning] " + f)
        out: Dict[str, Dict[str, ArmSpectrum]] = {ap.id: {} for ap in self.apertures}
        diags = {}
        for name, a in self.arms.items():
            shape = a.flux.shape[1:]
            templates, shifts = [], []
            for ap, c in zip(self.apertures, pfit.components):
                a_arm, a_fr = self.arm_aperture(ap, name), self.arm_aperture(ap, frame_arm)
                dx, dy = a_arm.x - a_fr.x, a_arm.y - a_fr.y
                sc = arm.pixscale[1] / a.pixscale[1]
                shifts.append((dx, dy))
                templates.append(c.render(shape, dx, dy, sc))
            dx, dy = float(np.mean([t[0] for t in shifts])), float(np.mean([t[1] for t in shifts]))
            masks = [self.masks[name][ap.id] for ap in self.apertures]
            y_lo, y_hi, x_lo, x_hi = pfit.window
            region = np.zeros(shape, bool)
            ys0, ys1 = max(0, int(round(y_lo + dy)) - 0), min(shape[0], int(round(y_hi + dy)))
            xs0, xs1 = max(0, int(round(x_lo + dx)) - 0), min(shape[1], int(round(x_hi + dx)))
            region[ys0:ys1, xs0:xs1] = True
            # regions sharing a group are parts of one object (e.g. an arc): fit them as ONE component so
            # they are never deblended from each other
            specs, diag = deblend(a, self.sky[name], templates, masks, region, bool(cfg["subtract_background"]),
                                  bool(cfg["deblend_fit_background"]), bool(cfg["correct_noise_correlation"]),
                                  groups=[ap.group or None for ap in self.apertures],
                                  weights=list(np.abs(pfit.amplitudes[:len(self.apertures)])))
            for ap, s in zip(self.apertures, specs):
                out[ap.id][name] = s
            diags[name] = diag
            self.log(f"    {name}: deblend of {len(templates)} components over {diag['n_pix']} spaxels, "
                     f"template condition number {diag['cond']:.1f}")
            if diag["cond"] > 1e4:
                self.extract_info["flags"].append(f"deblend matrix is ill-conditioned in the {name} arm ({diag['cond']:.0f})")
                self.log("    [warning] the spatial templates are nearly degenerate -- spectra may be noisy/anticorrelated")
            if progress:
                progress(0.5 + 0.5 * (list(self.arms).index(name) + 1) / len(self.arms), f"deblended {name}")
        self.extract_info["deblend"] = {k: dict(cond=v["cond"], n_pix=v["n_pix"]) for k, v in diags.items()}
        self.extract_info["resid_img"] = {k: v["resid_img"] for k, v in diags.items()}
        for ap in self.apertures:
            self.spectra[ap.id] = ExtractedSpectrum(ap.id, ap.role, ap.group, out[ap.id],
                                                    dict(method="deblend", profile=pfit.components[
                                                        [a.id for a in self.apertures].index(ap.id)].kind))

    def _combine_groups(self) -> None:
        groups: Dict[str, List[str]] = {}
        for sid, sp in list(self.spectra.items()):
            if sp.group and sp.role == "source":
                groups.setdefault(sp.group, []).append(sid)
        for g, members in groups.items():
            if len(members) < 2:
                continue
            arms = {}
            # deblended members of one group are ONE fitted component (scaled copies of each other): their errors are
            # fully correlated, so they are summed, not inverse-variance averaged (that would invent a sqrt(N) gain)
            fused = all(self.spectra[m].meta.get("method") == "deblend" for m in members)
            comb = correlated_sum if fused else inverse_variance_combine
            for name in self.arms:
                arms[name] = comb([self.spectra[m].arms[name] for m in members])
            if not fused and self.masks:
                ref = self.masks.get(self.ref_arm, {})
                for i in range(len(members)):
                    for j in range(i + 1, len(members)):
                        if members[i] in ref and members[j] in ref and overlap_fraction(ref[members[i]], ref[members[j]]) > 0.05:
                            self.log(f"    [warning] group '{g}': '{members[i]}' and '{members[j]}' share spaxels; their noise is "
                                     "not independent, so the combined error bars are optimistic (use extraction_method='deblend')")
            cnt = {a: dict(area=sum(self.spectra[m].meta["counts"][a]["area"] for m in members),
                           touched=sum(self.spectra[m].meta["counts"][a]["touched"] for m in members),
                           inside=sum(self.spectra[m].meta["counts"][a]["inside"] for m in members)) for a in self.arms
                   if all("counts" in self.spectra[m].meta for m in members)}
            sp = ExtractedSpectrum(f"group:{g}", "source", g, arms,
                                   dict(method="correlated-sum" if fused else "ivw-combination", members=members, counts=cnt or None,
                                        snr={a: s.median_snr() for a, s in arms.items()}))
            self.spectra[sp.id] = sp
            ind = ", ".join(f"{m}: " + "/".join(f"{self.spectra[m].meta['snr'][a]:.2f}" for a in self.arms) for m in members)
            self.log(f"  combined images {members} of source group '{g}' (S/N per pixel {ind} -> "
                     + "/".join(f"{sp.meta['snr'][a]:.2f}" for a in self.arms) + ")")

    # ------------------------------------------------------------------ stage 5/6
    def make_engine(self) -> RedshiftEngine:
        self._need("fit", bool(self.spectra))
        aps = {a.id: a for a in self.apertures}
        # group-combined spectra inherit the settings of their first member
        for sid, sp in self.spectra.items():
            if sid not in aps and sp.meta.get("members"):
                first = aps[sp.meta["members"][0]]
                aps[sid] = Aperture(id=sid, role="source", group=sp.group, mode=first.mode,
                                    z_known=first.z_known, z_min=first.z_min, z_max=first.z_max)
        self.engine = RedshiftEngine(self.cfg, self.spectra, aps, self.fwhm, list(self.arms), self.log)
        self.engine.sky_resid_windows = list(self.sky_resid_windows)
        self.engine.lsf_hook = self.lsf_sigma_hook if getattr(self, "lsf_cols", None) else None
        self.engine.results = self.results
        return self.engine

    def fit_all(self, progress: ProgressCB = None) -> Dict[str, ApertureResult]:
        t0 = time.time()
        eng = self.engine or self.make_engine()
        eng.results = self.results
        # members of a combined group are fitted too (independent confirmation); the group entry gets the best S/N
        eng.run_all(progress)
        self.results = eng.results
        self.summarize()
        self.timings["fit"] = time.time() - t0
        return self.results

    def scan(self, aid: str, progress: ProgressCB = None) -> List[ScanResult]:
        eng = self.engine or self.make_engine()
        return eng.scan(aid, progress=progress)

    def fit_aperture(self, aid: str, z_guess: Optional[float] = None, mode: Optional[str] = None, scans=None,
                     progress: ProgressCB = None, force_lines: Optional[Sequence[str]] = None,
                     z_fixed: bool = False) -> ApertureResult:
        """Fit one spectrum.  ``force_lines`` puts those catalogue lines into the line fit at ``z_guess`` even if
        weak; ``z_fixed`` pins the redshift to ``z_guess`` (see :meth:`RedshiftEngine.fit`)."""
        eng = self.engine or self.make_engine()
        eng.results = self.results
        r = eng.fit(aid, z_guess, mode, scans, progress, force_lines=force_lines, z_fixed=z_fixed)
        self.results = eng.results
        self.summarize()
        return r

    # ------------------------------------------------------------------ line maps
    def _map_inputs(self, lam0: float, half: float, arm: Optional[str] = None):
        from . import linemap as lm
        self._need("line map", bool(self.arms))
        name = arm or lm.pick_arm(self.arms, lam0, half)
        if name is None:
            return None
        a = self.arms[name]
        sky = self.sky.get(name)
        use_var = bool(sky is not None and sky.source == "variance_cube" and a.var is not None)
        bg = None if (sky is None or not self.cfg.get("subtract_background", True)) else sky.bg
        return a, (None if sky is None else sky.noise), use_var, bg

    def line_map(self, lam0: float, half: float, side: float = 15.0, gap: float = 3.0,
                 continuum: str = "sidebands", arm: Optional[str] = None, **window_kw):
        """Continuum-subtracted narrow-band map around ``lam0`` (observed air A) from the arm that covers it
        (see :mod:`kcwilensfit.linemap`).  ``window_kw``: ``blue_gap, blue_side, red_gap, red_side, use_blue,
        use_red, mean``.  None if no arm covers the window."""
        from . import linemap as lm
        inp = self._map_inputs(lam0, half, arm)
        if inp is None:
            return None
        a, noise, use_var, bg = inp
        return lm.narrowband_map(a, lam0, half, side, gap, continuum, noise=noise, use_var_cube=use_var, bg=bg, **window_kw)

    def moment_maps(self, lam0: float, half: float, side: float = 15.0, gap: float = 3.0,
                    continuum: str = "sidebands", clip_sigma: float = 1.0, snr_min: float = 3.0,
                    arm: Optional[str] = None, **window_kw):
        """Flux, velocity and dispersion maps of the line at ``lam0`` (see :func:`kcwilensfit.linemap.moment_maps`);
        velocities are relative to ``lam0``.  None if no arm covers the window."""
        from . import linemap as lm
        inp = self._map_inputs(lam0, half, arm)
        if inp is None:
            return None
        a, noise, use_var, bg = inp
        return lm.moment_maps(a, lam0, half, side, gap, continuum, noise=noise, use_var_cube=use_var, bg=bg,
                              clip_sigma=clip_sigma, snr_min=snr_min, **window_kw)

    def refit_with_line_map(self, aid: str, z: Optional[float] = None, half_A: Optional[float] = None,
                            min_snr: float = 2.0, progress: ProgressCB = None) -> dict:
        """Improve a LINE fit by weighting the extraction with the line light itself.

        1. At ``z`` (default: the spectrum's fitted z) build a narrow-band S/N map for every catalogue line that
           the fit detected (or, if none, every emission line that reaches ``min_snr`` summed over the aperture).
        2. Sum those maps (positive part, smoothed) into a spatial weight image and re-extract the aperture
           with it: spaxels carrying line light count more, empty or continuum-only spaxels less.
        3. Re-run the line fit at ``z`` on that spectrum.  It replaces the stored fit ONLY if its line score
           is higher; otherwise the old fit is kept.  The spectra shown and saved stay the ordinary extraction.
        4. Report the spatial coherence of the detected lines (correlation of each line's map with the strongest
           one's inside the aperture): a line whose light sits elsewhere is probably not at this redshift.
        Returns a dict with the outcome (also logged and stored in ``result.detail['line_map_refit']``).
        """
        from . import linemap as lm
        from .lines import LINES, LINES_BY_NAME
        self._need("fit", bool(self.spectra) and bool(self.masks))
        ids = [a.id for a in self.apertures]
        if aid not in ids:
            raise PipelineError(f"'{aid}' is not a single aperture (a combined group cannot be re-extracted with line "
                                f"weights; do it for each member image: {ids})")
        prev = self.results.get(aid)
        if z is None:
            if prev is None or not np.isfinite(prev.z):
                raise PipelineError(f"'{aid}' has no redshift yet: fit it, or pass z")
            z = float(prev.z)
        sp0 = self.spectra[aid]
        fw = max(self.fwhm.values())
        half = float(half_A) if half_A else max(2.5 * fw, 6.0)
        detected = list(prev.detail.get("lines_detected", [])) if prev is not None else []
        pool = [l for l in LINES if (l.name in detected) or (not detected and l.is_emission and l.search)]
        maps, signs, used, snrs = [], [], [], []
        for ln in pool:
            lam_c, span = lm.observed_line_center(ln, z)
            h = max(half, 0.5 * span + 1.5 * fw)
            m = self.line_map(lam_c, h)
            if m is None or not np.isfinite(m.line).any():
                continue
            msk = self.masks[m.arm][aid]
            s_ap = lm.aperture_snr(m, msk) * (1.0 if ln.is_emission else -1.0)
            if np.isfinite(s_ap) and (s_ap >= min_snr or ln.name in detected):
                maps.append(m); signs.append(1.0 if ln.is_emission else -1.0); used.append(ln.name); snrs.append(float(s_ap))
        if not maps:
            raise PipelineError(f"no catalogue line reaches S/N {min_snr:g} in the narrow-band maps of '{aid}' at z={z:.4f}; "
                                "nothing to weight the extraction with")
        cfg = self.cfg
        arms_out = {}
        for name, arm in self.arms.items():
            mine = [(m, sg) for m, sg in zip(maps, signs) if m.arm == name]
            if not mine:
                # no usable line in this arm: use the ordinary spectrum of this arm unchanged
                arms_out[name] = sp0.arms[name].copy()
                continue
            W = lm.weight_image([m for m, _ in mine], [sg for _, sg in mine])
            arms_out[name] = extract_sum(arm, self.sky[name], self.masks[name][aid], W, bool(cfg["subtract_background"]),
                                         bool(cfg["correct_noise_correlation"]))
            reject_spikes(arms_out[name], fwhm_pix=self.fwhm[name] / float(np.median(np.diff(arm.wave))))
        new = ExtractedSpectrum(aid, sp0.role, sp0.group, arms_out, dict(sp0.meta, method="sum, line-map weighted"))
        eng = self.engine or self.make_engine()
        eng.results = self.results
        before = None if prev is None else dict(z=prev.z, z_err=prev.z_err, status=prev.status,
                                                score=prev.detail.get("line_score"),
                                                n_det=len(prev.detail.get("lines_detected", [])))
        orig = eng.spectra[aid]
        eng.spectra[aid] = new
        try:
            r_new = eng.fit(aid, z, "lines", None, progress)
        finally:
            eng.spectra[aid] = orig
        after = dict(z=r_new.z, z_err=r_new.z_err, status=r_new.status, score=r_new.detail.get("line_score"),
                     n_det=len(r_new.detail.get("lines_detected", [])))
        # spatial coherence of the lines detected in the new fit
        coh = []
        det_names = r_new.detail.get("lines_detected", []) or used
        ref_name = max(used, key=lambda n: abs(snrs[used.index(n)])) if used else None
        ref_map = maps[used.index(ref_name)] if ref_name else None
        for n, m in zip(used, maps):
            if n in det_names or n == ref_name:
                msk = self.masks[m.arm][aid]
                c = lm.coherence(m.line, ref_map.line, msk) if (ref_map is not None and m.arm == ref_map.arm) else float("nan")
                coh.append(dict(line=n, arm=m.arm, snr_aperture=snrs[used.index(n)], corr_with_strongest=c))
        # velocity coherence: nebular lines of ONE object share its velocity field, so their aperture-mean velocities
        # (moment-1 maps, relative to the line's position at z) must agree; outflow/resonant lines may legitimately differ
        vel = []
        for n, m, s_ap in zip(used, maps, snrs):
            ln = LINES_BY_NAME[n]
            if ln.kind != "neb" or abs(s_ap) < 3.0:
                continue
            lam_c, span = lm.observed_line_center(ln, z)
            mm = self.moment_maps(lam_c, max(half, 0.5 * span + 1.5 * fw), arm=m.arm)
            av = lm.aperture_velocity(mm, self.masks[m.arm][aid]) if mm is not None else None
            if av is not None:
                vel.append(dict(line=n, **av))
        if len(vel) >= 2:
            ref_v = max(vel, key=lambda r: 1.0 / r["v_err"])
            for r in vel:
                r["dv_vs_reference"] = r["v"] - ref_v["v"]
        better = (after["score"] is not None) and (before is None or before["score"] is None or after["score"] > before["score"])
        out = dict(z=z, lines_used=used, line_snr_in_aperture=snrs, before=before, after=after, adopted_new=bool(better),
                   coherence=coh, reference_line=ref_name, velocity=vel)
        if better:
            r_new.artifacts["lw_spectrum"] = new
            r_new.detail["line_map_refit"] = out
            r_new.notes.append(f"line fit made on a spectrum re-extracted with line-map weights from {', '.join(used)} "
                               f"(line score {before['score'] if before and before['score'] is not None else float('nan'):.1f} -> {after['score']:.1f})")
            self.results[aid] = r_new
        else:
            self.results[aid] = prev if prev is not None else r_new
            if prev is not None:
                prev.detail["line_map_refit"] = out
                prev.notes.append("line-map weighted re-extraction did not raise the line score; original fit kept")
        if len(vel) >= 2:
            ref_v = max(vel, key=lambda r: 1.0 / r["v_err"])
            for r in vel:
                if r is not ref_v and abs(r["dv_vs_reference"]) > max(150.0, 3.0 * np.hypot(r["v_err"], ref_v["v_err"])):
                    self.results[aid].flags.append(
                        f"{r['line']} is at {r['dv_vs_reference']:+.0f} km/s from {ref_v['line']} in the velocity maps: nebular lines of one "
                        "object should agree; check the identification or a blend")
        for c in coh:
            if np.isfinite(c["corr_with_strongest"]) and c["corr_with_strongest"] < 0.2 and c["line"] != ref_name:
                self.results[aid].flags.append(
                    f"{c['line']} is spatially inconsistent with {ref_name} (map correlation {c['corr_with_strongest']:.2f} inside "
                    f"the aperture): it may be a different line or an interloper")
        self.summarize()
        self.log(f"[{aid}] line-map weighted refit at z={z:.5f}: lines {', '.join(used)}; line score "
                 f"{(before or {}).get('score')} -> {after['score']}; {'NEW fit adopted' if better else 'old fit kept'}")
        return out

    def restore_fits(self, saved: Dict[str, dict], progress: ProgressCB = None) -> List[str]:
        """Re-fit every spectrum that has a usable redshift in ``saved`` (the ``results`` block of a
        previous ``results.json``), starting from that redshift. Fits are recomputed from the current
        data and settings, not copied, so they always match what is on screen. Returns log lines."""
        notes: List[str] = []
        todo = [(k, v) for k, v in saved.items()
                if isinstance(v, dict) and v.get("z") is not None and v.get("status") not in ("none", "skip")]
        for i, (aid, v) in enumerate(todo):
            if aid not in self.spectra:
                notes.append(f"{aid}: not among the current spectra -- not restored")
                continue
            mode = v.get("mode") or v.get("method")
            mode = mode if mode in ("continuum", "lines", "both") else None
            if progress:
                progress(i / max(len(todo), 1), f"re-fitting {aid}")
            try:
                r = self.fit_aperture(aid, float(v["z"]), mode)
                notes.append(f"{aid}: restored at z = {float(v['z']):.5f} -> z = {r.z:.5f} ({r.status})"
                             if r.z is not None else f"{aid}: re-fit from z = {float(v['z']):.5f} found nothing")
            except Exception as e:
                notes.append(f"{aid}: re-fit failed ({type(e).__name__}: {e})")
        return notes

    def _psf_sigma(self, arm) -> float:
        fw = self.seeing_fwhm()
        self.log(f"Seeing FWHM {fw:.2f}\" ({self.seeing_source})")
        return fw / arm.pixscale[1] * FWHM2SIG

    def measure_seeing(self):
        """Fit the compact sources in each arm's white-light image; returns (fwhm or None, message). Cached.
        The full candidate list per arm is kept in ``seeing_detail`` and logged once, so the sources that set the
        value can be checked by eye (``plotting.fig_seeing``)."""
        from .seeing import measure_seeing
        if self._seeing_meas is not None:
            return self._seeing_meas
        vals, msgs = [], []
        psf_xy = [(a.x, a.y) for a in self.apertures if a.profile == "psf"]
        named = parse_xy_list(self.cfg.get("seeing_stars", ""))
        self.seeing_detail = {}
        for name, arm in self.arms.items():
            img = self.whitelight[name]
            noise = None
            if name in self.sky:
                y0, y1, x0, x1 = self.sky[name].box
                seg = img[y0:y1, x0:x1]
                noise = float(1.4826 * np.nanmedian(np.abs(seg - np.nanmedian(seg))))
            xy = [self._to_arm_xy(x, y, name) for x, y in psf_xy] if psf_xy else []
            stars = [self._to_arm_xy(x, y, name) for x, y in named] if named else None
            m = measure_seeing(img, arm.valid, arm.pixscale[1], noise, xy, stars=stars)
            self.seeing_detail[name] = m
            msgs.append(f"{name}: {m.message}")
            self.log(f"Seeing candidates, {name} arm ({'named stars only' if named else 'automatic search'}):")
            for k, f in enumerate(m.fits, 1):
                verdict = ("USED" if f.used else "clean") if f.accepted else f"rejected: {f.why}"
                self.log(f"    #{k} ({f.x:.1f}, {f.y:.1f}) [{f.origin}]  FWHM {f.fwhm_arcsec:.2f}\"  peak S/N {f.snr:.0f}  {verdict}")
            if m.fwhm_arcsec is not None:
                vals.append(m.fwhm_arcsec)
        if not named and self.cfg.get("seeing_mode") == "measure":
            self.log("    (the search cannot tell stars from compact galaxies or arc clumps; confirm the USED sources "
                     "in the Seeing tab / figures/00_seeing.png, or list them in 'PSF stars')")
        self._seeing_meas = (float(np.median(vals)) if vals else None, "; ".join(msgs))
        return self._seeing_meas

    def _to_arm_xy(self, x: float, y: float, arm: str) -> Tuple[float, float]:
        """Blue-grid pixel -> pixel of ``arm`` (identity when the registration is the identity)."""
        try:
            dx, dy, sc = self._frame_shift(self.ref_arm, arm)
            return x * sc + dx, y * sc + dy
        except Exception:
            return x, y

    def seeing_fwhm(self) -> float:
        """PSF FWHM [arcsec] for the spatial profiles, following ``seeing_mode`` (see schema)."""
        mode = self.cfg.get("seeing_mode", "default")
        v = float(self.cfg.get("seeing_fwhm_arcsec") or 0.0)
        if mode == "manual" and v > 0:
            self.seeing_source = f"typed value {v:.2f}\""
            return v
        if mode == "measure" and self.arms:
            fw, msg = self.measure_seeing()
            if fw is not None:
                self.seeing_source = f"measured from the data ({msg})"
                return fw
            self.seeing_source = f"measurement failed ({msg}); default used"
        hdr = [a.seeing_arcsec for a in self.arms.values() if a.seeing_arcsec]
        if hdr:
            self.seeing_source = self.seeing_source if mode == "measure" else "cube header"
            return float(np.median(hdr))
        if mode == "manual":
            self.seeing_source = "default 1.0\" (manual mode but no value typed)"
        elif mode != "measure":
            self.seeing_source = "default 1.0\""
        return 1.0

    def clear_fit(self, aid: str) -> bool:
        """Discard the recorded fit of one spectrum (in place, so the engine sees it too)."""
        found = self.results.pop(aid, None) is not None
        self.summarize()
        return found

    def audit_noise(self) -> dict:
        """Compare predicted spectrum errors with the scatter of empty apertures (see :mod:`kcwilensfit.audit`)."""
        from .audit import audit_noise
        self._need("noise audit", bool(self.spectra))
        return audit_noise(self)

    def aperture_context(self, aid: str) -> Optional[dict]:
        """Everything needed to interpret a velocity dispersion physically: the aperture it was measured in, the seeing,
        the instrumental resolution it was corrected for, and how the spectrum was extracted.  A lens model must use the
        SAME aperture and seeing; the sigma is the light-weighted dispersion inside this aperture (blurred by the seeing),
        with NO aperture correction to a standard radius."""
        ap = next((a for a in self.apertures if a.id == aid), None)
        sp = self.spectra.get(aid)
        if ap is None or sp is None or not self.arms:
            return None
        ref = self.arms[self.ref_arm]
        ps = float(ref.pixscale[1])
        cnt = (sp.meta.get("counts") or {}).get(self.ref_arm, {})
        area_pix = float(cnt.get("area", float("nan")))
        area_as2 = area_pix * ref.pix_area if np.isfinite(area_pix) else float("nan")
        ctx = dict(
            ap_shape=ap.shape, ap_x_pix=float(ap.x), ap_y_pix=float(ap.y), ap_a_arcsec=float(ap.a * ps), ap_b_arcsec=float(ap.b * ps),
            ap_angle_deg=float(ap.angle), ap_area_spaxels=area_pix, ap_area_arcsec2=area_as2,
            ap_equiv_radius_arcsec=float(np.sqrt(area_as2 / np.pi)) if np.isfinite(area_as2) else float("nan"),
            ap_ra_deg=float(ap.ra) if ap.ra is not None else float("nan"), ap_dec_deg=float(ap.dec) if ap.dec is not None else float("nan"),
            pixscale_arcsec=ps, ref_arm=self.ref_arm,
            seeing_fwhm_arcsec=float(self.seeing_fwhm()), seeing_source=str(getattr(self, "seeing_source", "")),
            extraction_method=str(self.cfg.get("extraction_method")), deblend_method=str(sp.meta.get("deblend_method", self.cfg.get("deblend_method", "standard")) if sp.meta.get("method") == "deblend" else ""),
            spatial_profile=str(sp.meta.get("profile", "")),
        )
        if self.profile_fit is not None:
            for c in self.profile_fit.components:
                if c.ap.id == aid and c.kind == "sersic":
                    ctx.update(profile_re_arcsec=float(c.params["re"] * ps), profile_n=float(c.params["n"]),
                               profile_q=float(c.params["q"]), profile_pa_deg=float(c.params["pa"]))
        for name, arm in self.arms.items():
            typed = float(self.cfg.get(f"{name}_fwhm_A", 0.0) or 0.0)
            how = ("typed by the user" if typed > 0 else
                   ("measured from sky lines" if self.lsf_info.get(name, {}).get("measured") else
                    f"nominal table {arm.grating}/{arm.slicer} R={arm.resolving_power:.0f}"))
            lam = float(arm.central_wave)
            ctx[f"fwhm_inst_{name}_A"] = float(arm.fwhm_A)
            ctx[f"sigma_inst_{name}_kms"] = float(C_KMS * arm.fwhm_A * FWHM2SIG / lam)
            ctx[f"fwhm_inst_{name}_source"] = how
        return ctx

    def attach_aperture_context(self) -> None:
        for aid, r in self.results.items():
            try:
                c = self.aperture_context(aid)
            except Exception:
                c = None
            if c:
                r.detail["aperture_context"] = c

    def summarize(self) -> None:
        self.attach_aperture_context()
        if self.engine is None:
            return
        self.system_rows, self.system_messages = self.engine.system_checks()

    # ------------------------------------------------------------------ everything
    def run_all(self, progress: ProgressCB = None, save: bool = True) -> Dict[str, ApertureResult]:
        def sub(lo, hi):
            return (lambda f, m: progress(lo + (hi - lo) * f, m)) if progress else None
        self.load(sub(0.0, 0.1))
        self.estimate_sky()
        if not self.apertures:
            aps = self.cfg.get("apertures") or []
            if not aps and self.cfg.get("region_file"):
                new, warns = self.apertures_from_regions(self.cfg["region_file"])
                for w in warns:
                    self.log("[region file] " + w)
                from . import grouping as GR
                props = GR.detect_groups(new)
                rows = [a.to_dict() for a in new]
                if props and self.cfg.get("auto_group_regions"):
                    GR.apply_groups(rows, props)
                    for p in props:
                        self.log(f"[groups] auto-grouped '{p.name}' = {', '.join(p.members)} ({p.reason})")
                elif props:
                    for p in props:
                        self.log(f"[groups] possible group '{p.name}' = {', '.join(p.members)} ({p.reason}); NOT applied - set "
                                 "auto_group_regions or give them a 'group' in the config if they are one source.")
                aps = rows
                self.log("[note] roles were not specified in the region file: every aperture defaults to 'source' unless "
                         "its label contains 'defl'/'lens'. Edit the config to set roles before trusting the results.")
            if not aps:
                raise PipelineError("No apertures defined. Add them to the config ('apertures') or give a region_file.")
            self.set_apertures(aps)
        self.extract(sub(0.1, 0.2))
        self.fit_all(sub(0.2, 0.95))
        if save:
            from .report import save_outputs
            save_outputs(self, progress=sub(0.95, 1.0))
        if progress:
            progress(1.0, "done")
        return self.results
