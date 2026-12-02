"""The 'Line maps' tab: step a narrow-band window through the cube and see ONE line's light, velocity and width.

Sliders set the line centre (observed air Angstrom), the half-width of the line window and the two continuum
windows (each with its own gap and width, either can be switched off).  Map types: the continuum-subtracted line
flux, or moment maps (velocity = moment 1, dispersion = moment 2, or all three at once); see
:mod:`kcwilensfit.linemap`.  The spectrum panel shows where the windows sit.  Nothing is fitted here; the buttons
hand the line to the force-fit controls or re-fit with line-map weights.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.figure import Figure

from .. import linemap as LM
from .. import plotting as P
from ..lines import LINES, LINES_BY_NAME
from .tooltips import add_tip
from .widgets import GREY, FigureFrame, ScrollFrame, remember_dir, start_dir

CUSTOM = "(free wavelength)"
AUTO_ARM = "auto"
MAP_TYPES = ("line flux", "velocity (moment 1)", "dispersion (moment 2)", "all: flux + velocity + dispersion")


class LineMapTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self._job = None
        self._last = None                  # LineMap or MomentMaps shown
        self._range = None
        self._layout = None                # (image shape, number of image panels)
        self._artists = []
        left = ttk.Frame(self, width=490)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)
        sf = ScrollFrame(left)
        sf.pack(fill="both", expand=True)
        self._controls(sf.inner)
        self.frame = FigureFrame(right)
        self.frame.pack(fill="both", expand=True)
        self.frame.clear("Load the cubes (Data tab), then move the wavelength slider.")

    # ------------------------------------------------------------------ controls
    def _controls(self, f):
        ttk.Label(f, foreground=GREY, wraplength=450, justify="left", text=
                  "Isolate one line: the image is the sum over the line window minus a continuum taken from windows on either side "
                  "(like QFitsView's line map, per spaxel, with errors). Step through the cube with the wavelength slider or the "
                  "arrows, or pick a catalogue line and a redshift to jump to it. Moment maps give the line's velocity (moment 1) and "
                  "width (moment 2) in every spaxel where its flux is detected.").pack(anchor="w", padx=8, pady=6)
        r = ttk.Frame(f); r.pack(fill="x", padx=6, pady=2)
        ttk.Label(r, text="Line:").pack(side="left")
        self.line = tk.StringVar(value=CUSTOM)
        cb = ttk.Combobox(r, textvariable=self.line, values=[CUSTOM] + [l.name for l in LINES], state="readonly", width=20)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.goto_line())
        ttk.Label(r, text="z:").pack(side="left", padx=(8, 0))
        self.z = tk.StringVar()
        ze = ttk.Entry(r, textvariable=self.z, width=9); ze.pack(side="left", padx=2)
        ze.bind("<Return>", lambda e: self.goto_line())
        ttk.Button(r, text="z from fit", width=9, command=self.z_from_fit).pack(side="left", padx=2)
        ra = ttk.Frame(f); ra.pack(fill="x", padx=6, pady=2)
        ttk.Label(ra, text="Cube:").pack(side="left")
        self.arm_var = tk.StringVar(value=AUTO_ARM)
        self.arm_cb = ttk.Combobox(ra, textvariable=self.arm_var, values=[AUTO_ARM], state="readonly", width=10)
        self.arm_cb.pack(side="left", padx=4)
        self.arm_cb.bind("<<ComboboxSelected>>", lambda e: self.arm_changed())
        add_tip(self.arm_cb, "Which cube to build the map from. 'auto' uses whichever arm covers the most of the line "
                             "window (blue wins ties). Pick 'red' to step through the red cube; the wavelength slider then "
                             "runs over that cube's range.")

        ttk.Label(f, text="Line centre (observed, air Å)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", padx=8, pady=(8, 0))
        self.lam_var = tk.DoubleVar(value=5000.0)
        self.lam = tk.Scale(f, orient="horizontal", from_=3500, to=9000, resolution=1.0, length=440, variable=self.lam_var,
                            showvalue=False, command=lambda v: self.changed())
        self.lam.pack(padx=8)
        r2 = ttk.Frame(f); r2.pack(fill="x", padx=6)
        for txt, st in (("◀◀", -10), ("◀", -1), ("▶", 1), ("▶▶", 10)):
            ttk.Button(r2, text=txt, width=3, command=lambda s=st: self.step(s)).pack(side="left", padx=1)
        self.lam_txt = tk.StringVar()
        le = ttk.Entry(r2, textvariable=self.lam_txt, width=10); le.pack(side="left", padx=8)
        le.bind("<Return>", lambda e: self.set_lam(self._float(self.lam_txt.get(), self.lam_var.get())))
        ttk.Label(r2, text="Å", foreground=GREY).pack(side="left")

        self.half = self._slider(f, "Line half-width [Å]", 0.5, 40.0, 0.5, 6.0)

        # ---- continuum
        box = ttk.LabelFrame(f, text="Continuum")
        box.pack(fill="x", padx=6, pady=(8, 2))
        r3 = ttk.Frame(box); r3.pack(fill="x", padx=4, pady=2)
        ttk.Label(r3, text="Model:").pack(side="left")
        self.cont = tk.StringVar(value="sidebands")
        c1 = ttk.Combobox(r3, textvariable=self.cont, values=list(LM.CONTINUUM_MODES), state="readonly", width=10)
        c1.pack(side="left", padx=4)
        c1.bind("<<ComboboxSelected>>", lambda e: self.changed())
        ttk.Label(r3, foreground=GREY, text="sidebands = windows below; fit = line through the outer 10 % of the line window "
                                            "(QFitsView script; use a wide line window)", wraplength=330, justify="left").pack(side="left", padx=4)
        self.use_b, self.use_r, self.lock = tk.BooleanVar(value=True), tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        rb = ttk.Frame(box); rb.pack(fill="x", padx=4)
        ttk.Checkbutton(rb, text="use blue window", variable=self.use_b, command=self.changed).pack(side="left")
        ttk.Checkbutton(rb, text="use red window", variable=self.use_r, command=self.changed).pack(side="left", padx=8)
        ttk.Checkbutton(rb, text="red = blue (symmetric)", variable=self.lock, command=self.changed).pack(side="left", padx=8)
        self.bgap = self._slider(box, "Blue window: gap to the line window [Å]", 0.0, 30.0, 0.5, 3.0)
        self.bside = self._slider(box, "Blue window: width [Å]", 3.0, 80.0, 1.0, 15.0)
        self.rgap = self._slider(box, "Red window: gap to the line window [Å]", 0.0, 30.0, 0.5, 3.0)
        self.rside = self._slider(box, "Red window: width [Å]", 3.0, 80.0, 1.0, 15.0)

        # ---- map type
        box2 = ttk.LabelFrame(f, text="Map")
        box2.pack(fill="x", padx=6, pady=(8, 2))
        r4 = ttk.Frame(box2); r4.pack(fill="x", padx=4, pady=2)
        ttk.Label(r4, text="Show:").pack(side="left")
        self.mtype = tk.StringVar(value=MAP_TYPES[0])
        c2 = ttk.Combobox(r4, textvariable=self.mtype, values=list(MAP_TYPES), state="readonly", width=32)
        c2.pack(side="left", padx=4)
        c2.bind("<<ComboboxSelected>>", lambda e: self.changed())
        r5 = ttk.Frame(box2); r5.pack(fill="x", padx=4, pady=2)
        ttk.Label(r5, text="Line flux units:").pack(side="left")
        self.units = tk.StringVar(value="sum (flux × Å)")
        c3 = ttk.Combobox(r5, textvariable=self.units, values=["sum (flux × Å)", "mean (flux; QFitsView units)"], state="readonly", width=24)
        c3.pack(side="left", padx=4)
        c3.bind("<<ComboboxSelected>>", lambda e: self.changed())
        ttk.Label(r5, text="Normalise:").pack(side="left", padx=(8, 0))
        self.norm = tk.StringVar(value="peak = 1")
        c4 = ttk.Combobox(r5, textvariable=self.norm, values=list(LM.NORM_MODES), state="readonly", width=10)
        c4.pack(side="left", padx=4)
        c4.bind("<<ComboboxSelected>>", lambda e: self.changed())
        r6 = ttk.Frame(box2); r6.pack(fill="x", padx=4, pady=2)
        self.clip, self.snrmin = tk.StringVar(value="1.0"), tk.StringVar(value="3.0")
        ttk.Label(r6, text="Moments: clip channels below").pack(side="left")
        e1 = ttk.Entry(r6, textvariable=self.clip, width=5); e1.pack(side="left", padx=3)
        ttk.Label(r6, text="σ; show spaxels with S/N ≥").pack(side="left")
        e2 = ttk.Entry(r6, textvariable=self.snrmin, width=5); e2.pack(side="left", padx=3)
        for e in (e1, e2):
            e.bind("<Return>", lambda ev: self.changed())
        r7 = ttk.Frame(box2); r7.pack(fill="x", padx=4, pady=2)
        ttk.Label(r7, text="Display clip, percentiles:").pack(side="left")
        self.plo, self.phi = tk.StringVar(value="1"), tk.StringVar(value="99.5")
        for v in (self.plo, self.phi):
            e = ttk.Entry(r7, textvariable=v, width=6); e.pack(side="left", padx=3)
            e.bind("<Return>", lambda ev: self.changed())
        ttk.Label(r7, text="Spectrum panel:").pack(side="left", padx=(8, 0))
        self.src = tk.StringVar(value="selected spectrum")
        c5 = ttk.Combobox(r7, textvariable=self.src, values=["selected spectrum", "whole-field mean"], state="readonly", width=16)
        c5.pack(side="left", padx=3)
        c5.bind("<<ComboboxSelected>>", lambda e: self.changed())

        self.info = ttk.Label(f, text="", foreground="#0b5394", wraplength=450, justify="left")
        self.info.pack(anchor="w", padx=8, pady=6)
        b = ttk.Frame(f); b.pack(fill="x", padx=4)
        ttk.Button(b, text="Save map (FITS)…", command=self.save).pack(side="left", padx=3, pady=2)
        ttk.Button(b, text="Send line + λ to force-fit boxes", command=self.send_to_fit).pack(side="left", padx=3)
        b2 = ttk.Frame(f); b2.pack(fill="x", padx=4)
        ttk.Button(b2, text="Refit selected spectrum with line-map weights", command=self.refit).pack(side="left", padx=3, pady=2)
        ttk.Label(f, foreground=GREY, wraplength=450, justify="left", text=
                  "‘Refit … with line-map weights’ re-extracts the spectrum chosen on the Redshift tab using the S/N maps of the lines "
                  "it detected (or all emission lines that reach S/N 2 in the aperture) as spatial weights, re-runs the line fit at "
                  "that z, keeps it only if the line score rises, checks that the lines come from the same place on the sky and that "
                  "the nebular lines share one velocity.").pack(anchor="w", padx=8, pady=4)

    def _slider(self, parent, label, lo, hi, res, val):
        ttk.Label(parent, text=label, font=("TkDefaultFont", 9, "bold")).pack(anchor="w", padx=8, pady=(4, 0))
        v = tk.DoubleVar(value=val)
        s = tk.Scale(parent, orient="horizontal", from_=lo, to=hi, resolution=res, length=420, variable=v,
                     command=lambda _v: self.changed())
        s.pack(padx=8)
        return v

    @staticmethod
    def _float(txt, default):
        try:
            return float(str(txt).strip())
        except ValueError:
            return default

    # ------------------------------------------------------------------ state
    def _arm_choice(self):
        """Arm name selected in the Cube box, or None for auto."""
        a = self.arm_var.get()
        return a if a in self.app.pipe.arms else None

    def _active_arms(self):
        arms = self.app.pipe.arms
        a = self._arm_choice()
        return {a: arms[a]} if a else dict(arms)

    def arm_changed(self):
        self._range = None
        self.configure_range()

    def configure_range(self):
        """Set the wavelength slider to the coverage of the loaded cube(s) (or of the chosen arm)."""
        all_arms = self.app.pipe.arms
        if not all_arms:
            return
        names = [AUTO_ARM] + sorted(all_arms, key=lambda n: float(all_arms[n].wave.min()))
        if list(self.arm_cb.cget("values")) != names:
            self.arm_cb.configure(values=names)
        if self.arm_var.get() not in names:
            self.arm_var.set(AUTO_ARM)
        arms = self._active_arms()
        lo = min(float(a.wave.min()) for a in arms.values())
        hi = max(float(a.wave.max()) for a in arms.values())
        dl = min(float(np.median(np.diff(a.wave))) for a in arms.values())
        key = (lo, hi, dl)
        if key == self._range:
            return
        self._range = key
        self.lam.configure(from_=lo, to=hi, resolution=max(round(dl, 3), 0.01))
        if not (lo <= self.lam_var.get() <= hi):
            self.lam_var.set(round(0.5 * (lo + hi), 1))
        fw = max(a.fwhm_A for a in arms.values())
        self.half.set(max(1.0, round(2.5 * fw * 2) / 2))
        self._layout = None
        self.changed()

    def set_lam(self, lam):
        self.lam_var.set(float(lam))
        self.changed()

    def step(self, n):
        arms = self._active_arms()
        dl = min(float(np.median(np.diff(a.wave))) for a in arms.values()) if arms else 1.0
        self.set_lam(self.lam_var.get() + n * dl)

    def z_from_fit(self):
        r = self.app.pipe.results.get(self.app.fit_target.get())
        if r is None or not np.isfinite(r.z):
            messagebox.showinfo("No fit", "The spectrum selected on the Redshift tab has no fitted redshift yet.")
            return
        self.z.set(f"{r.z:.5f}")
        self.goto_line()

    def goto_line(self):
        name = self.line.get()
        z = self._float(self.z.get(), None)
        if name == CUSTOM or z is None:
            return
        lam, span = LM.observed_line_center(LINES_BY_NAME[name], z)
        fw = max([a.fwhm_A for a in self.app.pipe.arms.values()] or [3.0])
        self.half.set(max(self.half.get(), round((0.5 * span + 1.5 * fw) * 2) / 2))
        self.set_lam(lam)

    def changed(self):
        if self._job is not None:
            self.after_cancel(self._job)
        self._job = self.after(60, self.update_view)

    def window_kwargs(self) -> dict:
        """Continuum-window settings for ``Pipeline.line_map`` / ``moment_maps``."""
        bgap, bside = float(self.bgap.get()), float(self.bside.get())
        rgap, rside = (bgap, bside) if self.lock.get() else (float(self.rgap.get()), float(self.rside.get()))
        return dict(blue_gap=bgap, blue_side=bside, red_gap=rgap, red_side=rside,
                    use_blue=bool(self.use_b.get()), use_red=bool(self.use_r.get()))

    # ------------------------------------------------------------------ drawing
    def _build_fig(self, shape, npanel):
        fig = Figure(figsize=(12, 5.2 if npanel == 1 else 7.2), constrained_layout=True)
        if npanel == 1:
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15])
            axes = [fig.add_subplot(gs[0, 0])]
            self.ax_spec = fig.add_subplot(gs[0, 1])
        else:
            gs = fig.add_gridspec(2, npanel, height_ratios=[1.25, 1])
            axes = [fig.add_subplot(gs[0, i]) for i in range(npanel)]
            self.ax_spec = fig.add_subplot(gs[1, :])
        self.axes_img, self.imgs, self.cbs = axes, [], []
        for ax in axes:
            im = ax.imshow(np.zeros(shape), origin="lower", cmap="inferno")
            self.imgs.append(im)
            self.cbs.append(fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02))
        self.fig = fig
        self.frame.show(fig)
        self._artists = []
        self._layout = (shape, npanel)

    @staticmethod
    def _clim(img, lo_p, hi_p, symmetric=False, zero_floor=False):
        fin = img[np.isfinite(img)]
        if fin.size == 0:
            return 0.0, 1.0
        lo, hi = np.percentile(fin, lo_p), np.percentile(fin, hi_p)
        if symmetric:
            m = max(abs(lo), abs(hi), 1e-30)
            return -m, m
        if zero_floor:
            lo = min(lo, 0.0)
        return lo, (hi if hi > lo else lo + 1e-30)

    def _panels(self, pipe, lam0, half):
        """Compute the maps for the chosen type: returns (map object, [(image, label, cmap, symmetric, zero_floor)])."""
        kw = self.window_kwargs()
        side, gap = kw["blue_side"], kw["blue_gap"]
        mtype = self.mtype.get()
        cont = self.cont.get()
        if mtype == MAP_TYPES[0]:
            m = pipe.line_map(lam0, half, side, gap, cont, arm=self._arm_choice(), mean=self.units.get().startswith("mean"), **kw)
            if m is None:
                return None, []
            img, label = LM.normalise(m.line, self.norm.get(), m.snr, m.units)
            return m, [(img, label, "inferno", False, False)]
        mm = pipe.moment_maps(lam0, half, side, gap, cont, self._float(self.clip.get(), 1.0),
                              self._float(self.snrmin.get(), 3.0), arm=self._arm_choice(), **kw)
        if mm is None:
            return None, []
        flux, flab = LM.normalise(mm.m0, self.norm.get(), mm.snr, "line flux × Å")
        vel = (mm.v, f"v [km/s] rel. to {mm.lam0:.1f} Å", "RdBu_r", True, False)
        disp = (mm.sigma_kms, f"σ [km/s], instr. {mm.inst_sigma_kms:.0f} removed", "viridis", False, True)
        if mtype == MAP_TYPES[1]:
            return mm, [vel]
        if mtype == MAP_TYPES[2]:
            return mm, [disp]
        return mm, [(flux, flab, "inferno", False, False), vel, disp]

    def update_view(self):
        self._job = None
        pipe = self.app.pipe
        if not pipe.arms:
            return
        if self._range is None:
            self.configure_range()
            return
        lam0, half = float(self.lam_var.get()), float(self.half.get())
        self.lam_txt.set(f"{lam0:.1f}")
        m, panels = self._panels(pipe, lam0, half)
        if m is None:
            self.info.configure(text="No cube covers this window.")
            return
        shape = m.line.shape if hasattr(m, "line") else m.m0.shape
        if self._layout != (shape, len(panels)) or self.frame.canvas is None:
            self._build_fig(shape, len(panels))
        self._last = m
        lo_p, hi_p = self._float(self.plo.get(), 1.0), self._float(self.phi.get(), 99.5)
        for im, cb, ax, (img, label, cmap, sym, zf) in zip(self.imgs, self.cbs, self.axes_img, panels):
            lo, hi = self._clim(img, lo_p, hi_p, sym, zf)
            if self.norm.get() == "S/N" and not sym and not zf:
                lo = min(lo, -3.0)
            im.set_data(img)
            im.set_extent((-.5, img.shape[1] - .5, -.5, img.shape[0] - .5))
            im.set_cmap(cmap)
            im.set_clim(lo, hi)
            cb.set_label(label, fontsize=7)
        for a in self._artists:
            try:
                a.remove()
            except Exception:
                pass
        self._artists = []
        aid = self.app.fit_target.get()
        mine = {a.id for a in P._spectrum_apertures(pipe, aid)} if aid in pipe.spectra else set()
        ys, xs = np.nonzero(pipe.arms[m.arm].valid)
        for ax in self.axes_img:
            before = list(ax.patches) + list(ax.texts)
            for ap in pipe.apertures:
                P.draw_aperture(ax, pipe.arm_aperture(ap, m.arm), color="white" if ap.id in mine else None,
                                label=ap.id in mine, lw=2.0 if ap.id in mine else 0.9)
            self._artists += [p for p in list(ax.patches) + list(ax.texts) if p not in before]
            ax.set_xlim(xs.min() - 3, xs.max() + 3); ax.set_ylim(ys.min() - 3, ys.max() + 3)
        titles = ("flux", "velocity", "dispersion") if len(panels) == 3 else (self.mtype.get().split(" (")[0],)
        for ax, t in zip(self.axes_img, titles):
            ax.set_title(f"{m.arm} {lam0:.1f} Å ± {half:g}: {t}", fontsize=8)
        self._draw_spectrum(m, aid)
        txt = "; ".join(m.notes)
        if aid in pipe.spectra:
            mu = P.mask_union(pipe, aid, m.arm)
            if mu is not None:
                msk = mu[1]
                if hasattr(m, "line"):
                    lm_ = m
                    s = LM.aperture_snr(lm_, msk)
                    sel = (msk > 0.01) & np.isfinite(lm_.line)
                    txt = (f"{aid}: line {float(np.sum(msk[sel] * lm_.line[sel])):.3g} ({lm_.units}), S/N {s:.1f} summed over its "
                           "aperture (spaxels counted as independent: optimistic).  " + txt)
                else:
                    av = LM.aperture_velocity(m, msk)
                    txt = (f"{aid}: mean velocity {av['v']:+.0f} ± {av['v_err']:.0f} km/s (rms between spaxels {av['rms']:.0f}, "
                           f"{av['n']} spaxels with S/N ≥ {m.snr_min:g})  " if av else
                           f"{aid}: fewer than 3 spaxels of its aperture have S/N ≥ {m.snr_min:g}  ") + txt
        self.info.configure(text=txt)
        self.frame.canvas.draw_idle()

    def _draw_spectrum(self, m, aid):
        ax = self.ax_spec
        ax.clear()
        pipe = self.app.pipe
        arm = pipe.arms[m.arm]
        kw = self.window_kwargs()
        reach = m.half + max(kw["blue_gap"] + kw["blue_side"], kw["red_gap"] + kw["red_side"]) + 40.0
        lo, hi = m.lam0 - reach, m.lam0 + reach
        sel = (arm.wave >= lo) & (arm.wave <= hi)
        if self.src.get() == "selected spectrum" and aid in pipe.spectra and m.arm in pipe.spectra[aid].arms:
            s = pipe.spectra[aid].arms[m.arm]
            k = (s.wave >= lo) & (s.wave <= hi)
            w, f = s.wave[k], s.flux[k]
            ttl = f"spectrum of {aid}"
        else:
            w = arm.wave[sel]
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    f = np.nanmean(arm.flux[sel][:, arm.valid], axis=1)
            ttl = "mean over the whole field of view"
        ax.step(w, f, where="mid", color="k", lw=0.7)
        wl = m.windows.get("line")
        if wl:
            ax.axvspan(wl[0], wl[1], color="tab:green", alpha=0.25, label="line window")
        labelled = False
        for k in ("blue", "red"):
            if k in m.windows:
                ax.axvspan(*m.windows[k], color="0.6", alpha=0.3, label=None if labelled else "continuum")
                labelled = True
        ax.axvline(m.lam0, color="tab:green", ls=":", lw=0.8)
        z = self._float(self.z.get(), None)
        if z is not None and self.line.get() != CUSTOM:
            for lam in LM.observed_wavelengths_air(LINES_BY_NAME[self.line.get()], z):
                ax.axvline(lam, color="tab:blue", ls="--", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("observed wavelength (air) [Å]")
        ax.legend(fontsize=7, loc="upper right")
        fin = f[np.isfinite(f)]
        if fin.size:
            yl = P.robust_ylim(fin)
            if yl:
                ax.set_ylim(*yl)

    # ------------------------------------------------------------------ actions
    def save(self):
        m = self._last
        if m is None:
            messagebox.showinfo("Nothing yet", "Load the cubes and choose a line window first.")
            return
        pipe = self.app.pipe
        name = (pipe.cfg.get("target_name") or "target").replace(" ", "_")
        tag = self.line.get().replace(" ", "_") if self.line.get() != CUSTOM else f"{m.lam0:.0f}A"
        kind = "linemap" if hasattr(m, "line") else "moments"
        p = filedialog.asksaveasfilename(title="Save map", defaultextension=".fits", initialdir=start_dir(),
                                         initialfile=f"{name}_{kind}_{tag}.fits", filetypes=[("FITS", "*.fits")])
        if not p:
            return
        remember_dir(p)
        z = self._float(self.z.get(), None)
        line = "" if self.line.get() == CUSTOM else self.line.get()
        if hasattr(m, "line"):
            LM.save_fits(m, p, pipe.arms[m.arm].wcs, line, z)
        else:
            LM.save_moments_fits(m, p, pipe.arms[m.arm].wcs, line, z)
        self.app.write(f"Saved {kind} ({m.arm}, {m.lam0:.1f} Å) to {p}")

    def send_to_fit(self):
        app = self.app
        if self.line.get() == CUSTOM:
            messagebox.showinfo("Choose a line", "Pick a catalogue line in the ‘Line’ box first; the force-fit needs to know which line this is.")
            return
        lam = float(self.lam_var.get())
        z = self._float(self.z.get(), None)
        if z is not None:
            ln = LINES_BY_NAME[self.line.get()]
            k = int(np.argmax([c[1] for c in ln.comps]))
            lam = float(LM.observed_wavelengths_air(ln, z)[k])
        app.force_line.set(self.line.get())
        app.force_lam.set(f"{lam:.1f}")
        app.nb.select(app.tabs["fitting"])
        app.write(f"Force-fit boxes set to {self.line.get()} at {lam:.1f} Å (strongest component). Press ‘Fit with this line’.")

    def refit(self):
        app = self.app
        if not app._need_spectra():
            return
        aid = app.fit_target.get()
        z = self._float(self.z.get(), None)
        def work(pr):
            return app.pipe.refit_with_line_map(aid, z, None, progress=pr)
        def done(ok, out):
            app._show_results(aid)
            if not ok or not out:
                return
            app.write(f"[{aid}] line-map refit at z={out['z']:.5f} using {', '.join(out['lines_used'])}:")
            b, a = out["before"], out["after"]
            app.write(f"    line score {None if not b else b['score']} -> {a['score']}; lines detected "
                      f"{None if not b else b['n_det']} -> {a['n_det']}; {'new fit adopted' if out['adopted_new'] else 'original fit kept'}")
            for c in out["coherence"]:
                app.write(f"    {c['line']}: S/N {c['snr_aperture']:.1f} in aperture, map correlation with {out['reference_line']}: "
                          f"{c['corr_with_strongest']:.2f}")
            for r in out.get("velocity", []):
                app.write(f"    {r['line']}: mean velocity {r['v']:+.0f} ± {r['v_err']:.0f} km/s relative to z (rms {r['rms']:.0f}, {r['n']} spaxels)")
            self.changed()
        app.run_task(f"Line-map refit of {aid}", work, done)
