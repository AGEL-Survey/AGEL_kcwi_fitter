"""Hover help for buttons and tick boxes.

``install_tips(root)`` walks a widget tree and attaches a tooltip to every Button / Checkbutton / Radiobutton whose
label matches an entry of :data:`TIPS` (exact text first, then the longest key the label starts with).  Call it
again after building new widgets; widgets that already have a tip are skipped.  ``add_tip(widget, text)`` attaches
one directly.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

TIPS = {
    # ---- global bar
    "Cancel": "Stop the task that is running in the background (it ends at the next safe point).",
    "Clear all (new target)": "Forget everything (cubes, sky, apertures, spectra, fits) so you can start a new target. "
                              "Settings in the forms stay as they are.",
    # ---- Data
    "Load cubes": "Read the blue and/or red cube(s) named above with the current settings, find the valid footprint, "
                  "FWHM, seeing and the sky-line zero point.",
    "Restore previous session": "Pick an earlier output folder: reloads its config_used.json, re-extracts the spectra and "
                                "re-fits every saved redshift from results.json (fits are recomputed, not copied).",
    "Save white-light images": "Write the collapsed (white-light) image of each loaded arm to a FITS file with the arm's WCS.",
    "Browse": "Choose a file or folder with the file dialog.",
    # ---- Noise
    "Preview sky box": "Show the current sky box on the field-of-view image without estimating anything.",
    "Suggest box": "Search the field for the emptiest region and copy it into the manual sky-box fields.",
    "Estimate sky & noise": "Measure the background spectrum and per-channel noise (and its correlation) from the sky box "
                            "and the source-free field.",
    "Mouse: on the": "When ticked, drag the sky box on the FoV image to move it, drag on empty sky to draw a new one, "
                     "click to centre it. Switches the sky box to manual mode.",
    # ---- Apertures
    "Add": "Add a new aperture (region) to the table with default size at the field centre.",
    "Duplicate": "Copy the selected aperture.",
    "Delete": "Remove the selected aperture.",
    "Apply edits": "Write the values typed in the aperture form back to the selected aperture.",
    "Apply": "Write the values typed in the aperture form back to the selected aperture.",
    "Load DS9 region file": "Read apertures from a DS9 region file (circle, ellipse, box, annulus, polygon; image or fk5/icrs).",
    "Auto-detect sources": "Find compact peaks in the white-light image and add an aperture on each.",
    "Suggest groups": "Propose which regions are parts/images of one source (from DS9 tags, identical labels or letter "
                      "suffixes). Grouped regions are fitted as one component and their spectra combined.",
    "Refresh preview": "Redraw the preview with the current apertures and settings.",
    "(DS9 editing off)": "When ticked (and DS9-style editing is off) clicking the image moves the selected aperture there.",
    "DS9-style mouse editing": "Move an aperture by dragging inside it, resize at its edge, draw a new one on empty sky. "
                               "Shift-click places a default region. The shape box sets the new region's shape.",
    # ---- Extraction
    "Measure seeing now": "Fit Gaussians to compact sources (or the stars listed in the seeing_stars setting) and report "
                          "the FWHM; shown on the Seeing tab.",
    "Run extraction (all)": "Extract the spectrum of every aperture (plain sum or deblended, as set above).",
    "Re-extract selected regions": "Re-extract only the selected apertures; other spectra and fits are kept, the "
                                   "selected ones lose their fits.",
    # ---- Redshift
    "1. Scan redshift": "Search the redshift range for the selected spectrum (continuum scan for deflectors, line "
                        "matched-filter scan for sources) and list the candidates.",
    "2. Fit selected candidate": "Fit the candidate selected in the table (or the typed z) with the full line / pPXF "
                                 "model, with errors and a status.",
    "Auto-fit this": "Scan and fit the selected spectrum automatically, adopting the best candidate.",
    "Auto-fit ALL": "Scan and fit every spectrum, then run the lensing-geometry consistency checks.",
    "Clear fit": "Throw away the fit (and scan) of the selected region only.",
    "fix z exactly": "Hold the redshift at the typed value (it may move only ±30 km/s) instead of searching around it.",
    "emission": "Quick view: mark emission lines of the catalogue at the preview redshift (no fitting).",
    "absorption": "Quick view: mark absorption lines of the catalogue at the preview redshift (no fitting).",
    "Use as typed z": "Copy the quick-view redshift into the typed-z box used by step 2.",
    "Hide preview": "Remove the quick-view line markers from the plot.",
    "Fit with this line": "Assume the chosen line is at the observed wavelength typed here, derive z and fit with it.",
    "Refit with line-map weights": "Re-extract the selected spectrum weighted by the lines' S/N maps and refit the lines; "
                                   "kept only if the line score improves.",
    # ---- Output
    "Change folder": "Choose where outputs are written.",
    "Save all outputs": "Write redshifts.csv, results.json, spectra, figures, report.md and config_used.json.",
    "Open output folder": "Show the output folder in the file manager.",
    # ---- Line maps
    "z from fit": "Fill z with the fitted redshift of the spectrum selected on the Redshift tab.",
    "◀◀": "Step the line centre 10 spectral channels blue-ward.",
    "◀": "Step the line centre 1 spectral channel blue-ward.",
    "▶": "Step the line centre 1 spectral channel red-ward.",
    "▶▶": "Step the line centre 10 spectral channels red-ward.",
    "use blue window": "Use the continuum window on the short-wavelength side of the line. Off = continuum from the red "
                       "window only (flat).",
    "use red window": "Use the continuum window on the long-wavelength side of the line. Off = continuum from the blue "
                      "window only (flat).",
    "red = blue": "Force the red continuum window to have the same gap and width as the blue one.",
    "Save map": "Save the map shown (flux or moment maps) to a FITS file with the arm's WCS.",
    "Send line + λ": "Copy the line name and the observed wavelength to the force-a-line boxes on the Redshift tab.",
    "Refit selected spectrum": "Re-extract the spectrum chosen on the Redshift tab weighted by the S/N maps of its detected "
                               "lines, refit the lines, and check the lines are co-spatial and share one velocity.",
    "Show ": "Reveal or hide the advanced settings of this tab.",
    # ---- dialogs
    "group as": "Accept this proposed group (its members are fitted as one component).",
    "Apply ticked groups": "Create the groups whose boxes are ticked.",
    "Skip (no groups)": "Close without grouping any regions.",
}
_KEYS = sorted(TIPS, key=len, reverse=True)


class Tooltip:
    def __init__(self, widget, text, delay=500):
        self.widget, self.text, self.delay = widget, text, delay
        self._job, self._tw = None, None
        widget.bind("<Enter>", self._enter, add="+")
        widget.bind("<Leave>", self._leave, add="+")
        widget.bind("<ButtonPress>", self._leave, add="+")

    def _enter(self, _e=None):
        self._leave()
        self._job = self.widget.after(self.delay, self._show)

    def _leave(self, _e=None):
        if self._job is not None:
            self.widget.after_cancel(self._job)
            self._job = None
        if self._tw is not None:
            self._tw.destroy()
            self._tw = None

    def _show(self):
        self._job = None
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            tw = tk.Toplevel(self.widget)
            tw.wm_overrideredirect(True)
            tw.wm_geometry(f"+{x}+{y}")
            tk.Label(tw, text=self.text, justify="left", wraplength=340, background="#ffffe0", foreground="black",
                     relief="solid", borderwidth=1, padx=5, pady=3).pack()
            self._tw = tw
        except tk.TclError:
            self._tw = None


def add_tip(widget, text: str) -> None:
    if text and not getattr(widget, "_kcwi_tip", None):
        widget._kcwi_tip = Tooltip(widget, text)


def tip_for(label: str) -> str:
    label = (label or "").strip()
    if label in TIPS:
        return TIPS[label]
    for k in _KEYS:
        if label.startswith(k):
            return TIPS[k]
    return ""


def install_tips(root) -> None:
    for w in root.winfo_children():
        if isinstance(w, (ttk.Button, ttk.Checkbutton, ttk.Radiobutton, tk.Button, tk.Checkbutton)):
            try:
                add_tip(w, tip_for(str(w.cget("text"))))
            except tk.TclError:
                pass
        install_tips(w)
