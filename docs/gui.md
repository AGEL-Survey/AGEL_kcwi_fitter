# The GUI

```bash
kcwilensfit gui                # blank session
kcwilensfit gui my_config.json # start from a saved config
```

Every setting is pre-filled with a default and described by a tooltip and on-screen text. Each tab
shows only the settings you would realistically change (31 of 85); the rest sit behind **Show N
advanced settings**. All settings are still read from the config file and documented in the
[configuration reference](config_reference.md).

File and folder dialogs open in the folder you last used.

## Tabs

### 1 Data & instrument

Choose the blue/red cubes (either is optional) and the output folder, then **Load cubes**.

* **Wavelength frame** (air/vacuum). Keck DRP cubes are blue = air, red = vacuum; the wrong frame
  costs ~85 km/s.
* **Velocity correction**: `none`, `header`, `manual`, `sky`, `sky_helio`. Each cube's sky-line zero
  point and the blue–red difference are always reported.
* Usable wavelength range, grating/slicer → instrumental FWHM (leave empty for the nominal value).
* Blue/red **registration**.

Shows the white-light images and a registration overlay (red contours on blue; blue vs red aperture
outlines).

### 2 Noise & sky

Auto or manual source-free sky box — or **drag the box with the mouse** on the field-of-view image
(drag inside to move, drag on empty sky to draw, click to centre). **Estimate sky & noise** shows
the background, the noise and the noise-correlation law (σ_sum ∝ N^α).

### 3 Apertures

A table of deflectors, sources and others.

* Load a **DS9 region file** (pixel or WCS/fk5), or auto-detect peaks.
* **DS9-style mouse editing**: drag a region to move it, drag its edge to resize, drag on empty sky
  to draw a circle/ellipse/box/annulus, Shift-click for a default region.
* **Annulus and polygon** regions are imported, masked, drawn and editable (drag a polygon vertex).
* **Suggest groups…**, plus an automatic group proposal when a region file is loaded.

Apertures are drawn exactly as registered on each cube.

#### Regions in WCS coordinates

A region file in **fk5/icrs** is converted to pixels *separately for the blue and red cube using
each cube's own header WCS* (centre, size, rotation). Image/physical-coordinate files are read as
1-indexed DS9 pixels of the blue cube and shifted to the red cube using the registration. Untick
*Map sky-coordinate regions with each cube's WCS* if you distrust the header zero points (they can
be off by arcseconds; the registration overlay shows whether they agree). Region angles from
sky-coordinate files assume a (near) north-up cube.

### 4 Extraction

Choose deblend vs. sum, seeing, and grouping of images → **Run extraction**. You get spectra with a
white-light cut-out beside each showing the extracted spaxels, plus the spatial model and residuals.

### 5 Redshift & kinematics

**Scan** → pick a candidate (or type z) → **Fit**; or **Auto-fit ALL**.

* **Clear fit (this region)** discards one region's fit before saving.
* **Quick view**: a slider marks catalogue lines at any z, no fit.
* **Fix z exactly**: pin a known redshift.
* **Force a line**: choose a catalogue line and observed wavelength (click the spectrum to pick it).
* **Refit with line-map weights**.
* Set the template library to **all** to fit every available library and adopt the best.

Outputs: χ²(z) and line-score curves, the pPXF fit, line fits, bootstrap, redshift ladder, and a
results table with flags.

### 6 Output

Review the summary, output directory, aperture plots and spectra+z plots, then **Save all
outputs**. The summary table, plots and the full `report.md` preview appear *before* anything is
written.

### 7 Line maps

Continuum-subtracted narrow-band image of one line, chosen by slider or by line + z.

* **Separate blue/red continuum windows**, each with its own gap and width and each switchable off.
* Sum or mean output (QFitsView-style), optional QFitsView-style continuum fit, normalisation modes.
* **Moment maps**: velocity (moment 1), dispersion (moment 2), or all three at once.
* Save as FITS, or hand the line to the force-fit.

## Session management

* **Clear all (new target)** (bottom bar / File menu) resets everything for the next target.
* **Restore previous session…** (Data tab or File menu): choose a previous output folder; settings
  and apertures are reloaded, cubes re-loaded and re-extracted, and every redshift in
  `results.json` is re-fitted from its saved value. Fits you cleared before saving stay cleared.
