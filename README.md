# kcwilensfit — redshifts and kinematics of strong lenses from KCWI/KCRM cubes

[![Documentation Status](https://readthedocs.org/projects/agel-kcwi-fitter/badge/?version=latest)](https://agel-kcwi-fitter.readthedocs.io/en/latest/)

An end-to-end, compound-lens-aware pipeline for **Keck/KCWI (blue) + KCRM (red)** integral-field
data of gravitational lenses. It takes reduced cubes and produces, for every deflector and every
lensed source image,

* a **secure/tentative/failed redshift** with statistical and systematic errors,
* the deflector's **stellar velocity dispersion** (with a systematic budget and a reliability flag),
* a lensing-geometry **consistency report** (is each source behind the lens? do all images of a
  source agree? how many redshift planes does a compound lens have?),

through a simple **tabbed GUI** (every input pre-filled with a documented default and described on
screen) or a one-line command-line run driven by the same JSON settings file.

```
 1 Data & instrument → 2 Noise & sky → 3 Apertures → 4 Extraction → 5 Redshift & kinematics → 6 Output
```

## Install

```bash
git clone <this repo> && cd kcwi_lensfit
conda env create -f environment.yml && conda activate kcwilensfit      # or: pip install -e .
kcwilensfit demo --run          # synthetic compound lens: checks your install end to end (~2 min)
```

Requirements: Python ≥ 3.9, numpy, scipy, astropy, matplotlib, [pPXF](https://pypi.org/project/ppxf/),
and Tkinter for the GUI (bundled with python.org / conda Python; `sudo apt install python3-tk` on Debian).
Stellar-population template libraries (E-MILES, FSPS, …) are downloaded once on first use into
`~/.cache/kcwilensfit` (or set `KCWILENSFIT_CACHE`); the Kinney–Calzetti empirical galaxy templates
ship with the package, so redshift-only use of blue star-forming sources works offline.

## Use

```bash
kcwilensfit gui                       # open the GUI (optionally: kcwilensfit gui my_config.json)
kcwilensfit run my_config.json        # headless: all stages, writes ./kcwilensfit_output
kcwilensfit init-config my.json       # a config with every default
kcwilensfit fields                    # every setting, default and description in the terminal
kcwilensfit audit my_config.json      # check predicted errors against empty-aperture scatter (writes nothing)
```

### GUI walk-through

| tab | what you do | what you see |
|---|---|---|
| 1 Data & instrument | choose blue/red cubes (either is optional), output folder, wavelength frame (air/vacuum), velocity correction (`none` / `header` / `manual` / `sky` / `sky_helio`; each cube's sky-line zero point and the blue-red difference are always reported), usable range, grating/slicer → FWHM (leave empty for the nominal value), blue/red registration → **Load cubes** | white-light images; registration overlay (red contours on blue, blue vs red aperture outlines) |
| 2 Noise & sky | auto/manual source-free sky box (or **drag the box with the mouse** on the FoV image: drag inside to move, drag on empty sky to draw, click to centre) → **Estimate sky & noise** | background, noise and the noise-correlation law (σ_sum ∝ N^α) |
| 3 Apertures | table of deflectors/sources/others; load a **DS9 region file (pixel or WCS/fk5)**; auto-detect; **DS9-style mouse editing** (drag a region to move it, drag its edge to resize, drag on empty sky to draw a circle/ellipse/box/annulus, Shift-click for a default region); **annulus and polygon** regions are imported, masked, drawn and editable (drag a polygon vertex); **Suggest groups…** and an automatic group proposal on loading a region file | the apertures **exactly as registered on each cube** |
| 4 Extraction | deblend vs sum, seeing, grouping of images → **Run extraction** | spectra **with a white-light cut-out beside each one showing the extracted spaxels**, the spatial model & residuals |
| 5 Redshift & kinematics | **Scan** → pick a candidate (or type z) → **Fit**; or **Auto-fit ALL**; **Clear fit (this region)** discards one region's fit before saving. Also: **quick view** (slider: catalogue lines marked at any z, no fit), **fix z exactly** (pin a known redshift), **force a line** (catalogue line + observed wavelength, click the spectrum to pick it), **refit with line-map weights**; set the template library to **all** to fit every available library and adopt the best | χ²(z)/line-score curves, pPXF fit, line fits, bootstrap, redshift ladder, results table with flags. Layout: fit inputs on the left; fit controls over quick-view/force-a-line beside them; the *Candidates* and *Results so far* tables side by side above the plots; the plot tabs span the full width below |
| 6 Output | review the summary, output directory, aperture and spectra+z plots, then **Save all outputs** | summary table, plots and full `report.md` preview *before* anything is written |
| 7 Line maps | slider through the cube (or pick a line + z): continuum-subtracted narrow-band image of one line, with **separate blue/red continuum windows** (own gap and width, either can be switched off), a sum or mean (QFitsView-style) output, an optional QFitsView-style continuum fit, normalisation modes, and **moment maps** (velocity = moment 1, dispersion = moment 2, or all three at once); save as FITS, hand the line to the force-fit | the line's light, velocity and width on the sky |
| | **Clear all (new target)** (bottom bar / File menu) resets everything for the next target | |

### Keeping the forms short

Each tab shows only the settings you would realistically change (31 of 85 in total); everything
else sits behind **“Show N advanced settings”** with a sensible default (e.g. template age and
metallicity cuts, polynomial orders, mask classes, bootstrap flavour, line-search internals).
All of them are still read from the config file and documented in `docs/config_reference.md`.
File/folder dialogs open in the folder you last used, including for the output directory.

### Regions in WCS coordinates

A DS9 region file saved in **fk5/icrs** is converted to pixels *separately for the blue and the
red cube using each cube's own header WCS* (centre, size and rotation), and the shapes actually
used are drawn on every preview. Image/physical-coordinate files are read as 1-indexed DS9 pixels of
the blue cube and shifted to the red cube with the registration of the Data tab. Turn the behaviour off
with *“Map sky-coordinate regions with each cube's WCS”* if you distrust the header zero-points
(they can be off by arcseconds; the registration overlay shows whether they agree).

### Outputs (`output_dir/`)

`report.md` (human-readable summary) · `redshifts.csv` / `results.json` · `spectra.fits` and
`spectra/*.ecsv` (wave, flux, variance, mask for every aperture and arm) · `figures/*.png` ·
`config_used.json` (re-run exactly with `kcwilensfit run output/config_used.json`).

To pick up a target where you left off, use **Restore previous session…** (Data tab or File menu) and
choose its output folder: the saved settings and apertures are reloaded, the cubes are re-loaded and
re-extracted, and every redshift in `results.json` is re-fitted from its saved value. Fits you cleared
before saving stay cleared.

## What it does, and why (short version; see `docs/science_notes.md`)

* **Air vs vacuum is tracked explicitly** (blue = air, red = vacuum in Keck DRP cubes); the wrong
  frame costs ~85 km/s.
* **Noise is measured, not assumed**: sky-box scatter or variance cubes, plus the covariance created
  by resampling the slicer data (errors of summed apertures grow as N^α, α>0.5).
* **Spectral deblending** (default): lens galaxy (PSF-convolved Sérsic), point-like images and arcs
  are fitted simultaneously at every wavelength, so overlapping deflector/arc/second-lens light is
  separated with honest, covariance-aware errors. Plain aperture sums remain available.
  Two methods (`deblend_method`, GUI: Extraction tab): **standard** (one profile per object from one band) and
  **chromatic** (profiles fitted per arm and per wavelength bin with a λ^−0.2 PSF, borrowing shapes where an
  object is undetected) — see `docs/science_notes.md` §3.
* **Instrumental resolution**: the FWHM comes from the Keck configuration table (default; source and update date in
  `constants.py`/docs), from night-sky lines in a cube that still contains the sky (`lsf_source='skylines'`), or a typed
  value; an optional per-slice LSF module (`lsf_variation='per_slice'`) adds the slice-to-slice variation as a σ systematic.
* **Roles** (deflector/source/other) are always yours to set: GUI default = first aperture is the deflector; region files
  and the CLI default to 'source' unless the label contains `defl`/`lens`/`lrg` (see `docs/science_notes.md` §6b).
* **Redshift scan**: continuum χ²(z) is scanned for *several* fixed dispersions (default 150 and
  350 km/s); candidates present at every σ are marked stable, σ-dependent ones are flagged.
* **Deflectors**: pPXF joint blue+red fit (one z and σ, free red/blue scale, multiplicative
  polynomials, frame-exact wavelengths, resolution matched in the physically correct direction),
  rest window restricted to where the templates are sharp, bootstrap errors, polynomial/library sweep
  as a systematic, blue-only vs red-only and stellar-absorption-line consistency checks.
* **Sources**: null-subtracted matched-filter search over emission *and* absorption multiplets
  (no initial guess needed), joint line fit with separate offsets for nebular, ISM-absorption and
  resonant-emission classes (the catalogue includes rest-UV lines blueward of Lyα such as Si II 1190/1193
  and Si III 1206; every catalogue line is drawn on the Spectra+z plot), an explicit systemic-velocity systematic when only outflow-affected
  lines are seen, and a **competing-identification table** for single-line detections.
* **Compound lenses**: any number of apertures; images of one source share a *group* and are
  combined (achromatic lensing); once one plane's redshift is known its emission lines are masked
  in the other planes' fits (e.g. a z=1.3 source's [O II] inside the deflector's window); the report
  lists the redshift ladder and flags geometry violations.

## Honest limitations

* No telluric correction (bands are masked); no flux calibration beyond what the DRP provides.
* Source photon noise is not in the noise model (pPXF errors are rescaled by √χ²/dof when χ² > 1).
  How every error is calculated and propagated: `docs/error_budget.md`.
* Velocity dispersions need S/N ≳ 10 Å⁻¹ and an aperture free of contaminating arc light; quote
  σ_e only with the aperture and aperture-correction conventions of your paper (see notes).
* Region angles from sky-coordinate files assume a (near) north-up cube.
* Validated on synthetic compound-lens cubes with known truth (`tests/`, `kcwilensfit demo`) and run
  on real AGEL cubes; please report problems with a copy of `config_used.json` and the log.

## Tests

```bash
pip install -e .[test] && pytest -q            # fast unit tests
pytest -q -m slow                              # full synthetic compound-lens recovery
```

## Citation / credits

Please cite pPXF (Cappellari & Emsellem 2004; Cappellari 2017, 2023), the E-MILES library
(Vazdekis et al. 2016) if used, and Kinney et al. (1996) for the empirical templates.

Pipeline map (each stage, its current behaviour, and open questions): https://claude.ai/artifact/B9xfn2gb54CqPYQ5yZKzb3
