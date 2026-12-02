# Pipeline stages

The GUI tabs, the CLI and the Python API all drive the same {class}`kcwilensfit.pipeline.Pipeline`
object, with one method per stage. Settings are defined once in {mod}`kcwilensfit.schema`.

| stage | `Pipeline` method | main modules |
|---|---|---|
| 1 Data & instrument | `load()` | {mod}`~kcwilensfit.cubeio`, {mod}`~kcwilensfit.wavelength`, {mod}`~kcwilensfit.registration`, {mod}`~kcwilensfit.lsf`, {mod}`~kcwilensfit.skylines`, {mod}`~kcwilensfit.dar`, {mod}`~kcwilensfit.hdrref` |
| 2 Noise & sky | `estimate_sky()` | {mod}`~kcwilensfit.noise`, {mod}`~kcwilensfit.masks` |
| 3 Apertures | `set_apertures()`, `apertures_from_regions()`, `suggest_apertures()` | {mod}`~kcwilensfit.apertures`, {mod}`~kcwilensfit.grouping`, {mod}`~kcwilensfit.regions_edit` |
| 4 Extraction | `extract()` | {mod}`~kcwilensfit.extraction`, {mod}`~kcwilensfit.chromatic`, {mod}`~kcwilensfit.profiles`, {mod}`~kcwilensfit.seeing` |
| 5 Redshift & kinematics | `scan()`, `fit_aperture()`, `fit_all()` | {mod}`~kcwilensfit.redshift`, {mod}`~kcwilensfit.ppxf_fit`, {mod}`~kcwilensfit.linefit`, {mod}`~kcwilensfit.lines`, {mod}`~kcwilensfit.templates`, {mod}`~kcwilensfit.igm` |
| 6 Output | `summarize()`, `report.save_outputs()` | {mod}`~kcwilensfit.report`, {mod}`~kcwilensfit.plotting` |
| (7 Line maps) | `line_map()`, `moment_maps()` | {mod}`~kcwilensfit.linemap` |

`Pipeline.run_all()` runs stages 1–6 in order.

## In brief

* **Air vs vacuum is tracked explicitly.** The wrong frame costs ~85 km/s.
* **Noise is measured, not assumed**: sky-box scatter or variance cubes, plus the covariance created
  by resampling the slicer data (errors of summed apertures grow as N^α, α > 0.5).
* **Spectral deblending** (default): the lens galaxy (PSF-convolved Sérsic), point-like images and
  arcs are fitted simultaneously at every wavelength, so overlapping light is separated with
  covariance-aware errors. Plain aperture sums remain available. `deblend_method` is `standard`
  (one profile per object from one band) or `chromatic` (profiles per arm and wavelength bin with a
  λ^−0.2 PSF, borrowing shapes where an object is undetected).
* **Instrumental resolution** comes from the Keck configuration table (default), from night-sky
  lines in a cube that still contains the sky (`lsf_source='skylines'`), or a typed value. An
  optional per-slice module (`lsf_variation='per_slice'`) adds slice-to-slice variation as a σ systematic.
* **Roles** (deflector / source / other) are always yours to set.
* **Redshift scan**: continuum χ²(z) is scanned for several fixed dispersions (default 150 and
  350 km/s); candidates present at every σ are marked stable.
* **Deflectors**: pPXF joint blue+red fit (one z and σ, free red/blue scale, multiplicative
  polynomials), bootstrap errors, a polynomial/library sweep as a systematic, and blue-only vs
  red-only and absorption-line consistency checks.
* **Sources**: null-subtracted matched-filter search over emission *and* absorption multiplets (no
  initial guess needed), joint line fit with separate offsets for nebular, ISM-absorption and
  resonant-emission classes, and a competing-identification table for single-line detections.
* **Compound lenses**: any number of apertures; images of one source share a *group*; once a
  plane's redshift is known its emission lines are masked in the other planes' fits; the report
  lists the redshift ladder and flags geometry violations.

The reasoning behind each choice is in the [science notes](science_notes.md).
