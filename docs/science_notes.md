# Science notes: why every default is what it is

The science goal is **redshifts** (and, where the data allow, **stellar kinematics**) of lens
systems, with emphasis on **compound lenses** (several galaxies/source planes along one sightline).
This file justifies the physical choices; every one is a setting you can change.

## 1. Data handling

**Wavelength frame.** Air and vacuum wavelengths differ by 2.8×10⁻⁴ (≈85 km/s, Δz≈3×10⁻⁴ at any z).
Keck DRP blue cubes use `CTYPE3=AWAV`, red cubes `WAVE` (vacuum). The loader reads `CTYPE3`, converts
everything to **air** (Ciddor/Morton, the pPXF convention), and the fitting code converts the
*wavelength array* (not a constant factor) into the frame of the chosen template library: E-MILES is
air-native, FSPS **vacuum** (re-verified: its Ca II H&K, Hβ, Mg b, Na D and Fe 5270 minima sit within 0.02–0.3 Å of their VACUUM wavelengths, whatever stellar library FSPS was built from), the KC96 empirical atlas **vacuum** (STScI CDBS/synphot convention; the file carries no keyword and a cross-correlation against E-MILES is inconclusive at the ±100 km/s level because each template has its own rest-frame zero point), GALAXEV/XSL **air** — this was verified (not assumed) by locating Ca II H&K, Hβ, Mg b, Na D and the Ca triplet in each library file and by cross-correlating the libraries against E-MILES (FSPS +82 km/s = vacuum; GALAXEV −5 and XSL −7 km/s = air), and by injection tests (a mislabelled library shifts the recovered z by +72…+75 km/s). Line lists are stored in vacuum and converted at use. Because (1+z) scales *vacuum* wavelengths, an AIR-library fit has a residual n(rest)/n(observed) mismatch (≈1.5 km/s at z≈0.6, growing with z); it is removed analytically in `ppxf_fit.frame_correction_kms`. IGM Lyman wavelengths are vacuum constants and are applied to the vacuum version of an air template grid.

**Velocity frame.** DRP cubes carry a `VCORR` keyword (heliocentric), but whether it is actually *baked into the
wavelength axis* varies between reductions and arms (on AGEL013322 the red axis does not carry it and the blue axis
carries a +34 km/s shift of the opposite sign). The default does *not* re-apply it (double correction shifts z by
~1×10⁻⁴). Instead every cube's wavelength zero point is measured from night-sky lines ([O I] 5577/6300/6364, Hg;
`skylines.py`) and printed in the log/report together with the blue − red difference; the pipeline warns when the two
arms disagree by >10 km/s at >2σ. `velocity_correction = 'sky'` removes each cube's measured offset (observatory frame);
`'sky_helio'` then adds the heliocentric correction (header `VCORR`, else computed for Keck), putting both arms on one
heliocentric frame. A single usable sky line (blue) limits the precision to ~6–10 km/s.

**Footprint.** DRP stacks store “no data” as exact zeros (or NaN). Both become NaN so a zero-valued
border can never be selected as “quiet sky” (which would give zero noise and absurd S/N). Exact zeros
inside the footprint (e.g. a zero-filled red edge of the bandpass) are likewise treated as missing, because
in a fit they look like very high-S/N zero-flux data and can pull a continuum model to zero.

**Units.** `BUNIT` per arcsec² is multiplied by the spaxel area so sums over spaxels are true fluxes.

**Registration.** Blue and red are two cameras behind one slicer: the same (x, y) is the same sky by
design, so `identity` is a valid choice, but the default is `wcs` (follow the header WCS; verify it in the
registration check (Data tab) and switch to `identity` or `xcorr` if the zero-points disagree). Header WCS zero-points
are set independently and can be arcseconds off; image cross-correlation is a weak test because a blue star-forming arc and a red
quiescent core do not trace the same structure. Both are *computed and displayed* for comparison.
Sky-coordinate region files are, at the user's request, mapped with each cube's own WCS.

### Instrumental resolution (LSF)

The velocity-dispersion zero point is set by the instrumental FWHM, so where it comes from is a choice (`lsf_source`):

1. **`table` (default)** — the nominal value λ_c / R(grating, slicer) hard-coded in `constants.py`. The table was copied from
   the Keck *KCWI Configurations* page, Table 2 (<https://www2.keck.hawaii.edu/inst/kcwi/configurations.html>, page last
   modified 10/23/2026); **the hard-coded values were last checked and updated on 2026-11-20**. On that page the
   blue values are nominal and the red values are lab-measured *lower limits* ("to be updated with values measured on-sky"),
   so the true red FWHM may be somewhat larger than λ_c/R. R is quoted at the central wavelength; Large:Medium:Small = R0:2R0:4R0.
2. **`skylines`** — measure the FWHM from isolated night-sky lines ([O I] 5577/6300/6364, Hg I 4047/4358/5461, plus
   `lsf_extra_lines`) in the median spectrum of a cube that still contains the sky (`blue_sky_cube` / `red_sky_cube`;
   the sky-subtracted `icubes` carry only residuals, whose widths are not the LSF). Module `lsf.py`. A typed
   `blue_fwhm_A` / `red_fwhm_A` always overrides both. If no clean line is found the table value is kept and a warning is logged.

**Slice-to-slice LSF variation (`lsf_variation = 'per_slice'`, off by default).** With the default the fit assumes ONE FWHM
per arm. The LSF changes from slice to slice and across the field, and an aperture samples several slices. The module
fits the sky lines in every spatial column (the slice index in a native DRP cube; a mixture of slices in a cube resampled onto a
sky grid such as the `_wcs` products — the log says which), takes the light-weighted LSF of each aperture
(variance of the mixture = weighted mean of the column variances), and evaluates what the fit would have returned had
that LSF been used: σ_gal² = σ_fit² − (σ_true² − σ_adopted²). The shift, combined in quadrature with its error (line-fit
errors and finite slice sampling), is **added to `sigma_sys`** of every continuum fit and recorded in
`detail.lsf_variation` and a note in `report.md`. It does not change z (the LSF is symmetric). The size of the LSF
variation is measured from your sky cubes, not assumed.

### 1a. Header-reference files and the WAVGOOD trim

Resampled cubes from a collaboration database keep only the WCS (the blue cubes: 28 cards). The Keck DRP keywords that
matter here (`WAVGOOD0/1`, `SKYCOR`, `DARCOR`/`DARANG`/`DAREFWL`, `AIRMASS`, grating) live in the original header, which
may be supplied as a text file (`blue_header_ref`, `red_header_ref`; lines `KEYWORD: value -- comment`). The pipeline
copies a short whitelist of those keywords into the cube header **only where the cube lacks them**, after checking
`CRVAL3` and `NAXIS3` against the cube (a non-matching file is ignored with a warning). Effects, all printed in the
log and `report.md`: the DAR check sees `DARCOR`; the grating is read from the header instead of assumed; and the cube
is trimmed to `WAVGOOD0/1` (`trim_to_wavgood`, default on; the pipeline already did this whenever the cube header had
the keywords, which the red cubes do and are already trimmed to). Example, AGEL001310 blue: 3294-5778 A becomes
3586-5584 A, so the blue arm no longer overlaps the red arm (starts 5627 A) and the blue-red overlap is lost. Lya at
z = 1.70-1.95 falls below `WAVGOOD0`; switch the trim off to search there. `AVWVSIG` is the arc-fit scatter, not the LSF.

### 1b. What the plots show

Plots show the real data and only real fits. Spectra are not despiked or blanked (sky/telluric windows are shaded, not
removed; `display_smooth_A` is the only smoothing and is 0 by default). In the continuum-fit plot the pPXF model is drawn
only at the pixels that entered the fit: pPXF also evaluates its model at ignored pixels (outside the rest-frame window,
masked), where it is a pure extrapolation, and those are not drawn. The 'data' curve is the spectrum as fitted, i.e.
smoothed to the template resolution over the fraction stated in the legend. In the line-fit panels the model is drawn only
at the pixels used by the joint fit. Axis limits (`robust_ylim`) only choose the view: they hide nothing from the data.

### 1c. Three things called "continuum"

* **Template-continuum fit (pPXF).** Stellar-population templates (E-MILES, FSPS, ...) times a smooth polynomial are fitted to the
  spectrum. This is the deflector's redshift and velocity dispersion (method `continuum`; plot `06_fit_*_continuum.png`;
  the *template-continuum scan* `05_scan_*` is its coarse z search).
* **Numeric continuum.** A running median (`line_continuum_window_A`, 150 A default) that the LINE search and the Gaussian line
  fits subtract from the spectrum (method `lines`; plot `07_lines_*`, whose y axis is "flux - numeric continuum"; absorption
  lines therefore dip BELOW zero). It is a filter, not a model; it can partly absorb features broader than about a third of its
  width. The template scan also high-pass filters the spectrum this way before fitting templates.
* **Line-map continuum.** The thumbnails beside the line panels subtract each spaxel's own median over the plotted window.

Plot titles, `report.md`, the CLI summary and the GUI table all name the method ("template-continuum fit (pPXF)" or "line fit
(numeric continuum removed)"). In a `both` aperture the line fit is adopted when it is secure, otherwise the template fit;
the other is kept as a cross-check.

## 2. Noise

Measured from a source-free box: background = median, noise = 1.4826·MAD per wavelength. Resampling
the image-slicer data onto a square grid **correlates neighbouring spaxels**, so the variance of a sum
over *N* spaxels is r(N)·N·σ₁² with r(1) ≈ 1 and r(N) rising and then *saturating*. r(N) is measured
from block sums of every source-free s×s block (s ≤ 12) in the whole field, not extrapolated from the
sky box (a power law σ_N = σ₁·N^α fitted in a 12×12 box was 20–30 % too low at N = 4–25 and ~20 % too
high at N = 100 on AGEL053349; it remains as the fallback). Ignoring the correlation makes errors of
summed apertures too small, often by 1.5–3×. The error of the background estimate (perfectly correlated
across the aperture) is added, including the offset of the faintest-box sky region from the field-mean
background. Source photon noise is not modelled. Everything that follows — pPXF, bootstrap, line fits,
the audit that checks it all against empty apertures — is written up in
[`error_budget.md`](error_budget.md).

### Sky masks

Three layers are masked in the line search and the continuum fits: (1) the catalogued windows selected by the `mask_*`
switches (airglow [O I]/Na D, the forest above 8750 Å, lamp lines, telluric bands); (2) any `extra_mask_windows`; and (3) **an
automatic, data-driven mask of sky-subtraction residuals** (`mask_sky_residuals`, default on; `masks.sky_residual_windows`).
The OH Meinel bands (≈6800–9000 Å) are hundreds of lines that cannot be catalogued reliably, and the DRP sky subtraction leaves
a residual at each. For every arm the robust spaxel-to-spaxel scatter is measured in the SOURCE-FREE spaxels only (so that real
galaxy structure is not masked) and every channel above its running baseline by `sky_residual_nsigma` robust sigmas (and ≥25%),
plus one channel either side, is masked. On the AGEL red cubes this masks 12–13% of all channels (20% of 7700–8750 Å); the windows
are printed in `report.md`. Caveat: a field object that is not 'source-free' by the 1.5σ criterion (a star, a faint halo) can
make a real line (e.g. Ca H&K at z≈0) look like a residual; if a window falls on a feature of your target, switch the option off.

## 3. Extraction and deblending

At KCWI seeing (~1″) the deflector halo, the arcs and (in compound lenses) a second lens overlap.
Subtracting a scaled copy of one aperture's spectrum from another needs the contaminant's
*spatial* profile; a single circular Gaussian (the quick approach) fails for extended lens light.
The default instead fits, once, a spatial model of every object in a white-light image of the band
where the deflector dominates (**PSF-convolved elliptical Sérsic** for galaxies, the **seeing disc**
for point-like images, the **aperture mask itself** for arcs whose true shape is unknown), then solves

  data(x, λ) = Σₖ cₖ(λ)·Pₖ(x)

by linear least squares at every λ. The covariance of the fit is propagated: two blended objects
cannot both be measured as precisely as either alone, and the error bars say so. With one object this
reduces to optimal (profile-weighted) extraction. Diagnostics: χ² of the profile fit, template
condition number, template-degeneracy warnings and the residual image. Plain sums (optionally
intensity-weighted, i.e. the co-add-then-fit aperture of Cappellari+2006) remain available.

**Two deblending methods (`deblend_method`).**
*standard* (default) fits ONE spatial profile per object on a single band and uses it at all wavelengths and in both
arms. *chromatic* (`kcwilensfit/chromatic.py`) is the better-modelled alternative for a lens + blue arcs over a wide
wavelength range: (1) the profiles are fitted **per arm** in the arm's own pixel frame (no blue/red registration enters
the profile); (2) in each of `chromatic_nbins` wavelength bins separately, with the PSF sigma scaled as
λ^`chromatic_psf_exponent` (−0.2, Kolmogorov seeing) so the leakage of lens-galaxy wings into the arcs has the right
wavelength dependence, and lens-galaxy colour gradients are followed; (3) an object not detected in a bin (amplitude
S/N < `chromatic_min_snr`) borrows its shape from the nearest bin where it is detected, and the relative weights of
merged lensed images come only from bins where every member is detected — the standard method takes both from the red
half of the red arm, where blue arcs may be invisible; (4) the templates are interpolated linearly in wavelength and
the linear solve of the standard method is done in chunks of channels. The correlated-noise correction, background
error term, group merging, spike rejection and all fits are the same code for both. Cost: ~nbins× the profile fit and
slightly noisier templates at low S/N; compare the two on a target by switching `deblend_method`.

**Images of one source** share a `group` label and are combined (deblended members are one fitted component and are
*added* with correlated errors, `correlated_sum`; `sum`-extracted members are inverse-variance averaged): lensing is
achromatic, so every image has the same redshift (time-delay variability changes the spectral
shape, not z). Different source planes of a compound lens get different groups.

## 4. Redshifts of sources: matched-filter line search

Continuum is removed with a running median (150 Å) and the noise is rescaled to the local empirical
scatter (a bad variance cannot create detections). At each trial z every catalogue **multiplet** (e.g.
[O III] 4960/5008 with the exact 1:2.98 ratio; Mg II, C IV, Si IV doublets; [O II]) has a best-fit
amplitude A and error σ_A; the signed S/N s = A/σ_A must be positive for emission and negative for
absorption. The score

  S(z) = Σ_covered lines [ max(s_signed, 0)² − ½ ]

subtracts the null expectation (½) *per covered line*, so redshifts where more lines happen to fall
in the wavelength coverage are not favoured over redshifts with fewer. (The naive “sum of S/N” score
systematically prefers low-z aliases with many lines in range over a real single-line high-z
detection, and mis-ranks the true answer.) The search needs no initial guess and covers emission and
absorption, because lensed Lyman-break-type sources are often identified only through interstellar
absorption (Si II, C II, Fe II, Al II, Mg II …).

**Line classes and systemic redshift.** Nebular emission and stellar absorption trace the systemic
redshift; interstellar/outflow absorption is typically blueshifted by 50–300 km/s; resonant
emission (Lyα, Mg II, C IV) is typically redshifted by 100–500 km/s. The joint fit therefore
gives each class its own velocity offset relative to the reference class. If only outflow-affected
lines are present the redshift is *defined by that class*, a **systemic estimate** and a
**systematic error** (≈150 km/s for ISM absorption, ≈250 km/s for resonant emission) are attached.

**Lyα as the only detected line.** The peak of Lyα is displaced from the systemic redshift by resonant scattering —
typically +100 to +500 km/s *redward* of it, on top of the galaxy's own redshift (+≈200 km/s for emitters, up to
≈+400 km/s for Lyman-break galaxies with outflows) — and nothing else in the spectrum says where the systemic
redshift is. When Lyα is the ONLY detected line the redshift is the Lyα peak redshift and carries the resonant-emission
class systematic, **±250 km/s** (`z_sys_err = (1+z)·250/c`; deliberately the larger of the plausible values, so that the
error is over- rather than under-estimated). The aperture also gets an explicit flag, “Lyα is the ONLY detected
line…”, in the per-aperture notes of `report.md`, and `detail.lya_only` and the systemic estimate `z_sys_estimate`
(peak z shifted by −200 km/s) in `results.json`. Whenever a nebular or stellar line is also detected the systemic
redshift is known and this term is not added.

**A single line is never “secure”.** `min_lines_secure` (default 2) multiplets must be detected.
Otherwise the result is *tentative* and the report tabulates every possible identification of the
feature ([O II], Mg II, Hβ, [O III], Hα, …), the redshift each implies, and how many *other* lines
should then be visible versus actually detected.

**Line catalogue and plotting (added after v0.2.0).** `lines.py` holds every multiplet with its components; the
Spectra+z overlay (`plotting._line_overlay`, `lines.visible_components`) marks *every* in-range
component of *every* catalogue line, including lines that the blind search does not score. Each `Line`
has a `search` flag: `False` lines are drawn only. Plot-only lines are those inside the Lyα forest
(Lyβ, O VI 1032/1038, C III 977, N II 1084), Lyα and N V *absorption*, the fine-structure lines
(Si II* 1265/1309/1533, C II* 1336), Ni II 1741/1751, Si II 1808 and [O III] 2321. Scored rest-UV lines
added after v0.2.0: Si II 1190, Si II 1193, N I 1200, Si III 1206 (blueward of Lyα), and the nebular N IV] 1486,
N III] 1750, Si III] 1892. Adding scored lines changes the blind-search score slightly (each covered line
contributes max(s,0)² − ½, null expectation 0).

**IGM absorption for Lyman-break sources (optional).** With `source_apply_igm` the stellar templates of
source fits are multiplied by the mean Madau (1995) transmission (`igm.py`: Lyα–Lyδ series plus Lyman
continuum) at the trial redshift. It is applied in `fit_at_z`, hence in the final continuum fit, the
bootstrap and the library sweep. It is deliberately *not* applied in the continuum redshift scan:
that scan high-pass filters galaxy and templates, which removes the smooth break, so it would add
cost for almost no information. **The IGM-on/IGM-off shift in z is reported as an explicit systematic**: the
continuum fit is repeated with IGM off and |Δz| is added in quadrature to `z_sys_err` (note in the report; IGM-on stays
the adopted fit). The mean-sightline curve is only an approximation (sightline scatter is
large at z > 3.5). On AGEL053349 (kc96_starburst, sources at z≈2.13) it changed the fitted z by
about +0.005 and chi2/dof by 1-3 %, i.e. of the order of the redshift error of these low-S/N
spectra: treat the difference as a systematic until a source with an independent line redshift is checked.

**Empirical LBG libraries.** `templates.build_custom_library(spectra, out.npz, fwhm)` writes a pPXF
`sps_lib` file from rest-frame spectra (cB58, Shapley/VANDELS composites, MEGaSaURA spectra …); use
it with `sps_library` / `source_sps_library = custom`, `custom_template_path`, and the matching
`custom_template_frame`. No composite is bundled: obtain them from their papers/archives and check
their licences first. Composites already contain Lyα, the break and the ISM lines, so with them
`source_apply_igm` should normally be OFF (it would apply the IGM twice).

**Known limitation of the significance null (open, 2026-11-24).** The look-elsewhere threshold (`n_null_sims` block-7 sign-flip
simulations of the residual, 95th percentile of the scan maxima) keeps the structure of any REAL lines in the residual: a flipped
absorption line is matched by an emission template at the same redshift. For a source with many true lines the null is therefore
inflated to about the size of the real score (AGEL001310 arc2: score 1323 vs threshold 1647, status "tentative" despite 11 lines at
>= 3 sigma), and it varies with the block length (block 1: ~344, 7: ~1336, 25: ~1215; pure Gaussian ~26). Excising the candidate's own
line pixels drops it to ~65-105. The fit quality is not part of the criterion. A candidate-excised null is proposed but not
implemented; until then treat "tentative" on line-rich sources as conservative, and judge by the identification table and plots.
See the project context file and the pipeline map: https://claude.ai/artifact/B9xfn2gb54CqPYQ5yZKzb3

## 5. Redshifts and σ of deflectors: pPXF

* **Scan**: χ²(z) with σ fixed (a free σ lets a noisy fit “cheat” by smearing the template over
  noise, flattening χ²(z)); each trial is a non-negative linear fit of high-pass-filtered templates
  (continuum shape, reddening and any blue/red scale mismatch drop out), so the whole range is
  scanned in seconds; the best minima are refined with full pPXF.
* **Joint blue+red** spectrum, log-rebinned **once** (separate rebinning breaks the constant
  `velscale` requirement), one z and σ, a free red/blue scale. **Polynomials follow the pPXF guidance of Cappellari
  (2023, MNRAS 526, 3273, [doi:10.1093/mnras/stad2597](https://doi.org/10.1093/mnras/stad2597)): a low-order
  multiplicative polynomial (`mdegree`, default 2) and no additive polynomial (`degree`, default −1).** A multiplicative
  term cannot erase or fake line depth; an additive one can, and a high-order polynomial of either kind can absorb real
  spectral structure and bias σ. The sensitivity is *measured*, not assumed: `sweep_degrees` (default 0,1,3,4) and
  `sweep_add_degrees` (default 0,1,2,3) re-fit with other degrees and add the scatter in V and σ to the systematic
  budget. (Sky-box offsets, arc light and red noise in the background subtraction add featureless light that an
  additive term would absorb; if the additive sweep shows a large σ change, treat the baseline σ with caution.)
* **Resolution matching.** `sps_lib` can only broaden templates. For z ≳ 0.5 the rest-frame KCWI
  resolution (~1.5 Å) is *sharper* than E-MILES (2.5 Å); the galaxy is then degraded to the template
  floor so σ is not inflated (a synthetic test without this recovered 389 km/s for a true
  235 km/s). The noise is deliberately **not** reduced after smoothing (correlated pixels carry no
  extra information); instead the reported χ²/dof is divided by the mean variance reduction of the
  smoothing (≈0.1 for the kc96 library), because the raw value is biased low by that factor.
* **Rest window.** Default 3540–8950 Å: where E-MILES has its native 2.5 Å resolution. In the
  rest-UV the library is ~5 Å, so including it makes σ depend on the template. Redshifts do not care.
* **Source emission in the deflector window.** A z=1.3 source's Mg II/[O II]/He I/[Ne III] fall in
  the deflector's absorption region and bias σ if left in. Once any plane's z is known its emission
  lines are masked in the other planes' *continuum* fits (`mask_other_planes_lines`). Redshift searches are never masked, and a region found at the same redshift as another (within `same_plane_tol_kms`, default 1500 km/s) keeps that plane's lines, so ungrouped regions that may be the same source are not blinded; the report flags such pairs as “SAME PLANE?”. Balmer lines are *kept* for
  passive galaxies (they are stellar absorption that constrains σ); only forbidden lines are masked.
* **Errors.** Bootstrap (default: noise Monte Carlo around the best-fit model; optional wild/Rademacher resampling of the residuals with *locally* scaled scatter);
  **systematics** from a sweep over multiplicative-polynomial degrees and, optionally, template
  libraries (each in its own native frame). Polynomial/library choices are usually the dominant σ
  systematic, which is why they are reported, not hidden.
* **Reliability.** σ is flagged unreliable if S/N per Å < 10, if σ is below half a pixel, or if
  only empirical (5 Å) templates were used. The redshift is still reported.
* **Cross-checks.** Blue-only vs red-only (independent detectors/calibrations) must agree on z, and
  an independent stellar-absorption-line fit (Ca H&K, G band, Mg b, Na D, Ca triplet) is compared.

On σ_e: quote an *aperture* σ with its radius (e.g. R_eff) and apply your own aperture-correction
convention; use `weighting: intensity` with a circular aperture for the I-weighted aperture used in
the literature.

**What the σ refers to (bookkeeping).** σ is the light-weighted dispersion inside the user aperture, blurred by the seeing,
after correction for the instrumental resolution; *no aperture correction to a standard radius is applied*. A lens model must
use the same aperture and seeing, so these are exported with every result: `report.md` (section “Velocity-dispersion
context”), `redshifts.csv` (`ap_shape`, `ap_equiv_radius_arcsec`, `ap_area_arcsec2`, `ap_a_arcsec`, `ap_b_arcsec`,
`ap_angle_deg`, `seeing_fwhm_arcsec`, `fwhm_inst_*_A`, `sigma_inst_*_kms`, `extraction_method`, `deblend_method`) and
`results.json` (`detail.aperture_context`, which also holds the Sérsic r_e, n, q of the deflector profile, the aperture centre
in pixels and, for sky-defined apertures, RA/Dec, and the source of each instrumental FWHM).

## 6. Lens-system consistency (reported, never imposed)

* Every source must lie **behind the primary (lowest-z) deflector**; otherwise it is an interloper or
  the line identification is wrong. Candidates at or below the deflector's redshift are marked
  flagged in the candidate list. The automatic choice keeps the highest-ranked candidate **even if it is at or below
  the deflector redshift** (an interloper or deflector-associated emitter is a real result) and adds a flag to the
  aperture saying so.
* Images in one group must agree within their errors; if not they are different sources or a
  spectrum is contaminated.
* A source within 2000 km/s of the deflector is probably a companion, not a background galaxy.
* The report prints the **redshift ladder**; ≥3 distinct planes with deflector + sources identifies
  a compound (multi-plane) lens.

## 6b. Aperture roles (deflector / source / other) and how they are assigned

The role selects the algorithm: a *deflector* gets a Sérsic profile in the deblend, a pPXF stellar-continuum fit and a
σ; a *source* gets a flat 'mask' profile (arcs), a line search / continuum scan, and the lens-geometry checks. **The
pipeline never decides a role for you; the defaults differ by interface:**

* **GUI** — the first aperture you draw is 'deflector', later ones 'source'; auto-detection labels the brightest peak
  'deflector'. The role is a drop-down in the aperture table and is yours to change.
* **Command line / config JSON** — the role is the `role` entry of each aperture (default `source` if absent).
* **Region files (DS9 `.reg`) loaded by either** — an aperture is a deflector only if its label (`# text={...}`) contains
  `defl`, `lens` or `lrg` (case-insensitive), otherwise `source`; a note is printed when the file does not specify roles.

A deflector mislabelled 'source' silently gets the source algorithm (no σ); a source mislabelled 'deflector' gets the
stellar-template fit. Always check the roles before running (the GUI aperture table, or `role` in the config).

## 7. Known simplifications

The IGM correction is the mean Madau (1995) curve (no sightline scatter, no damped systems), and the
Lyman-break itself is not used as a redshift constraint in the scan.

Seeing is a single Gaussian, independent of wavelength in the 'standard' deblend (the 'chromatic' deblend scales it as λ^−0.2); instrumental FWHM constant per arm (nominal
R(grating, slicer) unless overridden — a measured value from arcs/sky lines is better and sets the σ
zero point); no telluric correction; rest-frame equivalent widths and fluxes are not calibrated.

Pipeline map (every stage, its current coded behaviour, open questions): https://claude.ai/artifact/B9xfn2gb54CqPYQ5yZKzb3
