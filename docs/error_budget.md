# Error budget: how uncertainties are calculated and propagated

This is the reference for every number that ends up as an error bar in `redshifts.csv`, `results.json`
and the report. It follows the data from cube to catalogue. Each step says **what is modelled**, **where in
the code**, and **what is not modelled**. Validate it on your own data with `kcwilensfit audit <config>`
(see [Checking it](#checking-it-the-noise-audit)).

## Summary

| Stage | Produces | Where |
|---|---|---|
| Noise model | per-spaxel noise sigma(lambda), correlation curve r(N), background error | `noise.py` |
| Extraction | variance spectrum for each aperture / arm | `extraction.py` |
| Spectrum preparation | variance on the log-lambda grid used by pPXF | `ppxf_fit.build_fit_spectrum` |
| Continuum fit | formal error, bootstrap error, systematic sweep | `ppxf_fit.py`, `redshift._fit_continuum` |
| Line fit | covariance-based z error, per-line S/N, systematic from line class | `linefit.py`, `redshift._fit_lines` |
| Cross-checks | agreement tests in units of the quoted errors (flags, not errors) | `redshift.py` |
| Reporting | `z_err` (statistical), `z_sys_err`, `sigma_err`, `sigma_sys` | `report.py` |

Errors are **never** silently added together in the output files: statistical and systematic terms are
reported in separate columns (`z_err`, `z_sys_err`; `sigma_err_kms`, `sigma_sys_kms`). Where the pipeline
tests two measurements for consistency it combines them in quadrature, `sqrt(err_a^2 + err_b^2 + sys_a^2 + sys_b^2)`.

## 1. Cube loading (`cubeio.py`)

* Pixels that are exactly 0.0 inside the footprint become NaN (a zero-filled tail with a tiny variance
  would otherwise get enormous weight). There is no switch for this yet.
* If the cube is in surface-brightness units it is multiplied by the pixel area, and a supplied variance
  cube by the area squared (`unit_scale`).
* The variance cube, if present, is used only for the *shape* of the noise (see section 2).

## 2. Noise model (`noise.estimate_sky`)

Everything is measured from the data, per arm, in a source-free **sky box** (default: the faintest, flattest
12x12 box).

1. **Background** `bg(lambda)` = median over the box. It is subtracted from every aperture.
2. **Per-spaxel noise** `sigma_1(lambda)` = 1.4826 x MAD over the box, interpolated across wavelengths where it
   is undefined. If a variance cube exists it supplies the per-spaxel variance instead, and the correlation
   curve below absorbs any scale error in it.
3. **Noise correlation.** Slicer data resampled onto a square grid have correlated neighbours, so the variance
   of a sum over N spaxels is `r(N) x N x sigma_1^2`, not `N sigma_1^2`.
   * With a source-free field mask (the pipeline always supplies one) `r(N)` is the *measured* curve:
     the variance of all fully source-free s x s block sums (N = s^2, s up to 12) over the whole field,
     divided by `N sigma_1^2`, averaged over wavelength after trimming the 10 % tails (sky lines, edges).
     Between measured points it is interpolated in log-log; beyond the largest block it continues with the
     local slope, clipped to 0..1.
   * Without a field mask it falls back to a power law `sigma_N = sigma_1 N^alpha` fitted in the sky box
     (`alpha` clipped to 0.5..1).
   * Why not just the power law: on AGEL053349 the measured curve is `r = 0.94, 2.6, 4.0, 5.2, 6.1, 8.5, 9.0`
     for N = 1, 4, 9, 16, 25, 64, 100. A power law fitted in a 12x12 box was 20-30 % too low in variance for
     N = 4-25 (typical apertures) and ~20 % too high at N = 100, because the correlation saturates.
4. **Background error** `bg_var(lambda)` is the variance of the background estimate, fully correlated across
   every spaxel of an aperture:
   * statistical part = `(sigma_1 x factor(n_box))^2 / n_box^2 x pi/2` (median of `n_box` correlated spaxels);
   * plus the squared **offset of the sky box from the field mean** background (`bg_box - mean over source-free
     boxes`), minus the part already counted. The auto-chosen sky box is the faintest region, so it is biased
     low relative to the rest of the field. On AGEL053349 this offset is ~0.3 sigma_1 per spaxel, ~10x the
     statistical error, and the empty apertures show exactly that positive mean flux (+0.4-0.6 sigma of the sum);
   * if no empirical curve is available, the box-to-box scatter of the background is added too (with the
     curve it is already inside `r(N)`, because block sums are taken about their own mean).

**Not modelled:** source photon noise (Poisson noise of the object itself; negligible for faint lens/arc
spectra, not for a bright star); flat-field and flux-calibration errors; sky-line residuals beyond what the
per-wavelength scatter of the box captures (sky-line windows are masked in fits instead).

## 3. Extraction (`extraction.py`)

**Aperture sum** (`extract_sum`), with fractional mask `m_i`, weights `w_i` (= `m_i`, or `m_i x` white-light
intensity), area `N = sum m_i`, valid weight `W = sum w_i` at that wavelength:

* flux `S = N sum w_i (f_i - bg) / W` (NaN spaxels drop out of that channel and the sum is rescaled to the full
  area, so the flux scale is wavelength independent);
* variance `V = N^2 sum w_i^2 v_i / W^2  x  c(N_eff)^2  +  N^2 bg_var`, where `v_i` is the per-spaxel variance,
  `N_eff = (sum w)^2 / sum w^2` is the effective number of spaxels (smaller than `N` for intensity weighting),
  and `c = sqrt(r(N_eff))` is the correlation inflation of section 2.

**Spectral deblend** (`deblend`): weighted linear least squares of K spatial templates (plus optional flat
background) per wavelength. Coefficient covariance `C = (A^T W A)^-1` gives `var_k = C_kk x c(N_eff,k)^2 x nk^2`,
so the **blending covariance is included**: two overlapping objects are each measured less precisely than either
alone. The background error enters as `(sum_j Pinv_kj)^2 bg_var`, the sensitivity of coefficient k to a flat
background error.

**Combining and editing spectra**

* *Group combination of deblended members* (`correlated_sum`): deblend returns scaled copies of ONE fitted component, so
  their fluxes add and their sigmas add linearly (fully correlated). The combined S/N equals one member's, with no
  sqrt(N) gain. (Treating them as independent had overstated S/N by sqrt(N) and the noise by up to 1.7x.)
* *Group combination of `sum`-extracted members* (`inverse_variance_combine`): pixel-by-pixel inverse-variance weighted mean of the images of
  one source (lensing is achromatic). The combined variance is `1 / sum(1/var)`; **no covariance between images is
  modelled**, so the shared background error (same sky box for all of them) is treated as independent. For
  faint images where `bg_var` matters this makes the combined error somewhat too small.
* *Manual / automatic subtraction* of a contaminating spectrum: `var_target += scale^2 var_contaminator`. The
  covariance between target and contaminator (they come from neighbouring apertures) is ignored.
* *Spike rejection*: single-pixel > 7 sigma outliers are set to NaN (no error change).
* *Display smoothing* is for plots only and never feeds a fit.

## 4. Preparing the spectrum for pPXF (`ppxf_fit.build_fit_spectrum`)

* The arms are spliced at the centre of their overlap and the flux and variance are **log-rebinned once**.
  `log_rebin` is linear, so rebinning the variance column gives `sum_i w_ik var_i`, but the variance of the
  rebinned flux is `sum_i w_ik^2 var_i`. The pipeline multiplies by `c_k = sum_i w_ik^2` (`_rebin_variance_factor`;
  ~0.7 on average for KCWI, whose native pixel is close to the log pixel). Before this fix the variance of every
  fit spectrum was overestimated by ~25 %. After it, noise-only spectra have scatter/noise = 1.02.
* The red arm is multiplied by a fitted relative scale `scale_r` (when `fit_red_scale` is on). The uncertainty of
  `scale_r` is **not** propagated into z or sigma (it is a smooth multiplicative factor and does not move
  lines).

## 5. Continuum (pPXF) errors (`ppxf_fit.fit_at_z`, `bootstrap_fit`, `systematic_sweep`)

1. **Resolution matching.** If the galaxy is sharper than a template's native resolution (kc96 5 A, E-MILES
   2.5 A against KCWI blue 2-3 A rest) the *galaxy* is smoothed to the template floor. The noise array is left
   at its nominal per-pixel value. This is deliberate: smoothing lowers the per-pixel scatter but correlates
   neighbouring pixels, adding no information, and the nominal noise is the correct weight for broad features
   and conservative for features narrower than the kernel.
2. **chi2/dof calibration.** Raw pPXF chi2/dof is biased *low* by the mean variance reduction `rho` of the
   smoothing (`rho = 1/sqrt(1 + 4 pi s^2)` per pixel for a Gaussian kernel of s pixels; 0.09-0.12 for kc96 on
   KCWI blue). The earlier AGEL053349 chi2/dof ~ 0.1 was this effect, **not** an overestimated noise. The pipeline
   reports `chi2 = chi2_raw / rho` (both are stored: `chi2_raw`, `smooth_rho`). For pure-noise empty apertures
   the calibrated value is ~2, not 1: the data have spectral red noise (smooth background residuals) that
   smoothing cannot suppress and that this white-noise calibration does not remove.
3. **Formal errors.** pPXF's covariance error on V and sigma, multiplied by `sqrt(max(chi2, 1))` (calibrated chi2).
   `z_err = (1+z) V_err / c`.
4. **Bootstrap** (`n_bootstrap`, default 100, `bootstrap_method`):
   * `mc` (default): re-fit `best-fit model + Gaussian(noise)` with the nominal noise array;
   * `wild`: re-fit `model + eps_i x residual_i` (eps = +-1) with the *local* residual scatter as the noise;
     robust to a wrong noise model but its sign flips destroy any correlation in the residuals.
   Needs >= 50 % converged fits, otherwise the formal errors are kept (with a flag).
5. **Adopted statistical errors:** `z_err = max(formal, bootstrap)`; `sigma_err = bootstrap` (or formal if the
   bootstrap failed or is off). A note is added if the bootstrap z error is > 3x the formal one.
6. **Systematics** (`sweep_degrees`, default 0,1,3,4; `sweep_add_degrees`, default 0,1,2,3; `sweep_libraries`,
   default none): the whole fit is repeated with each multiplicative-polynomial degree / additive-polynomial degree /
   template library. `z_sys_err` and `sigma_sys` are the
   standard deviations of z and sigma over the variants (the baseline fit is not in the sample).
7. **Kinematics flags** (`kinematics_ok`): S/N per A < `snr_min_kinematics`; sigma on the 20-600 km/s bounds;
   sigma below half a pixel; empirical templates (~5 A) cannot constrain sigma at KCWI resolution. A status
   cap applies for chi2 > 5, a collapsed model amplitude, or a weak scan (see section 8).

**IGM (`source_apply_igm`):** when on, source templates carry the mean Madau (1995) IGM transmission at the
trial z. The sightline-to-sightline scatter of the IGM and its uncertainty are not propagated, so the
difference between a fit with and without it (z shifted by ~0.005 on AGEL053349) is now **computed and added in
quadrature to `z_sys_err`** (the fit is repeated with IGM off; the shift is also stored as
`detail.igm_shift_z` / `igm_shift_kms` and noted in `report.md`). Sightline-to-sightline scatter about the mean curve
is still not modelled, so treat the quoted z as good to about this amount.

**LSF variation (optional, `lsf_variation = 'per_slice'`).** Adds the sigma shift implied by the aperture-weighted slice LSF
(from sky lines in a cube that still contains the sky) to `sigma_sys` in quadrature, with a note in the report (see
`science_notes.md`, “Instrumental resolution”). With the default (off) it is **not modelled**: the instrumental FWHM is assumed
(typed value, else the Keck-table value, or sky-line measurement if chosen) and its uncertainty is not
propagated into sigma (sigma is measured relative to the quadrature-matched resolution); the wavelength
calibration / heliocentric correction (`velocity_correction`); template-library error unless the library sweep
is on; stellar-population degeneracies beyond the polynomial sweep.

## 6. Line-fit errors (`linefit.py`)

* **Noise is self-calibrated.** The line spectrum uses `noise = sqrt(var) x s_loc`, where `s_loc` is the local
  (300 A running median) ratio of the robust residual scatter to the nominal sigma, clipped to 0.7-6. Line fits
  are therefore independent of an error in the extraction noise model, and they absorb continuum-subtraction
  scatter.
* **Joint fit** of v_sys, sigma_v and one velocity offset per line *class* (ISM absorption, resonant emission)
  relative to the systemic (nebular / stellar-absorption) lines, with free local baselines. Errors from the
  Jacobian, `cov = (J^T J)^-1 x max(chi2_red, 1)`; `z_err = (1+z) sigma_v-shift error / c`.
* **Per-line S/N**: amplitude over its error from the linear solve, covariance scaled by `max(chi2_red, 1)`.
  Detection threshold `detect_snr` (default 3). Per-line redshifts come from separate one-parameter fits with
  the same scaling.
* **Systematic**: `z_sys_err = (1+z) x 30 km/s / c` when a systemic tracer (nebular or stellar-absorption line)
  is detected. If only outflow/resonant lines are detected the line class's typical offset and scatter
  (`KIND_OFFSET_KMS`: ISM absorption -150 +- 150, resonant emission +200 +- 250 km/s) are attached and the
  systemic estimate `z_sys_estimate` is given. **If Lyα is the only detected line the resonant-emission systematic (±250 km/s) applies and the aperture is flagged**
  (the Lyα peak sits +100…+500 km/s redward of the systemic redshift and nothing else constrains the systemic
  redshift; the larger value is kept on purpose, to over- rather than under-estimate); the flag is “Lyα is the ONLY detected line” in `report.md`, with
  `detail.lya_only` in `results.json`. Not added when any nebular/stellar line is detected. The fitted class offsets and their errors are shown in the
  line-fit plot titles.
* **Look-elsewhere significance** (`null_score_threshold`): the complete scan is re-run on copies of the residual
  spectrum with signs flipped in 7-pixel blocks (destroys lines, keeps pixel noise and local correlation); a
  candidate is only called significant above the 95th percentile of the null maxima.

**Known limitation (measured, not corrected): pixel-to-pixel correlation along wavelength.** The line-fit and
pPXF errors treat spectral pixels as independent, but DRP resampling correlates neighbouring channels. Injecting
lines into real blank-sky apertures of real cubes (AGEL013322 red, AGEL053349 blue, 29-spaxel apertures, 150 Å
filter, default masks) gave a lag-1 autocorrelation of ≈0.6 (red) / ≈0.2 (blue), and the scatter of the fitted z was
≈1.4–1.6× (red) and ≈1.1–1.2× (blue) the reported error — matching √(1+2Σρ_k) for those correlations. Quoted line-fit
z errors are therefore optimistic by roughly that factor; this has not been applied.

## 7. Cross-checks that use the errors (flags, not inflated errors)

| Check | Statistic | Consequence |
|---|---|---|
| Blue-only vs red-only continuum fits | `|dz| / sqrt(e_b^2 + e_r^2)` > 3 | flag |
| Stellar-line z vs pPXF z (deflector) | `|dz| / sqrt(e1^2 + formal^2)` > 3 with >= 2 lines | flag |
| Line z vs continuum z | same, with the adopted errors | flag |
| Line-z consistency within the systemic class | chi2 of per-line redshifts > 3 dof + 6 | flag |
| Images in one group | `|dz| / sqrt(e_a^2 + e_b^2 + sys_a^2 + sys_b^2)` > 3 | combined spectrum capped at tentative |
| Unlinked regions at one redshift | same statistic < 3 or < 300 km/s | "same plane?" hint |

## 8. Status (secure / tentative / unconstrained / failed / none)

Statuses are not error bars, but they encode when the error bars should not be trusted.
`secure` is capped to `tentative` for: calibrated chi2/dof > 5; a continuum scan whose best candidate scores < 2
(a typed or restored z now triggers that scan after the fit, so it is checked too); a scan that does not pick out
the supplied z; line scores below the look-elsewhere threshold; fewer than `min_lines_secure` independent lines;
disagreeing group images. `failed` is set when the model amplitude is outside 0.5-2x the data.

## Checking it: the noise audit

`kcwilensfit audit config.json` (or `Pipeline.audit_noise()`) runs three tests on source-free parts of the same
cube and prints the result:

1. the empirical `r(N)` against the curve the pipeline applies;
2. an **empty-aperture test**: each aperture's mask is slid to every source-free position of the field and
   extracted with the production code; the scatter of those spectra (about zero, i.e. *including* the background
   offset, which the error model treats as an error) is compared with the predicted variance. `mse_ratio` ~ 1 means
   the error bars are right;
3. the mean offset of empty apertures in units of the predicted sigma.

On AGEL053349 after the fixes `mse_ratio` = 0.88-0.95 for all seven apertures (16-84 spaxels). Caveats: the
field supplies both the curve and the test, so it validates the implementation and the aperture-size
extrapolation rather than being an independent measurement; it is uniform-weight (intensity weighting depends on
the image); and with few empty positions (large apertures) the ratio is noisy, so the trial count is printed.

## Known gaps

1. Source photon noise, flat-field and flux-calibration errors are not modelled.
2. The shared background error is treated as independent when images are combined (section 3).
3. Spectral red noise leaves chi2/dof ~ 2 for noise-only spectra (section 5); thresholds assume ~1.
4. Instrumental FWHM, wavelength calibration and velocity-correction uncertainties are not propagated. The sky-line
   zero-point check (`skylines.py`) measures the per-arm offset (typically +-6-10 km/s) and the blue-red difference but
   its error is not added to `z_err`; AGEL013322 shows ~+33 +- 11 km/s between the arms unless `velocity_correction`
   is `sky_helio`.
4b. SSP template ages are capped at the age of the Universe at the fitted z (Planck18, rounded down to 0.5 Gyr).
5. Template-library systematics are only included if `sweep_libraries` is set.
5b. IGM transmission is the mean Madau (1995) curve; its scatter is not propagated (see section 5).
6. The statistical and systematic terms are reported separately; there is no single combined error.
