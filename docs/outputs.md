# Outputs

Everything is written to `output_dir/` by **Save all outputs** (GUI) or `kcwilensfit run`.

| file | contents |
|---|---|
| `report.md` | human-readable summary: results, flags, redshift ladder, system messages |
| `redshifts.csv` | one row per aperture: z, errors, status, σ, flags, aperture/seeing/resolution context |
| `results.json` | the same plus notes, per-aperture detail and the lens-system ladder |
| `spectra.fits` | all extracted spectra (wave, flux, variance, mask) for every aperture and arm |
| `spectra/*.ecsv` | the same as ASCII, one file per aperture and arm |
| `figures/*.png` | apertures, sky/noise, deblend, spectra+z, scans, fits, line fits, bootstrap, ladder |
| `config_used.json` | exact settings and apertures; re-run with `kcwilensfit run output/config_used.json` |

Each can be switched off with `save_fits_bundle`, `save_ascii_spectra` and `save_plots`.

If `output_dir` is not writable the pipeline falls back to `~/kcwilensfit_output/<target>` and logs
a warning.

## Result columns

Key columns of `redshifts.csv`:

| column | meaning |
|---|---|
| `role`, `group` | deflector / source / other; the source group the aperture belongs to |
| `method` | which estimate was adopted: line fit or continuum template fit |
| `status` | `secure`, `tentative`, `unconstrained`, `failed` or `none` ([definitions](error_budget.md)) |
| `z`, `z_err`, `z_sys_err` | redshift, statistical error, systematic error |
| `sigma_kms`, `sigma_err_kms`, `sigma_sys_kms` | velocity dispersion with statistical and systematic errors |
| `kinematics_reliable` | the reliability flag for σ |
| `snr_per_A`, `chi2_red` | fit quality |
| `flags` | semicolon-separated cross-check warnings |
| `ap_*`, `seeing_fwhm_arcsec`, `fwhm_inst_*`, `sigma_inst_*` | the context needed to quote σ_e consistently |

## Resuming

Use **Restore previous session…** in the GUI and choose an output folder. Settings and apertures
are reloaded from `config_used.json`, the cubes are re-loaded and re-extracted, and each redshift
in `results.json` is re-fitted from its saved value.
