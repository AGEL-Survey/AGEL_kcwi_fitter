# Known limitations

* No telluric correction (bands are masked); no flux calibration beyond what the DRP provides.
* Source photon noise is not in the noise model (pPXF errors are rescaled by √(χ²/dof) when χ² > 1).
  How every error is calculated and propagated: [error budget](error_budget.md).
* Velocity dispersions need S/N ≳ 10 Å⁻¹ and an aperture free of contaminating arc light. Quote σ_e
  only with the aperture and aperture-correction conventions of your paper.
* Region angles from sky-coordinate files assume a (near) north-up cube.
* Validated on synthetic compound-lens cubes with known truth (`tests/`, `kcwilensfit demo`) and run
  on real AGEL cubes. Please report problems with a copy of `config_used.json` and the log.

More in [science notes §7](science_notes.md) and the *Known gaps* section of the
[error budget](error_budget.md).
