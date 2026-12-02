# kcwilensfit

**Redshifts and stellar kinematics of strong gravitational lenses from Keck KCWI (blue) + KCRM
(red) integral-field cubes** — compound-lens aware, driven from a tabbed GUI or one command-line
call from the same JSON settings file.

For every deflector and every lensed source image the pipeline produces

* a **secure / tentative / failed redshift** with statistical *and* systematic errors,
* the deflector's **stellar velocity dispersion** with a systematic budget and reliability flag,
* a lensing-geometry **consistency report**: is each source behind the lens, do all images of a
  source agree, how many redshift planes does a compound lens have?

```text
1 Data & instrument → 2 Noise & sky → 3 Apertures → 4 Extraction → 5 Redshift & kinematics → 6 Output
```

## Where to start

```{list-table}
:widths: 28 72
* - [Installation](installation.md)
  - conda / pip, requirements, template caches.
* - [Quickstart](quickstart.md)
  - Verify the install with the synthetic compound lens, then run your own cubes.
* - [The GUI](gui.md)
  - Tab-by-tab walk-through.
* - [Command line](cli.md)
  - `run`, `audit`, `fields`, `demo`, `init-config`.
* - [Outputs](outputs.md)
  - Every file written, and how to resume a session.
* - [Pipeline stages](pipeline.md)
  - What each stage does, and which module implements it.
* - [Python API](python_api.md)
  - Drive the `Pipeline` object from a script or notebook.
```

## Reference and methodology

* [Configuration reference](config_reference.md) — every setting, its default and description.
* [Science notes](science_notes.md) — why every default is what it is.
* [Error budget](error_budget.md) — how each uncertainty is calculated and propagated.
* [API reference](api/index.rst) — module-by-module autodoc.

## Citation

Please cite pPXF (Cappellari & Emsellem 2004; Cappellari 2017, 2023), the E-MILES library
(Vazdekis et al. 2016) if used, and Kinney et al. (1996) for the empirical templates.

```{toctree}
:hidden:
:caption: User guide

installation
quickstart
gui
cli
outputs
```

```{toctree}
:hidden:
:caption: How it works

pipeline
science_notes
error_budget
limitations
```

```{toctree}
:hidden:
:caption: Reference

config_reference
python_api
api/index
```
