# Python API

The CLI and GUI are thin wrappers around {class}`~kcwilensfit.pipeline.Pipeline`.

## One call

```python
from kcwilensfit import Pipeline, load_config

cfg = load_config("my.json")
pipe = Pipeline(cfg)
results = pipe.run_all(save=True)       # {aperture id: ApertureResult}

for aid, r in results.items():
    print(aid, r.role, r.status, r.z, r.z_err, r.sigma, r.sigma_err)
```

## Stage by stage

```python
from kcwilensfit import Pipeline, defaults

cfg = defaults()
cfg.update(blue_cube="blue_icubes.fits", red_cube="red_icubes.fits", output_dir="out")
pipe = Pipeline(cfg)

pipe.load()
pipe.estimate_sky()
pipe.set_apertures([
    {"id": "lens", "role": "deflector", "x": 20.5, "y": 31.0, "a": 4.0, "b": 4.0},
    {"id": "arcA", "role": "source", "group": "S1", "x": 12.0, "y": 25.0, "a": 2.5, "b": 2.5},
])
pipe.extract()

scans = pipe.scan("arcA")                # candidate redshifts
res = pipe.fit_aperture("arcA")          # or pass z_guess=...
pipe.summarize()

from kcwilensfit.report import save_outputs
save_outputs(pipe)
```

Pass `log=callable` to `Pipeline(...)` to redirect progress messages (default: `print`). Long
methods accept a `progress(fraction, message)` callback, which may raise
{class}`~kcwilensfit.redshift.Cancelled` to abort.

## Results

Each fit returns an {class}`~kcwilensfit.redshift.ApertureResult` (`z`, `z_err`, `z_sys_err`,
`status`, `sigma`, `sigma_err`, `sigma_sys`, `kinematics_ok`, `flags`, `notes`, …).
`pipe.results` holds all of them; `pipe.system_rows` and `pipe.system_messages` hold the
lens-system consistency table and messages.

## Configuration

{func}`kcwilensfit.schema.defaults` returns every setting; {func}`~kcwilensfit.schema.load_config`
and {func}`~kcwilensfit.schema.save_config` read and write JSON; {func}`~kcwilensfit.schema.validate`
lists problems. See the [configuration reference](config_reference.md).

For the full module listing see the [API reference](api/index.rst).
