# Command line

```text
kcwilensfit gui [config.json]       open the graphical interface
kcwilensfit run config.json         run every stage headlessly and write the outputs
kcwilensfit init-config out.json    write a config file with all defaults
kcwilensfit demo [folder] [--run]   create synthetic compound-lens cubes + config (and run them)
kcwilensfit fields                  print every setting with its default and explanation
kcwilensfit audit config.json       check predicted errors against empty-aperture scatter
```

`python -m kcwilensfit <command>` is equivalent.

## `run`

```bash
kcwilensfit run my.json [-o OUTDIR] [--no-save]
```

Runs load → sky/noise → apertures → extraction → fits → outputs. `-o` overrides `output_dir`;
`--no-save` skips writing files. The config is validated first; problems are listed and the
command exits with status 2. A one-line-per-aperture summary is printed at the end:

```text
lens   deflector  secure  z=0.62013 ± 0.00004 (...) , sigma=287±12 km/s
arcA   source     secure  z=1.30021 ± 0.00006 (...)
```

If you give a `region_file` without roles, apertures default to `source` unless their label contains
`defl`/`lens`/`lrg`; a note is logged. Set `auto_group_regions` to apply proposed groups
automatically — otherwise they are only logged.

## `init-config`

Writes every default to a JSON file (default name `kcwilensfit_config.json`).

## `fields`

Prints every setting with its type, default and description — the same text as the
[configuration reference](config_reference.md).

## `demo`

```bash
kcwilensfit demo [folder] [--run]
```

Writes synthetic cubes and `demo_config.json` to `folder` (default `kcwilensfit_demo`), prints the
injected truth, and with `--run` processes it.

## `audit`

```bash
kcwilensfit audit my.json
```

Loads, extracts, and compares the pipeline's *predicted* error on an extracted spectrum with the
scatter of identical apertures placed on empty sky. Nothing is written. See the audit section of
the [error budget](error_budget.md).
