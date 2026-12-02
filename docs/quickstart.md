# Quickstart

## 1. Check the install on synthetic data

```bash
kcwilensfit demo my_demo --run
```

`demo` writes synthetic KCWI and KCRM cubes and a `demo_config.json` into `my_demo/`, prints the
**truth** it injected, then runs every stage and prints a summary. The synthetic system is a
deflector at z = 0.62 with source planes at z = 1.30 and z = 2.09. Without `--run` it only writes
the files, so you can open them in the GUI:

```bash
kcwilensfit gui my_demo/demo_config.json
```

## 2. Run your own target

Create a config with every default, then fill in the cubes and apertures:

```bash
kcwilensfit init-config my.json
```

Edit at least:

| key | meaning |
|---|---|
| `blue_cube`, `red_cube` | reduced intensity cubes (either may be empty) |
| `output_dir` | where results are written |
| `apertures` **or** `region_file` | what to extract (see below) |

A template is in `examples/example_config.json`. Then:

```bash
kcwilensfit run my.json
```

### Defining apertures

Either list them in the config:

```json
"apertures": [
  {"id": "lens",  "role": "deflector", "shape": "ellipse", "x": 20.5, "y": 31.0, "a": 4.0, "b": 3.0, "angle": 30},
  {"id": "arcA",  "role": "source", "group": "S1", "shape": "circle", "x": 12.0, "y": 25.0, "a": 2.5}
]
```

or give a DS9 region file (`region_file`), pixel or WCS (fk5/icrs). Name regions with
`# text={name}`; labels containing `defl`, `lens` or `lrg` become deflectors, everything else
defaults to `source`. **Always check the roles** — the CLI warns when it had to guess them.
See `examples/lens_regions_fk5.reg`.

Images of the same source share a `group`; their spectra are combined (lensing is achromatic).

## 3. Use the GUI instead

```bash
kcwilensfit gui          # or: kcwilensfit gui my.json
```

Every input is pre-filled with a documented default and described on screen. See [The GUI](gui.md).

## 4. Read the results

Open `output_dir/report.md` first, then `redshifts.csv`. Details in [Outputs](outputs.md).

:::{admonition} Before you trust a σ
:class: warning
Velocity dispersions need S/N ≳ 10 Å⁻¹ and an aperture free of contaminating arc light. Read the
[known limitations](limitations.md).
:::
