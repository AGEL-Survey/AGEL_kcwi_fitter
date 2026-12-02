# Installation

## With conda (recommended)

```bash
git clone <this repo> && cd kcwi_lensfit
conda env create -f environment.yml
conda activate kcwilensfit
```

The environment pins Python 3.11 and includes `tk` for the GUI.

## With pip

```bash
pip install -e .            # package + dependencies
pip install -e .[test]      # plus pytest
```

## Requirements

* Python ≥ 3.9
* numpy ≥ 1.22, scipy ≥ 1.8, astropy ≥ 5.2, matplotlib ≥ 3.6
* [pPXF](https://pypi.org/project/ppxf/) ≥ 9.1
* Tkinter, for the GUI only. It is bundled with python.org and conda Python;
  on Debian/Ubuntu use `sudo apt install python3-tk`. Headless (`run`) use does not need it.

## Template libraries

Stellar-population libraries (E-MILES, FSPS, …) are downloaded once on first use into
`~/.cache/kcwilensfit`. Set `KCWILENSFIT_CACHE` to use another location (useful on clusters).

The Kinney–Calzetti empirical galaxy templates ship with the package, so redshift-only use of
blue star-forming sources works offline.

## Check the install

```bash
kcwilensfit demo --run
```

This builds a synthetic compound lens with a known answer and runs the whole pipeline
(~2 minutes). See the [quickstart](quickstart.md).

## Running the tests

```bash
pytest -q               # fast unit tests
pytest -q -m slow       # full synthetic compound-lens recovery
```
