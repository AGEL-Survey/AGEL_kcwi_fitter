"""Sphinx configuration for the kcwilensfit documentation."""
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "kcwilensfit"
author = "kcwilensfit developers"
copyright = "kcwilensfit developers"

try:
    from kcwilensfit import __version__ as release
except Exception:  # package not importable (e.g. missing deps): fall back
    release = "0.2.0"
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "amsmath"]
myst_heading_anchors = 3

# The Tk GUI and pPXF are heavy / need a display; docs must build without them.
autodoc_mock_imports = ["tkinter", "ppxf"]
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "astropy": ("https://docs.astropy.org/en/stable/", None),
}

html_theme = "sphinx_rtd_theme"
html_theme_options = {'navigation_depth': 3}
html_title = f"kcwilensfit {release}"
html_static_path = ["_static"]
