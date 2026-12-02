"""Header-reference files: the full original FITS header of a Keck cube, saved as text.

The cubes distributed through a collaboration database are often resampled products whose header keeps only the
WCS (e.g. 28 cards for a blue cube) -- the DRP keywords (``SKYCOR``, ``DARCOR``, ``WAVGOOD0/1``, grating, airmass ...)
are gone.  A ``*_hdrReference.txt`` file written from the original reduction restores them.  Its lines look like

    KEYWORD: value -- comment

(``HISTORY`` / ``COMMENT`` blocks and instrument-server prose are ignored).  Only a short whitelist of keywords is
ever used, and only to FILL keywords that the cube header lacks; a keyword the cube carries itself always wins.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

# keywords copied into a cube header that lacks them (what the pipeline reads or reports)
FILL_KEYS = (
    "WAVGOOD0", "WAVGOOD1", "WAVALL0", "WAVALL1", "WAVMID",
    "SKYCOR", "SKYMAST", "SKYSCL", "DARCOR", "DARANG", "DAREFWL", "DARPADX", "DARPADY",
    "AIRMASS", "PARANG", "BGRATNAM", "RGRATNAM", "IFUNAM", "BINNING", "BUNIT",
)
# keywords only reported (never copied)
REPORT_KEYS = ("AVWVSIG", "EXPTIME", "TELAPSE", "STDCOR", "EXTCOR", "FLATCOR", "SCATCOR", "DARKSUB", "CTYPE3", "NAXIS3",
               "CRVAL3", "CD3_3", "CDELT3")

_LINE = re.compile(r"^([A-Z][A-Z0-9_\-]{0,7}):\s*(.*)$")


def _convert(txt: str):
    t = txt.strip()
    if t == "True":
        return True
    if t == "False":
        return False
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def parse_header_reference(path: str) -> Dict:
    """``{KEYWORD: value}`` from a header-reference text file (the LAST occurrence of a repeated keyword wins, and the
    DRP keywords sit at the end of the file); plus ``'_drp'`` = the DRP version string if one is recorded."""
    path = os.path.expanduser(path)
    out: Dict = {}
    drp: Optional[str] = None
    with open(path, "r", errors="replace") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if "DRP Version" in line or "DERP Version" in line:
                m = re.search(r"(K?\w*\s?DE?RP Version:\s*[^\n]+)", line)
                if m and drp is None:
                    drp = m.group(1).strip()
            m = _LINE.match(line)
            if not m or m.group(1) in ("HISTORY", "COMMENT"):
                continue
            val = m.group(2).split(" -- ")[0]
            out[m.group(1)] = _convert(val)
    if not out:
        raise ValueError(f"'{os.path.basename(path)}': no 'KEYWORD: value' lines found -- not a header-reference file?")
    if drp:
        out["_drp"] = drp
    return out


def fill_header(header, ref: Dict) -> List[str]:
    """Copy the whitelisted keywords that ``header`` lacks (in place); returns the keywords copied."""
    got = []
    for k in FILL_KEYS:
        if k in ref and k not in header:
            try:
                header[k] = ref[k]
                got.append(k)
            except Exception:
                pass
    return got


def consistency(ref: Dict, header) -> List[str]:
    """Reasons to doubt that ``ref`` belongs to the cube whose header is ``header`` (empty = consistent)."""
    bad = []
    for k, tol in (("CRVAL3", 1.0), ("NAXIS3", 0)):
        if k in ref and k in header:
            try:
                if abs(float(ref[k]) - float(header[k])) > tol:
                    bad.append(f"{k}: reference {ref[k]} vs cube {header[k]}")
            except (TypeError, ValueError):
                pass
    return bad


def summary_lines(ref: Dict, copied: List[str]) -> List[str]:
    """Human-readable provenance lines for the log / report."""
    out = []
    if ref.get("_drp"):
        out.append(f"reduced with {ref['_drp']}")
    if "SKYCOR" in ref:
        out.append(f"SKYCOR = {ref['SKYCOR']}" + (f", master sky {ref['SKYMAST']}, scale {ref.get('SKYSCL')}" if ref.get("SKYMAST") else ""))
    if "DARCOR" in ref:
        out.append(f"DARCOR = {ref['DARCOR']}" + "".join(f", {k}={ref[k]}" for k in ("DARANG", "DAREFWL") if k in ref))
    if "WAVGOOD0" in ref:
        out.append(f"WAVGOOD = {ref['WAVGOOD0']:.1f}-{ref['WAVGOOD1']:.1f} A"
                   + (f" (cube coverage {ref['WAVALL0']:.1f}-{ref['WAVALL1']:.1f} A)" if "WAVALL0" in ref else ""))
    if "AVWVSIG" in ref:
        out.append(f"wavelength-solution scatter per bar AVWVSIG = {ref['AVWVSIG']:.3f} A (arc-fit residual, not the LSF)")
    if copied:
        out.append("filled into the cube header: " + ", ".join(copied))
    return out
