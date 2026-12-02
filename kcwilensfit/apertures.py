"""Aperture geometry: mask rendering, DS9 region import, automatic peak detection.

Conventions
-----------
* Pixel coordinates are **0-indexed**, ``x`` along the last (column) axis, ``y`` along rows; pixel
  centres are at integer coordinates.  DS9 'image'/'physical' coordinates are 1-indexed and are
  converted on import.
* Apertures are defined once, in the *reference* (blue) cube's pixels, and mapped to the red arm
  through the arm registration (see :mod:`kcwilensfit.registration`).
* Masks are **fractional** (sub-pixel coverage in [0, 1]) rather than binary, so a half-covered
  edge spaxel contributes half its flux -- smooth, unbiased aperture photometry.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .schema import APERTURE_DEFAULTS, normalise_aperture


@dataclass
class Aperture:
    id: str
    role: str = "source"
    group: str = ""
    shape: str = "circle"
    x: float = 0.0
    y: float = 0.0
    a: float = 3.0
    b: float = 3.0
    angle: float = 0.0
    profile: str = "auto"
    mode: str = "auto"
    z_known: Optional[float] = None
    z_min: Optional[float] = None
    z_max: Optional[float] = None
    # optional sky definition (region files in fk5/icrs): mapped to each cube through ITS OWN WCS
    ra: Optional[float] = None          # deg
    dec: Optional[float] = None         # deg
    a_as: Optional[float] = None        # arcsec (radius / semi-major / width)
    b_as: Optional[float] = None        # arcsec (semi-minor / height)
    # polygon vertices: reference-arm pixels [(x, y), ...] and (when defined on the sky) [(ra, dec), ...] in deg
    verts: Optional[list] = None
    verts_sky: Optional[list] = None
    # provenance from the region file (not saved): the raw label and DS9 tags, used to propose groups
    src_name: str = field(default="", compare=False)
    tags: tuple = field(default=(), compare=False)

    @property
    def has_sky(self) -> bool:
        return self.ra is not None and self.dec is not None

    @classmethod
    def from_dict(cls, d: dict) -> "Aperture":
        d = normalise_aperture(d)
        return cls(id=d["id"], role=d["role"], group=d["group"], shape=d["shape"], x=d["x"], y=d["y"],
                   a=d["a"], b=d["b"], angle=d["angle"], profile=d["profile"], mode=d["mode"],
                   z_known=None if d["z_known"] == "" else float(d["z_known"]),
                   z_min=None if d["z_min"] == "" else float(d["z_min"]),
                   z_max=None if d["z_max"] == "" else float(d["z_max"]),
                   ra=None if d.get("ra", "") == "" else float(d["ra"]),
                   dec=None if d.get("dec", "") == "" else float(d["dec"]),
                   a_as=None if d.get("a_as", "") == "" else float(d["a_as"]),
                   b_as=None if d.get("b_as", "") == "" else float(d["b_as"]),
                   verts=_pairs(d.get("verts")), verts_sky=_pairs(d.get("verts_sky")))

    def to_dict(self) -> dict:
        d = dict(id=self.id, role=self.role, group=self.group, shape=self.shape, x=self.x, y=self.y,
                 a=self.a, b=self.b, angle=self.angle, profile=self.profile, mode=self.mode,
                 z_known="" if self.z_known is None else self.z_known,
                 z_min="" if self.z_min is None else self.z_min,
                 z_max="" if self.z_max is None else self.z_max,
                 ra="" if self.ra is None else self.ra, dec="" if self.dec is None else self.dec,
                 a_as="" if self.a_as is None else self.a_as, b_as="" if self.b_as is None else self.b_as)
        if self.verts:
            d["verts"] = [[float(x), float(y)] for x, y in self.verts]
        if self.verts_sky:
            d["verts_sky"] = [[float(x), float(y)] for x, y in self.verts_sky]
        return d

    @property
    def semi_axes(self) -> Tuple[float, float]:
        """Half-extents (used for window sizes and as the starting size of a galaxy profile).
        annulus: the OUTER radius twice; polygon: half the bounding box."""
        if self.shape in ("circle", "annulus"):
            return self.a, self.a
        if self.shape == "box":
            return self.a / 2.0, self.b / 2.0
        return self.a, self.b

    @property
    def effective_profile(self) -> str:
        if self.profile != "auto":
            return self.profile
        return "sersic" if self.role == "deflector" else "mask"

    def moved(self, dx: float = 0.0, dy: float = 0.0, scale: float = 1.0) -> "Aperture":
        """Copy translated by (dx, dy) pixels with sizes multiplied by ``scale`` (about the centre)."""
        out = replace(self, x=self.x + dx, y=self.y + dy, a=self.a * scale, b=self.b * scale)
        if self.verts:
            out.verts = [(self.x + dx + scale * (vx - self.x), self.y + dy + scale * (vy - self.y))
                         for vx, vy in self.verts]
        return out


def _pairs(v) -> Optional[list]:
    """Vertex list from a dict value (list of pairs, or None / '' / []) -> list of float tuples."""
    if v is None or isinstance(v, str) or len(v) == 0:
        return None
    return [(float(p[0]), float(p[1])) for p in v]


def polygon_geometry(verts: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    """(x, y, a, b) of a polygon: bounding-box centre and half-extents (what the table and the window sizes use)."""
    xs = [float(v[0]) for v in verts]; ys = [float(v[1]) for v in verts]
    return 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys))


def polygon_area(verts: Sequence[Tuple[float, float]]) -> float:
    v = np.asarray(verts, float)
    x, y = v[:, 0], v[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _axes_sky_orientation(wcs):
    """(theta_x, parity): sky angle (deg, in the East-North basis) of the pixel +x axis, and
    +1/-1 according to whether rotating x -> y is counter-clockwise/clockwise on the sky."""
    cx, cy = (wcs.wcs.crpix[0] - 1, wcs.wcs.crpix[1] - 1)
    a = wcs.pixel_to_world(cx, cy)
    bx = wcs.pixel_to_world(cx + 1.0, cy)
    by = wcs.pixel_to_world(cx, cy + 1.0)
    cosd = np.cos(np.deg2rad(a.dec.deg))
    vx = np.array([(bx.ra.deg - a.ra.deg) * cosd, bx.dec.deg - a.dec.deg])
    vy = np.array([(by.ra.deg - a.ra.deg) * cosd, by.dec.deg - a.dec.deg])
    thx = float(np.degrees(np.arctan2(vx[1], vx[0])))
    parity = 1.0 if (vx[0] * vy[1] - vx[1] * vy[0]) > 0 else -1.0
    return thx, parity


def aperture_in_arm(ap: Aperture, arm_wcs, arm_pixscale: float, ref_wcs=None) -> Aperture:
    """Map a sky-defined aperture onto one cube's pixel grid with THAT cube's WCS.

    Centre -> world_to_pixel; sizes -> arcsec / that cube's pixel scale; angle -> rotated by the
    difference between the reference and this cube's pixel-axis orientation on the sky.
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    px, py = arm_wcs.world_to_pixel(SkyCoord(ap.ra * u.deg, ap.dec * u.deg, frame="icrs"))
    if ap.shape == "polygon" and ap.verts_sky:
        vs = np.asarray(ap.verts_sky, float)
        vx, vy = arm_wcs.world_to_pixel(SkyCoord(vs[:, 0] * u.deg, vs[:, 1] * u.deg, frame="icrs"))
        verts = [(float(a_), float(b_)) for a_, b_ in zip(vx, vy)]
        x, y, a, b = polygon_geometry(verts)
        return replace(ap, x=x, y=y, a=a, b=b, angle=0.0, verts=verts)
    a = abs(ap.a_as) / arm_pixscale
    b = abs(ap.b_as if ap.b_as is not None else ap.a_as) / arm_pixscale
    ang = ap.angle
    if ref_wcs is not None and ap.shape != "circle":
        thr, pr = _axes_sky_orientation(ref_wcs)
        tha, pa = _axes_sky_orientation(arm_wcs)
        # the same SKY direction: theta_x + parity*phi is invariant
        sky = thr + pr * ap.angle
        ang = pa * (sky - tha)
    return replace(ap, x=float(px), y=float(py), a=float(a), b=float(b), angle=float(ang))


def aperture_mask(shape: Tuple[int, int], ap: Aperture, oversample: int = 5) -> np.ndarray:
    """Fractional-coverage mask (float32, values in [0, 1]) of ``ap`` on an (ny, nx) grid."""
    ny, nx = shape
    mask = np.zeros(shape, np.float32)
    ra, rb = (abs(r) for r in ap.semi_axes)      # DS9 tolerates negative sizes; they are just magnitudes
    ext = np.hypot(ra, rb) + 1.5
    x0, x1 = max(0, int(np.floor(ap.x - ext))), min(nx, int(np.ceil(ap.x + ext)) + 1)
    y0, y1 = max(0, int(np.floor(ap.y - ext))), min(ny, int(np.ceil(ap.y + ext)) + 1)
    if x1 <= x0 or y1 <= y0:
        return mask
    s = oversample
    # sub-pixel sample positions (pixel centres at integers; each pixel spans +-0.5)
    sub = (np.arange(s) + 0.5) / s - 0.5
    xs = (np.arange(x0, x1)[:, None] + sub[None, :]).ravel()
    ys = (np.arange(y0, y1)[:, None] + sub[None, :]).ravel()
    X, Y = np.meshgrid(xs, ys)
    th = np.deg2rad(ap.angle)
    dx, dy = X - ap.x, Y - ap.y
    u = dx * np.cos(th) + dy * np.sin(th)          # along the (rotated) first axis
    v = -dx * np.sin(th) + dy * np.cos(th)
    if ap.shape == "box":
        inside = (np.abs(u) <= ra) & (np.abs(v) <= rb)
    elif ap.shape == "annulus":
        r2 = (dx ** 2 + dy ** 2)
        rin = min(abs(ap.b), abs(ap.a))
        inside = (r2 <= ra ** 2) & (r2 >= rin ** 2)
    elif ap.shape == "polygon" and ap.verts and len(ap.verts) >= 3:
        from matplotlib.path import Path
        pts = np.column_stack([X.ravel(), Y.ravel()])
        inside = Path(np.asarray(ap.verts, float)).contains_points(pts).reshape(X.shape)
    else:
        inside = (u / ra) ** 2 + (v / rb) ** 2 <= 1.0
    cov = inside.reshape(y1 - y0, s, x1 - x0, s).mean(axis=(1, 3))
    mask[y0:y1, x0:x1] = cov
    return mask


def pixel_count(mask: np.ndarray) -> float:
    return float(np.nansum(mask))


# ---------------------------------------------------------------------------
# DS9 region files
# ---------------------------------------------------------------------------
_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def _parse_angle_or_len(tok: str, pixscale_arcsec: float, is_sky: bool) -> float:
    """Length token with optional unit -> pixels."""
    tok = tok.strip()
    if tok.endswith('"'):
        return float(tok[:-1]) / pixscale_arcsec
    if tok.endswith("'"):
        return float(tok[:-1]) * 60.0 / pixscale_arcsec
    if tok.endswith("d"):
        return float(tok[:-1]) * 3600.0 / pixscale_arcsec
    if tok.endswith("r"):
        return float(tok[:-1]) * 206264.806 / pixscale_arcsec
    if tok.endswith("i") or tok.endswith("p"):
        return float(tok[:-1])
    v = float(tok)
    return v / pixscale_arcsec if is_sky else v     # DS9 default sky length unit is arcsec


def _finish(ap: Aperture, label: Optional[str], tags: Tuple[str, ...], out: List[Aperture],
            src_name: Optional[str] = None) -> None:
    """Name a freshly parsed region (label or region_N), flag deflector labels, keep provenance, append."""
    ap.id = label or f"region_{len(out) + 1}"
    ap.src_name = (src_name if src_name is not None else (label or ""))
    ap.tags = tuple(tags)
    if label and re.search(r"defl|lens|lrg", label, re.I):
        ap.role = "deflector"
    out.append(ap)


def _parse_polygon(toks: List[str], is_sky: bool, wcs, pixscale_arcsec: float) -> Aperture:
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if len(toks) < 6 or len(toks) % 2:
        raise ValueError("needs at least three x,y vertex pairs")
    pairs = [(toks[i], toks[i + 1]) for i in range(0, len(toks), 2)]
    sky = None
    if is_sky:
        if wcs is None:
            raise ValueError("sky-coordinate polygon but the cube has no WCS")
        sexa = ":" in pairs[0][0] or "h" in pairs[0][0]
        unit = (u.hourangle, u.deg) if sexa else (u.deg, u.deg)
        sc = SkyCoord([p[0] for p in pairs], [p[1] for p in pairs], unit=unit, frame="icrs")
        px, py = wcs.world_to_pixel(sc)
        verts = [(float(a), float(b)) for a, b in zip(px, py)]
        sky = [(float(r), float(d)) for r, d in zip(sc.icrs.ra.deg, sc.icrs.dec.deg)]
    else:
        verts = [(float(p[0]) - 1.0, float(p[1]) - 1.0) for p in pairs]
    x, y, a, b = polygon_geometry(verts)
    ap = Aperture(id="", shape="polygon", x=x, y=y, a=a, b=b, verts=verts)
    if sky:
        ap.verts_sky = sky
        sx = float(np.mean([v[0] for v in sky])); sy = float(np.mean([v[1] for v in sky]))
        ap.ra, ap.dec = sx, sy                       # marks it sky-defined; vertices are mapped individually
        ap.a_as, ap.b_as = a * pixscale_arcsec, b * pixscale_arcsec
    return ap


def parse_ds9_regions(path: str, wcs=None, pixscale_arcsec: float = 0.3) -> Tuple[List[Aperture], List[str]]:
    """Parse circle / ellipse / box / annulus / polygon regions into :class:`Aperture` objects.

    ``annulus(x,y,r_in,r_out[,r3...])`` gives one ring per consecutive radius pair (a = outer, b = inner);
    ``polygon(x1,y1,x2,y2,...)`` keeps its vertices (the aperture's x, y, a, b describe the bounding box).
    Elliptical annuli, points, lines and exclusion regions are skipped with a warning.

    Supports the 'image'/'physical' pixel systems (1-indexed in DS9 -> converted to 0-indexed) and
    'fk5/icrs/j2000' sky systems (needs ``wcs``).  Returns (apertures, warnings).  Region text labels
    (``# text={name}``) become aperture ids; labels containing 'defl'/'lens' mark deflectors.
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    warnings: List[str] = []
    system = "physical"
    out: List[Aperture] = []
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("global"):
                continue
            label = None
            tags: Tuple[str, ...] = ()
            if "#" in line:
                line, _, comment = line.partition("#")
                line = line.strip()
                m = re.search(r"text=\{([^}]*)\}", comment)
                if m:
                    label = m.group(1).strip()
                tags = tuple(t.strip() for t in re.findall(r"tag=\{([^}]*)\}", comment) if t.strip())
                if not line:
                    continue
            low = line.lower()
            if low in ("image", "physical", "fk5", "icrs", "j2000", "wcs", "galactic", "fk4", "ecliptic"):
                system = low
                continue
            m = re.match(r"^([+-]?)\s*(circle|ellipse|box|annulus|polygon|point)\s*\((.*)\)", line, re.I)
            if not m:
                warnings.append(f"skipped unsupported region line: {line[:60]!r}")
                continue
            neg, kind, body = m.group(1), m.group(2).lower(), m.group(3)
            if neg == "-":
                warnings.append("exclusion regions are ignored")
                continue
            if kind not in ("circle", "ellipse", "box", "annulus", "polygon"):
                warnings.append(f"region type '{kind}' is not supported (use circle/ellipse/box/annulus/polygon)")
                continue
            toks = [t.strip() for t in body.split(",")]
            if kind == "ellipse" and len(toks) >= 6:
                warnings.append("elliptical annulus skipped (only circular annuli are supported)")
                continue
            is_sky = system in ("fk5", "icrs", "j2000", "wcs")
            if kind == "polygon":
                try:
                    ap = _parse_polygon(toks, is_sky, wcs, pixscale_arcsec)
                except ValueError as e:
                    warnings.append(f"polygon skipped: {e}")
                    continue
                _finish(ap, label, tags, out)
                continue
            if is_sky:
                if wcs is None:
                    warnings.append("sky-coordinate region but the cube has no WCS; skipped")
                    continue
                unit = (u.hourangle, u.deg) if (":" in toks[0] or "h" in toks[0]) else (u.deg, u.deg)
                sc = SkyCoord(toks[0], toks[1], unit=unit, frame="icrs")
                px, py = wcs.world_to_pixel(sc)
                x, y = float(px), float(py)
            else:
                x, y = float(toks[0]) - 1.0, float(toks[1]) - 1.0
            ang = 0.0
            sky_info = {}
            if is_sky:
                sky_info = dict(ra=float(sc.icrs.ra.deg), dec=float(sc.icrs.dec.deg))
            if kind == "annulus":
                if len(toks) < 4:
                    warnings.append("annulus needs at least an inner and an outer radius; skipped")
                    continue
                radii = sorted(abs(_parse_angle_or_len(t, pixscale_arcsec, is_sky)) for t in toks[2:])
                rings = []
                for rin, rout in zip(radii[:-1], radii[1:]):
                    rings.append(Aperture(id="", shape="annulus", x=x, y=y, a=rout, b=rin))
                for k, ap in enumerate(rings):
                    if sky_info:
                        ap.ra, ap.dec = sky_info["ra"], sky_info["dec"]
                        ap.a_as, ap.b_as = ap.a * pixscale_arcsec, ap.b * pixscale_arcsec
                    _finish(ap, f"{label}_{k + 1}" if (label and len(rings) > 1) else label, tags, out)
                continue
            if kind == "circle":
                r = _parse_angle_or_len(toks[2], pixscale_arcsec, is_sky)
                ap = Aperture(id="", shape="circle", x=x, y=y, a=abs(r), b=abs(r))
            elif kind == "ellipse":
                a = _parse_angle_or_len(toks[2], pixscale_arcsec, is_sky)
                b = _parse_angle_or_len(toks[3], pixscale_arcsec, is_sky)
                ang = float(toks[4]) if len(toks) > 4 else 0.0
                ap = Aperture(id="", shape="ellipse", x=x, y=y, a=abs(a), b=abs(b), angle=ang)
            else:
                wdt = _parse_angle_or_len(toks[2], pixscale_arcsec, is_sky)
                hgt = _parse_angle_or_len(toks[3], pixscale_arcsec, is_sky)
                ang = float(toks[4]) if len(toks) > 4 else 0.0
                ap = Aperture(id="", shape="box", x=x, y=y, a=abs(wdt), b=abs(hgt), angle=ang)
            if sky_info:
                ps = pixscale_arcsec
                ap.ra, ap.dec = sky_info["ra"], sky_info["dec"]
                ap.a_as = ap.a * ps
                ap.b_as = ap.b * ps
            if abs(ang % 360.0) < 1e-3 or abs(ang % 360.0 - 360.0) < 1e-3:
                ap.angle = 0.0
            _finish(ap, label, tags, out)
    # unique ids
    seen: Dict[str, int] = {}
    for ap in out:
        if ap.id in seen:
            seen[ap.id] += 1
            ap.id = f"{ap.id}_{seen[ap.id]}"
        else:
            seen[ap.id] = 1
    if system in ("physical", "image"):
        warnings.append("region file uses image/physical coordinates: assumed 1-indexed DS9 pixels "
                        "of the BLUE cube (converted to 0-indexed)")
    return out, warnings


def detect_peaks(img: np.ndarray, valid: np.ndarray, noise: Optional[float] = None, nsigma: float = 5.0,
                 smooth_sigma: float = 1.0, max_peaks: int = 8, min_sep: float = 3.0,
                 default_radius: float = 2.5) -> List[Aperture]:
    """Starting-point apertures from local maxima of the (lightly smoothed) white-light image.

    The brightest peak is labelled 'deflector' and the rest 'source'; this is only a convenient
    seed for the aperture table -- the roles are *your* decision (a bright companion or a star is
    easy to mislabel automatically).
    """
    from scipy.ndimage import gaussian_filter, maximum_filter, binary_erosion
    f = np.where(valid & np.isfinite(img), img, np.nanmedian(img[valid]))
    sm = gaussian_filter(f, smooth_sigma)
    base = np.median(sm[valid])
    if noise is None:
        noise = 1.4826 * np.median(np.abs(sm[valid] - base))
    thr = base + nsigma * max(noise, 1e-30)
    size = max(3, int(round(2 * min_sep)) | 1)
    peaks = (sm == maximum_filter(sm, size=size)) & (sm > thr) & binary_erosion(valid, iterations=2)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(sm[ys, xs])[::-1][:max_peaks]
    out = []
    for k, i in enumerate(order):
        out.append(Aperture(id="deflector" if k == 0 else f"src{k}", role="deflector" if k == 0 else "source",
                            shape="circle", x=float(xs[i]), y=float(ys[i]),
                            a=default_radius, b=default_radius))
    return out


def overlap_fraction(m1: np.ndarray, m2: np.ndarray) -> float:
    """Fraction of the smaller aperture's area that lies inside the other."""
    inter = float(np.sum(np.minimum(m1, m2)))
    smaller = float(min(np.sum(m1), np.sum(m2)))
    return inter / smaller if smaller > 0 else 0.0
