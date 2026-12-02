"""Geometry for DS9-style region editing with the mouse (no GUI imports, so it is unit-testable).

Apertures are plain dict rows (``shape, x, y, a, b, angle``) in the reference arm's pixel frame:
circle = radius ``a``; ellipse = semi-axes ``a, b``; box = width ``a``, height ``b``; annulus = outer radius
``a``, inner radius ``b``; polygon = ``verts`` [(x, y), ...] (x, y, a, b are its bounding box centre and
half-extents); ``angle`` is counter-clockwise from +x.  Sky box = ``(y0, y1, x0, x1)``, 0-indexed, end-exclusive.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

MIN_SIZE = 0.5          # smallest radius / semi-axis [pix]


def _local(row: dict, x: float, y: float) -> Tuple[float, float]:
    th = math.radians(float(row.get("angle", 0.0) or 0.0))
    dx, dy = x - float(row["x"]), y - float(row["y"])
    return dx * math.cos(th) + dy * math.sin(th), -dx * math.sin(th) + dy * math.cos(th)


def _verts(row: dict) -> list:
    return [(float(p[0]), float(p[1])) for p in (row.get("verts") or [])]


def _bbox_row(row: dict, verts: list) -> dict:
    """Row with x, y, a, b recomputed from its polygon vertices."""
    out = dict(row)
    xs = [v[0] for v in verts]; ys = [v[1] for v in verts]
    out.update(verts=[list(v) for v in verts], x=0.5 * (min(xs) + max(xs)), y=0.5 * (min(ys) + max(ys)),
               a=0.5 * (max(xs) - min(xs)), b=0.5 * (max(ys) - min(ys)), angle=0.0)
    return out


def _in_polygon(verts: list, x: float, y: float) -> bool:
    inside = False
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]; x2, y2 = verts[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _half_axes(row: dict) -> Tuple[float, float]:
    a, b = abs(float(row["a"])), abs(float(row.get("b", row["a"])))
    if row["shape"] in ("circle", "annulus"):
        return a, a
    if row["shape"] == "box":
        return a / 2.0, b / 2.0
    return a, b


def radial(row: dict, x: float, y: float) -> float:
    """Normalised radius of (x, y): 1.0 exactly on the outline, <1 inside."""
    u, v = _local(row, x, y)
    ha, hb = _half_axes(row)
    ha, hb = max(ha, 1e-6), max(hb, 1e-6)
    if row["shape"] == "box":
        return max(abs(u) / ha, abs(v) / hb)
    return math.hypot(u / ha, v / hb)


def hit_test(row: dict, x: float, y: float, tol: float = 1.0) -> Optional[str]:
    """'edge' near the outline (within ``tol`` pixels or 15 %), 'inside', or None.

    annulus: 'edge' on either circle, 'inside' on the ring, None in the hole (so regions can be drawn there).
    polygon: 'edge' within ``tol`` of a vertex, 'inside' inside the outline."""
    if row["shape"] == "polygon":
        vs = _verts(row)
        if vs and min(math.hypot(x - vx, y - vy) for vx, vy in vs) <= max(tol, 0.6):
            return "edge"
        return "inside" if vs and _in_polygon(vs, x, y) else None
    if row["shape"] == "annulus":
        ro, ri = abs(float(row["a"])), min(abs(float(row["b"])), abs(float(row["a"])))
        d = math.hypot(x - float(row["x"]), y - float(row["y"]))
        if abs(d - ro) <= max(tol, 0.15 * ro) or (ri > 0 and abs(d - ri) <= max(tol, 0.15 * ri) and d < ro):
            return "edge"
        return "inside" if ri < d < ro else None
    r = radial(row, x, y)
    ha, hb = _half_axes(row)
    width = max(0.15, tol / max(min(ha, hb), 1e-6))
    if abs(r - 1.0) <= width:
        return "edge"
    return "inside" if r < 1.0 else None


def pick(rows: Sequence[dict], x: float, y: float, tol: float = 1.0, prefer: Optional[int] = None
         ) -> Tuple[Optional[int], Optional[str]]:
    """Which region (index, part) the pointer is on.  The ``prefer`` (selected) region wins its own edge;
    otherwise edges beat interiors, and among interiors the smallest region wins (it is on top)."""
    if prefer is not None and 0 <= prefer < len(rows) and hit_test(rows[prefer], x, y, tol) == "edge":
        return prefer, "edge"
    best, best_key = None, None
    for i, r in enumerate(rows):
        part = hit_test(r, x, y, tol)
        if part is None:
            continue
        ha, hb = _half_axes(r)
        key = (0 if part == "edge" else 1, ha * hb)
        if best_key is None or key < best_key:
            best, best_key = (i, part), key
    return best if best else (None, None)


def moved(row: dict, dx: float, dy: float) -> dict:
    out = dict(row)
    out["x"], out["y"] = float(row["x"]) + dx, float(row["y"]) + dy
    if row.get("verts"):
        out["verts"] = [[vx + dx, vy + dy] for vx, vy in _verts(row)]
    return out


def resized(row: dict, x: float, y: float, grab: Optional[Tuple[float, float]] = None) -> dict:
    """Region whose outline passes through the pointer (centre and angle kept).  Circles take the pointer
    distance as radius; ellipses and boxes rescale the axis the pointer is closer to... both axes in the
    pointer's local frame (DS9 behaviour for a corner handle)."""
    out = dict(row)
    if row["shape"] == "polygon":                       # move the vertex that was grabbed
        vs = _verts(row)
        gx, gy = grab if grab is not None else (x, y)
        k = min(range(len(vs)), key=lambda i: math.hypot(vs[i][0] - gx, vs[i][1] - gy))
        vs[k] = (x, y)
        return _bbox_row(row, vs)
    if row["shape"] == "annulus":                       # drag whichever circle was nearer the grab point
        d = math.hypot(x - float(row["x"]), y - float(row["y"]))
        gd = math.hypot((grab or (x, y))[0] - float(row["x"]), (grab or (x, y))[1] - float(row["y"]))
        ro, ri = abs(float(row["a"])), min(abs(float(row["b"])), abs(float(row["a"])))
        if abs(gd - ri) < abs(gd - ro):
            out["b"], out["a"] = min(max(0.0, d), ro - MIN_SIZE), ro
        else:
            out["a"], out["b"] = max(d, ri + MIN_SIZE), ri
        return out
    u, v = _local(row, x, y)
    if row["shape"] == "circle":
        out["a"] = out["b"] = max(MIN_SIZE, math.hypot(u, v))
    elif row["shape"] == "ellipse":
        out["a"], out["b"] = max(MIN_SIZE, abs(u)), max(MIN_SIZE, abs(v))
    else:
        out["a"], out["b"] = max(2 * MIN_SIZE, 2 * abs(u)), max(2 * MIN_SIZE, 2 * abs(v))
    return out


def from_drag(shape: str, x0: float, y0: float, x1: float, y1: float, default: float = 3.0) -> dict:
    """New region from a press at (x0, y0) and release at (x1, y1).

    circle: centre at the press, radius = drag distance.  ellipse / box: the drag is a diagonal of the
    bounding rectangle.  A (nearly) zero-length drag gives a default-sized region at the press point."""
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1.0:
        return dict(shape=shape, x=x0, y=y0, a=default, b=default / 2.0 if shape == "annulus" else default, angle=0.0)
    if shape == "circle":
        r = max(MIN_SIZE, dist)
        return dict(shape="circle", x=x0, y=y0, a=r, b=r, angle=0.0)
    if shape == "annulus":                              # outer radius = drag distance, inner = half of it
        r = max(2 * MIN_SIZE, dist)
        return dict(shape="annulus", x=x0, y=y0, a=r, b=0.5 * r, angle=0.0)
    w, h = abs(x1 - x0), abs(y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if shape == "ellipse":
        return dict(shape="ellipse", x=cx, y=cy, a=max(MIN_SIZE, w / 2), b=max(MIN_SIZE, h / 2), angle=0.0)
    return dict(shape="box", x=cx, y=cy, a=max(2 * MIN_SIZE, w), b=max(2 * MIN_SIZE, h), angle=0.0)


# ---------------------------------------------------------------- sky box (y0, y1, x0, x1)
def box_contains(box: Sequence[int], x: float, y: float) -> bool:
    y0, y1, x0, x1 = box
    return x0 - 0.5 <= x < x1 - 0.5 and y0 - 0.5 <= y < y1 - 0.5


def _clamp_box(y0: int, y1: int, x0: int, x1: int, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    ny, nx = shape
    h, w = y1 - y0, x1 - x0
    y0 = int(min(max(y0, 0), max(ny - h, 0))); x0 = int(min(max(x0, 0), max(nx - w, 0)))
    return y0, min(y0 + h, ny), x0, min(x0 + w, nx)


def shift_box(box: Sequence[int], dx: float, dy: float, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Box moved by the pointer displacement, kept inside the image."""
    y0, y1, x0, x1 = (int(v) for v in box)
    sx, sy = int(round(dx)), int(round(dy))
    return _clamp_box(y0 + sy, y1 + sy, x0 + sx, x1 + sx, shape)


def centre_box(box: Sequence[int], x: float, y: float, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Same-size box centred on the pointer."""
    y0, y1, x0, x1 = (int(v) for v in box)
    h, w = y1 - y0, x1 - x0
    ny0, nx0 = int(round(y - h / 2.0 + 0.0)), int(round(x - w / 2.0 + 0.0))
    return _clamp_box(ny0, ny0 + h, nx0, nx0 + w, shape)


def drag_box(x0: float, y0: float, x1: float, y1: float, shape: Tuple[int, int], min_size: int = 4
             ) -> Tuple[int, int, int, int]:
    """Box spanning the drag rectangle (at least ``min_size`` pixels each way, inside the image)."""
    ny, nx = shape
    xa, xb = sorted((x0, x1)); ya, yb = sorted((y0, y1))
    bx0, bx1 = int(round(xa + 0.5)), int(round(xb + 0.5))
    by0, by1 = int(round(ya + 0.5)), int(round(yb + 0.5))
    if bx1 - bx0 < min_size:
        c = (bx0 + bx1) // 2; bx0, bx1 = c - min_size // 2, c - min_size // 2 + min_size
    if by1 - by0 < min_size:
        c = (by0 + by1) // 2; by0, by1 = c - min_size // 2, c - min_size // 2 + min_size
    return _clamp_box(by0, by1, bx0, bx1, (ny, nx))
