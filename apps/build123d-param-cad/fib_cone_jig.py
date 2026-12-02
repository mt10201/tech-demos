"""Fibonacci (golden-pitch) cone coil-winding jig with a 9-point vortex-math index ring, mm.

One printed part per size x wire groove x hand. Print pose = as used: flat base down, cone up, no supports.

Geometry (z up, base on z = 0):
  plinth   index ring, OD = base_od + 2*ring_w, height ring_h; 9 V notches on the rim (40 deg apart) with
           raised stroke numerals 1-9 on its top face. Notch 9 sits at the groove start; the numbers run in the
           winding direction (clockwise seen from above on the CW jig, per the Rodin diagram; mirrored on CCW).
  cone     truncated cone from z = ring_h (OD = base_od) to z = height (OD = top_od, small flat top).
  groove   external conical helix. Seat = round, dia wire + 0.3, depth 0.6 x wire below the cone surface; its
           upper flank is a 45-deg chamfer tangent to the circle so no ceiling is flatter than 45 deg (the cone
           already leans back, so this widens the opening by < 0.1 x seat radius).
           Axial pitch grows x phi per turn, measured from the TOP turn down:
              z_c(u) = z_end - A (phi**u - 1) / ln(phi)       u = turns counted from the top
           so the rise of turn k (k = 0 at the top) is p0 * phi**k with p0 = A (phi - 1)/ln(phi).
           p0 = max(1.6 x wire, seat + 0.9) (keeps >= 0.8 mm ridge), the turn count follows from the usable
           cone length (fractional turns are allowed; the groove always STARTS at notch 9 at the base).
  start    radial teardrop hole (apex up, printable) from the groove start into the core: bend the wire end
           90 deg and push it in.
  exit     the top turn runs out over the top edge; a vertical hole on the axis takes the tail.
  kerf     one 1.2 mm lengthwise "lift kerf" along a cone generatrix, groove depth + 1.0 mm deep, from the top
           down to 1 mm above the plinth (the plinth and core are uncut, so the part stays one rigid body).
           A golden-pitch coil cannot be unscrewed (the pitch changes every turn), so the kerf is the release:
           thread a twist-tie / waxed thread down the kerf under every turn and tie it (locks the golden spacing),
           then run a pick down the kerf to lift each turn out of its groove from the top; the coil walks off
           the tapered top.
  hex      optional 1/4 in hex socket in the base (6.35 AF + 0.3) to spin the jig on a hex bit / screwdriver.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Tuple

import numpy as np

CUBIT = 523.6
PHI = (1 + 5 ** 0.5) / 2
LN_PHI = math.log(PHI)
BED = (225.0, 225.0, 245.0)
FRACTIONS = {f"1/{2 ** k}": CUBIT / 2 ** k for k in range(1, 7)}       # halving fractions only
WIRES = (2.0, 2.5, 3.2)
HANDS = ("CW", "CCW")
SEG = 160
MIN_RIDGE = 0.8
HEX_AF = 6.35


@dataclass(frozen=True)
class SizeSpec:
    name: str
    base_od: float
    top_od: float
    height: float          # overall, plinth included
    ring_w: float          # plinth radial width beyond the cone base
    ring_h: float
    numeral_h: float
    stroke: float
    note: str = ""


# Royal cubit 523.6 mm, halving fractions only. Each size lands >= 1 real dimension exactly on a fraction.
SIZES: Dict[str, SizeSpec] = {
    "S": SizeSpec("S", 40.0, CUBIT / 64, 45.0, 8.5, 5.0, 4.5, 0.9, "top OD = 1/64 cubit"),
    "M": SizeSpec("M", CUBIT / 8, CUBIT / 64, 75.0, 9.0, 6.0, 5.0, 1.0, "base OD = 1/8 cubit, top OD = 1/64 cubit"),
    "L": SizeSpec("L", 100.0, CUBIT / 32, 115.0, 10.0, 7.0, 6.0, 1.1, "top OD = 1/32 cubit"),
    "XL": SizeSpec("XL", CUBIT / 4, CUBIT / 32, 150.0, 11.0, 8.0, 6.8, 1.2, "base OD = 1/4 cubit, top OD = 1/32 cubit"),
}


@dataclass(frozen=True)
class ConeParams:
    size: str = "M"
    wire: float = 2.0
    hand: str = "CW"               # CW: wire climbs clockwise seen from above; CCW = mirror
    base_od: float = CUBIT / 8
    top_od: float = CUBIT / 64
    height: float = 75.0
    ring_w: float = 9.0
    ring_h: float = 6.0
    numeral_h: float = 5.0
    stroke: float = 1.0
    numeral_raise: float = 0.6
    seat_clear: float = 0.3        # groove seat dia = wire + this
    depth_ratio: float = 0.6       # groove depth = ratio x wire
    first_pitch_ratio: float = 1.6
    start_margin: float = 1.2      # groove bottom edge above the plinth top
    kerf_w: float = 1.2
    kerf: bool = True
    hex_socket: bool = True
    hex_depth: float = 10.0
    notch_depth: float = 1.5
    start_angle_deg: float = -90.0  # groove start / notch 9 faces -Y (front)


def size_params(size: str, wire: float = 2.0, hand: str = "CW", **kw) -> ConeParams:
    s = SIZES[size]
    return ConeParams(size=size, wire=wire, hand=hand, base_od=s.base_od, top_od=s.top_od, height=s.height,
                      ring_w=s.ring_w, ring_h=s.ring_h, numeral_h=s.numeral_h, stroke=s.stroke, **kw)


DEFAULT = size_params("M")


# --------------------------------------------------------------------------------------- derived geometry
def seat_r(p):
    return (p.wire + p.seat_clear) / 2


def depth(p):
    return p.depth_ratio * p.wire


def slope_k(p):
    """dr/dz magnitude of the cone surface (radius shrinks by k per mm of rise)."""
    return (p.base_od - p.top_od) / 2 / (p.height - p.ring_h)


def r_surf(p, z):
    return p.base_od / 2 - slope_k(p) * (np.asarray(z, float) - p.ring_h)


def hand_sign(p):
    return -1.0 if p.hand == "CW" else 1.0     # CW = clockwise from above = decreasing polar angle


@dataclass
class Helix:
    z_start: float
    z_end: float
    A: float
    turns: float
    p0: float
    pitches: List[float]           # top turn first


def solve(p: ConeParams) -> Helix:
    rg = seat_r(p)
    z_start = p.ring_h + p.start_margin + rg
    z_end = p.height                             # top turn runs out over the top edge
    Lg = z_end - z_start
    p0 = max(p.first_pitch_ratio * p.wire, 2 * rg + 0.1 + MIN_RIDGE)
    A = p0 * LN_PHI / (PHI - 1)
    turns = math.log(1 + Lg * LN_PHI / A, PHI)
    if turns < 1.0:
        raise ValueError("cone too short for one golden turn of this wire")
    pitches, k = [], 0
    while k + 1 <= turns + 1e-9:
        pitches.append(p0 * PHI ** k); k += 1
    rem = turns - k
    if rem > 1e-6:
        pitches.append(A * (PHI ** turns - PHI ** k) / LN_PHI)     # partial bottom turn rise
    return Helix(z_start, z_end, A, turns, p0, pitches)


def helix_point(p, h: Helix, t):
    """t = turns from the BASE start (0 .. h.turns). Returns (angle, z_centre_of_seat)."""
    u = h.turns - np.asarray(t, float)
    z = h.z_end - h.A * (PHI ** u - 1) / LN_PHI
    ang = math.radians(p.start_angle_deg) + hand_sign(p) * 2 * math.pi * np.asarray(t, float)
    return ang, z


def wire_path(p, h: Helix | None = None, n_per_turn=180):
    """Wire centreline (Nx3) from the base start to the top exit."""
    h = h or solve(p)
    t = np.linspace(0, h.turns, max(50, int(h.turns * n_per_turn)))
    ang, z = helix_point(p, h, t)
    rc = r_surf(p, z) - depth(p) + p.wire / 2
    return np.column_stack([rc * np.cos(ang), rc * np.sin(ang), z])


def groove_profile(p, n_arc=18) -> np.ndarray:
    """Cutter profile (dr, dz) about the seat centre, CCW. Seat centre radius = r_surf - depth + rg."""
    rg, d, k = seat_r(p), depth(p), slope_k(p)
    off = d - rg                                  # surface sits at dr = off - k*dz
    th = np.radians(np.linspace(135, 270, n_arc))
    arc = np.column_stack([rg * np.cos(th), rg * np.sin(th)])
    lo = np.array([[off + k * rg + 0.8, -rg]])
    P = np.array([-rg / math.sqrt(2), rg / math.sqrt(2)])
    t = (off - 0.7071 * k * rg + 0.7071 * rg + 0.8) / (1 + k)
    up = np.array([P + t * np.array([1.0, 1.0])])
    return np.vstack([arc, lo, up])               # 135 -> 270 deg arc, floor out, 45-deg flank back to start


def groove_opening(p) -> Tuple[float, float]:
    """(dz_low, dz_high) where the cutter profile meets the cone surface (opening height along z)."""
    from shapely.geometry import LineString, Polygon
    pr = groove_profile(p, 60)
    poly = Polygon(pr)
    off, k = depth(p) - seat_r(p), slope_k(p)
    surf = LineString([(off - k * -5, -5), (off - k * 5, 5)])
    inter = poly.boundary.intersection(surf)
    zs = sorted(g.y for g in getattr(inter, "geoms", [inter]))
    return zs[0], zs[-1]


# --------------------------------------------------------------------------------------- manifold helpers
def _mf():
    import manifold3d as mf
    return mf


def _from_arrays(V, F):
    mf = _mf()
    m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))
    if m.status() != mf.Error.NoError:
        raise RuntimeError(f"manifold error {m.status()}")
    if m.volume() < 0:
        raise RuntimeError("inverted cutter")
    return m


def _sweep(prof2d, rings_r, rings_z, rings_a):
    """Loft a convex (dr,dz) profile along a sequence of (r_centre, z_centre, angle) frames, capped."""
    n, m = len(rings_r), len(prof2d)
    V = []
    for r, z, a in zip(rings_r, rings_z, rings_a):
        rr = r + prof2d[:, 0]
        V.append(np.column_stack([rr * math.cos(a), rr * math.sin(a), z + prof2d[:, 1]]))
    V = np.vstack(V + [np.array([[0, 0, 0], [0, 0, 0]], float)])
    c0, c1 = n * m, n * m + 1
    V[c0] = V[:m].mean(0); V[c1] = V[(n - 1) * m:n * m].mean(0)
    F = []
    for i in range(n - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = a + m, b + m
            F += [(a, b, d), (a, d, c)]
    for j in range(m):
        F.append((c0, (j + 1) % m, j))
        F.append((c1, (n - 1) * m + j, (n - 1) * m + (j + 1) % m))
    F = np.asarray(F)
    # orientation check via signed volume
    v = V[F]
    vol = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6
    if vol < 0:
        F = F[:, ::-1]
    return _from_arrays(V, F)


def groove_cutter(p, h: Helix | None = None, deg_step=2.5):
    mf = _mf()
    h = h or solve(p)
    prof = groove_profile(p)
    rg, d = seat_r(p), depth(p)
    n = max(8, int(math.ceil(h.turns * 360 / deg_step)))
    t = np.linspace(-0.04, h.turns + 0.06, n)       # overrun past the top so it runs out cleanly
    ang, z = helix_point(p, h, t)
    # beyond the top: keep rising so the cutter clears the top face
    rc = r_surf(p, z) - d + rg
    segs, per = [], max(4, int(round(170 / deg_step)))   # < half a turn per piece (no self-overlap)
    i = 0
    while i < n - 1:
        j = min(n - 1, i + per)
        segs.append(_sweep(prof, rc[i:j + 1], z[i:j + 1], ang[i:j + 1]))
        i = j - 1 if j < n - 1 else j                    # 1-step overlap between pieces
    return mf.Manifold.batch_boolean(segs, mf.OpType.Add)


def _teardrop_cs(r, n=40):
    """Teardrop in (x, y) with apex at +y (45-deg flanks)."""
    mf = _mf()
    th = np.radians(np.linspace(135, 405, n))
    pts = np.column_stack([r * np.cos(th), r * np.sin(th)]).tolist()
    pts.insert(0, [0.0, r * math.sqrt(2)])
    return mf.CrossSection([pts[::-1] if _area(pts) < 0 else pts])


def _area(pts):
    a = np.asarray(pts)
    return 0.5 * np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1])


def _cs_from_shapely(geom):
    mf = _mf()
    contours = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty:
            continue
        contours.append(np.asarray(g.exterior.coords)[:-1].tolist())
        for hh in g.interiors:
            contours.append(np.asarray(hh.coords)[:-1].tolist())
    return mf.CrossSection(contours, mf.FillRule.EvenOdd)


# --------------------------------------------------------------------------------------- stroke numerals
def _arc(cx, cy, r, a0, a1, n=24):
    a = np.radians(np.linspace(a0, a1, n))
    return list(zip(cx + r * np.cos(a), cy + r * np.sin(a)))


# unit cell: width 0.6, height 1.0 (baseline y = 0). 6 and 9 carry a full stop ("6." "9.") so they can't be confused.
DOTTED = (6, 9)
GLYPHS = {
    1: [[(0.12, 0.80), (0.32, 1.0), (0.32, 0.0)], [(0.10, 0.0), (0.52, 0.0)]],
    2: [_arc(0.3, 0.70, 0.28, 165, -35) + [(0.02, 0.0), (0.60, 0.0)]],
    3: [_arc(0.3, 0.76, 0.24, 160, -90) + _arc(0.3, 0.27, 0.27, 90, -160)],
    4: [[(0.46, 0.0), (0.46, 1.0), (0.0, 0.30), (0.62, 0.30)]],
    5: [[(0.56, 1.0), (0.08, 1.0), (0.05, 0.55)] + _arc(0.3, 0.31, 0.30, 125, -150)],
    6: [_arc(0.3, 0.30, 0.30, 0, 360, 40), [(0.02, 0.36), (0.40, 1.0)]],
    7: [[(0.0, 1.0), (0.6, 1.0), (0.18, 0.0)]],
    8: [_arc(0.3, 0.76, 0.24, 0, 360, 36), _arc(0.3, 0.27, 0.27, 0, 360, 40)],
    9: [_arc(0.3, 0.70, 0.30, 0, 360, 40), [(0.58, 0.64), (0.20, 0.0)]],
}


def glyph_poly(digit: int, h: float, stroke: float):
    """Shapely polygon of a digit, centred on its cell, height h (mm), round strokes."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    from shapely import affinity
    from shapely.geometry import Point
    parts = [LineString(np.asarray(pl) * h).buffer(stroke / 2, quad_segs=8) for pl in GLYPHS[digit]]
    if digit in DOTTED:
        parts.append(Point(0.6 * h + 1.1 * stroke, 0.3 * h).buffer(0.7 * stroke, quad_segs=8))
    g = unary_union(parts)
    x0, y0, x1, y1 = g.bounds
    return affinity.translate(g, -(x0 + x1) / 2, -(y0 + y1) / 2)          # centred on its bounding box


def index_layout(p) -> List[Tuple[int, float]]:
    """[(label, angle_rad)] for the 9 notches: 9 at the groove start, then 1..8 in the winding direction."""
    a0 = math.radians(p.start_angle_deg)
    return [(9 if k == 0 else k, a0 + hand_sign(p) * math.radians(40 * k)) for k in range(9)]


def numeral_band(p):
    """Radial band for the numerals: clear of the cone base (0.7) and of the notch apex / top chamfer (0.6)."""
    R_ring = p.base_od / 2 + p.ring_w
    return p.base_od / 2 + 0.7, R_ring - p.notch_depth - 0.6


def numerals_2d(p):
    """All 9 numerals in plan (shapely). Up = toward the centre (reads upright from outside the jig)."""
    from shapely import affinity
    from shapely.ops import unary_union
    R_ring = p.base_od / 2 + p.ring_w
    r_in, r_out = numeral_band(p)
    rn = (r_in + r_out) / 2
    out = []
    for lab, a in index_layout(p):
        g = glyph_poly(lab, p.numeral_h, p.stroke)
        # local x -> (-sin a, cos a), local y -> (-cos a, -sin a)
        place = lambda r: affinity.affine_transform(g, [-math.sin(a), -math.cos(a), math.cos(a), -math.sin(a), r * math.cos(a), r * math.sin(a)])
        q = place(rn)
        rr = np.hypot(*np.asarray(q.convex_hull.exterior.coords).T)
        out.append(place(rn + ((r_in - rr.min()) + (r_out - rr.max())) / 2))     # centre the true radial extent in the band
    return unary_union(out)


# --------------------------------------------------------------------------------------- build
def _plinth(p):
    mf = _mf()
    from shapely.geometry import Polygon
    R = p.base_od / 2 + p.ring_w
    cb, ct = 0.5, 0.8
    parts = [mf.Manifold.cylinder(1e-3, R - cb, R - cb, SEG),
             mf.Manifold.cylinder(p.ring_h - cb - ct, R, R, SEG).translate((0, 0, cb)),
             mf.Manifold.cylinder(1e-3, R - ct, R - ct, SEG).translate((0, 0, p.ring_h - 1e-3))]
    body = mf.Manifold.batch_hull(parts)
    nd = p.notch_depth
    notches = []
    for _, a in index_layout(p):
        u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
        apex = (R - nd) * u
        tri = [apex, (R + 2) * u + v * (nd + 2) * 0.9, (R + 2) * u - v * (nd + 2) * 0.9]
        cs = _cs_from_shapely(Polygon(tri).buffer(0))
        notches.append(mf.Manifold.extrude(cs, p.ring_h + 2).translate((0, 0, -1)))
    return body - mf.Manifold.batch_boolean(notches, mf.OpType.Add)


def build_manifold(p: ConeParams, h: Helix | None = None):
    mf = _mf()
    h = h or solve(p)
    plinth = _plinth(p)
    cone = mf.Manifold.cylinder(p.height - p.ring_h + 0.01, p.base_od / 2, p.top_od / 2, SEG * 2).translate((0, 0, p.ring_h - 0.01))
    nums = mf.Manifold.extrude(_cs_from_shapely(numerals_2d(p)), p.numeral_raise + 0.01).translate((0, 0, p.ring_h - 0.01))
    body = mf.Manifold.batch_boolean([plinth, cone, nums], mf.OpType.Add)
    cut = [groove_cutter(p, h)]
    # start hole: radial teardrop from the groove start inwards
    a0, z0 = helix_point(p, h, 0.0)
    a0, z0 = float(a0), float(z0)
    rh = (p.wire + 0.4) / 2
    r_seat = float(r_surf(p, z0)) - depth(p) + p.wire / 2
    L = min(12.0, 0.45 * p.base_od / 2)
    Lh = L + 1.0
    hole = mf.Manifold.extrude(_teardrop_cs(rh), Lh).rotate((90, 0, 0))   # axis -> -y, apex -> +z
    hole = hole.translate((0, -(r_seat + 1.0) + Lh, 0))                    # y in [-(r_seat+1), -(r_seat+1)+Lh]
    hole = hole.rotate((0, 0, math.degrees(a0) + 90)).translate((0, 0, z0))
    cut.append(hole)
    # top exit on the axis
    re = (p.wire + 0.4) / 2
    de = min(8.0, 0.5 * (p.height - p.ring_h))
    cut.append(mf.Manifold.cylinder(de + 1, re, re, 48).translate((0, 0, p.height - de)))
    if p.kerf:
        ak = kerf_angle(p)
        kd = depth(p) + 1.0
        z0k = p.ring_h + 1.0
        zt = p.height + 1
        k = slope_k(p)
        rin_b, rin_t = float(r_surf(p, z0k)) - kd, float(r_surf(p, zt)) - kd
        outer = mf.Manifold.cylinder(zt - z0k, float(r_surf(p, z0k)) + 6, float(r_surf(p, zt)) + 6, SEG).translate((0, 0, z0k))
        inner = mf.Manifold.cylinder(zt - z0k, rin_b, max(0.2, rin_t), SEG).translate((0, 0, z0k))
        slab = mf.Manifold.cube((p.base_od, p.kerf_w, zt - z0k + 2)).translate((0, -p.kerf_w / 2, z0k - 1))
        slab = slab.rotate((0, 0, math.degrees(ak)))
        cut.append((outer - inner) ^ slab)
    if p.hex_socket:
        af = HEX_AF + 0.3
        rc = af / math.sqrt(3)
        hx = _mf().CrossSection([[[rc * math.cos(math.radians(60 * i)), rc * math.sin(math.radians(60 * i))] for i in range(6)]])
        cut.append(mf.Manifold.extrude(hx, p.hex_depth + 1).translate((0, 0, -1)))
        # 0.4 mm entry chamfer is skipped on purpose: a first-layer chamfer prints as elephant foot anyway
    return body - mf.Manifold.batch_boolean(cut, mf.OpType.Add)


def kerf_angle(p):
    """Kerf midway between notches 4 and 5 (opposite the start, never on a notch or numeral)."""
    return math.radians(p.start_angle_deg) + hand_sign(p) * math.radians(180.0)


def _tm(man):
    import trimesh
    mesh = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    tm.merge_vertices()
    if tm.volume < 0:
        tm.invert()
    return tm


def build(p: ConeParams):
    h = solve(p)
    tm = _tm(build_manifold(p, h))
    return tm, h


def wire_mesh(p, h=None, r=None):
    """Tube along the wire centreline (for renders)."""
    import trimesh
    pts = wire_path(p, h, 90)
    r = r or p.wire / 2
    return trimesh.creation.sweep_polygon(__circle(r), pts) if hasattr(trimesh.creation, "sweep_polygon") else None


def __circle(r, n=16):
    from shapely.geometry import Point
    return Point(0, 0).buffer(r, quad_segs=max(2, n // 4))


# --------------------------------------------------------------------------------------- reports / checks
def cubit_map(p) -> Dict[str, str]:
    dims = {"base_od": p.base_od, "top_od": p.top_od, "mean_d": (p.base_od + p.top_od) / 2, "height": p.height}
    out = {}
    for k, v in dims.items():
        for name, f in FRACTIONS.items():
            if abs(v - f) < 1e-6:
                out[k] = f"{name} cubit ({f:.5g} mm)"
    return out


def report(p: ConeParams, h: Helix | None = None) -> dict:
    h = h or solve(p)
    lo, hi = groove_opening(p)
    opening = hi - lo
    return dict(
        size=p.size, wire_mm=p.wire, hand=p.hand,
        base_od_mm=round(p.base_od, 4), top_od_mm=round(p.top_od, 4), height_mm=round(p.height, 3),
        mean_diameter_mm=round((p.base_od + p.top_od) / 2, 4), cone_height_mm=round(p.height - p.ring_h, 3),
        plinth_od_mm=round(p.base_od + 2 * p.ring_w, 3), plinth_h_mm=p.ring_h,
        half_angle_deg=round(math.degrees(math.atan(slope_k(p))), 2),
        cubit=cubit_map(p),
        groove_seat_dia_mm=round(2 * seat_r(p), 3), groove_depth_mm=round(depth(p), 3),
        groove_opening_axial_mm=round(opening, 3),
        turns=round(h.turns, 3), first_pitch_mm=round(h.p0, 3),
        pitches_axial_mm_top_to_base=[round(x, 2) for x in h.pitches],
        min_ridge_mm=round(h.p0 - opening, 3),
        groove_start_z_mm=round(h.z_start, 3),
        wire_length_mm=round(float(np.linalg.norm(np.diff(wire_path(p, h), axis=0), axis=1).sum()), 1),
        bed_fit=bool(p.base_od + 2 * p.ring_w <= min(BED[:2]) and p.height <= BED[2]),
    )


def verify(p: ConeParams, tm) -> dict:
    parts = tm.split(only_watertight=False)
    b = tm.bounds
    return dict(watertight=bool(tm.is_watertight), winding_consistent=bool(tm.is_winding_consistent),
                bodies=len(parts), volume_cm3=round(float(tm.volume) / 1000, 2),
                bbox_mm=[round(float(x), 2) for x in (b[1] - b[0])], z_min=round(float(b[0][2]), 4),
                ok=bool(tm.is_watertight and len(parts) == 1 and tm.volume > 0 and abs(b[0][2]) < 1e-6
                        and (b[1] - b[0])[0] <= BED[0] and (b[1] - b[0])[2] <= BED[2] + 1e-6))


def overhang_report(tm, crit_deg=45.0, z_skip=0.05) -> dict:
    """Area of downward faces flatter than crit (excluding the bed face and bridgeable horizontal ceilings)."""
    n = tm.face_normals
    c = tm.triangles_center
    a = tm.area_faces
    down = n[:, 2] < 0
    ang = np.degrees(np.arccos(np.clip(-n[:, 2], -1, 1)))     # 0 = facing straight down
    bed = c[:, 2] < z_skip
    flat = ang < 1.0                                            # horizontal ceilings = bridges (hex socket, holes)
    bad = down & ~bed & ~flat & (ang < 90 - crit_deg - 0.5)   # 0.5 deg tolerance: 45-deg flanks pass
    return dict(steep_overhang_area_mm2=round(float(a[bad].sum()), 3), bridge_area_mm2=round(float(a[down & ~bed & flat].sum()), 2))


def stl_bytes(tm) -> bytes:
    return tm.export(file_type="stl")


def params_dict(p):
    return asdict(p)
