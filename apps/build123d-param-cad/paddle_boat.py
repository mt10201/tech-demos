"""Rubber-band paddle-wheel bath-toy speedboat (original CapelDesigns design, mm).

Parts (print separately, no glue, no hardware):
  hull   - sealed solid racing-speedboat hull: flat bottom, raked bow, raised cockpit + windshield, race number
           roundels and speed stripes, open-top band channel, steering-post band anchor, stern axle slot
  axle   - D-section axle (flat full length) printed lying on its flat
  wheel  - paddle wheel (straight radial paddles, identical left/right) - print 2

Coordinates: x forward (bow +x), y to port/starboard, z up, hull bottom on z = 0.
The band hooks over the steering post in the cockpit, runs aft in the open channel and loops over the axle centre.
Rolling the wheels backward winds the band onto the axle; let go in the water and the wheels paddle it forward.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace
from typing import Dict, List, Tuple

import numpy as np

SEG = 72
BED_XY, BED_Z = 150.0, 200.0
RHO_PLA = 1.24e-3          # g/mm^3
RHO_WATER = 1.0e-3         # g/mm^3 (bath water)
SMALL_PARTS_D, SMALL_PARTS_L = 31.7, 57.1   # 16 CFR 1501 test cylinder (approx: 1.25 in x 2.25 in)
D_FLAT_K = 0.70            # D flat at 0.70*r below centre -> lowest round flank 45.6 deg off horizontal when printed on the flat

# common household rubber bands: name -> (flat length mm, width mm, thickness mm)
BANDS = {"#31": (63.5, 3.2, 0.8), "#32": (76.2, 3.2, 0.8), "#33": (88.9, 3.2, 0.8),
         "#62": (63.5, 6.4, 0.8), "#64": (88.9, 6.4, 0.8)}


@dataclass(frozen=True)
class BoatParams:
    hull_length: float = 130.0       # scales the whole hull (beam 0.5 L, deck 0.2 L, windshield top 0.346 L)
    wheel_d: float = 48.0
    paddles: int = 8
    paddle_depth: float = 14.0       # radial blade depth (drum radius = wheel_d/2 - depth)
    paddle_width: float = 12.0       # axial width of wheel / blades
    paddle_t: float = 2.4            # blade thickness
    band_span: float = 65.0          # steering-post (anchor) centre to axle centre
    race_number: str = "7"
    bow_loop: bool = True
    fit_clear: float = 0.20          # per side: wheel D-bore on axle (snug push fit)
    run_clear: float = 0.35          # per side: axle in the hull slot (spins freely)
    snap_lip: float = 0.55           # per side: slot mouth narrower than the slot (retains the axle)
    axle_d: float = 7.0
    wheel_gap: float = 2.0           # wheel inner face to hull side
    submersion: float = 10.0         # target paddle-tip depth below the waterline (axle height is solved)
    walls: int = 3                   # print model (for the float check)
    infill: float = 0.15
    z_axle: float | None = None      # None = solved from the waterline


DEFAULT = BoatParams()


def _mf():
    import manifold3d as mf
    return mf


# ------------------------------------------------------------------------------------------- geometry helpers
def _cs(geom):
    """shapely (Multi)Polygon -> manifold CrossSection (orientation-normalised, default fill rule)."""
    from shapely.geometry.polygon import orient
    mf = _mf()
    contours = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty:
            continue
        g = orient(g, 1.0)
        contours.append(np.asarray(g.exterior.coords)[:-1].tolist())
        for h in g.interiors:
            contours.append(np.asarray(h.coords)[:-1].tolist())
    return mf.CrossSection(contours)


def _slab(geom, z0, h):
    return _mf().Manifold.extrude(_cs(geom), h).translate((0, 0, z0))


def _side_extrude(geom_uv, w0, w1):
    """2-D (u=x, v=z) shape extruded across y from y=-w1 to y=-w0 (port side, w>0 = outward)."""
    m = _mf().Manifold.extrude(_cs(geom_uv), w1 - w0).translate((0, 0, w0))
    return m.rotate((90, 0, 0))          # (u, v, w) -> (u, -w, v)


def _ycyl(r, y0, y1, x, z, seg=SEG):
    return _mf().Manifold.cylinder(y1 - y0, r, r, seg).rotate((-90, 0, 0)).translate((x, y0, z))


def _rrect(x0, x1, w, r):
    from shapely.geometry import box
    r = min(r, w / 2 - 1e-3, (x1 - x0) / 2 - 1e-3)
    return box(x0 + r, -w / 2 + r, x1 - r, w / 2 - r).buffer(r, quad_segs=12)


def _tm(man):
    import trimesh
    mesh = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    tm.merge_vertices()
    if not tm.is_watertight:          # float32 vertex merge can leave zero-volume slivers on tangent seams: drop them
        parts = [b for b in tm.split(only_watertight=False) if abs(b.volume) > 0.01 and b.is_watertight]
        if parts:
            tm = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    if tm.volume < 0:
        tm.invert()
    return tm


def _man(tm):
    mf = _mf()
    return mf.Manifold(mf.Mesh(np.asarray(tm.vertices, np.float32), np.asarray(tm.faces, np.uint32)))


# ------------------------------------------------------------------------------------------------ layout
def layout(p: BoatParams) -> dict:
    s = p.hull_length / 130.0
    L = p.hull_length
    B = 65.0 * s
    R = p.wheel_d / 2
    r = p.axle_d / 2
    x_ax = -L / 2 + 25.0 * s
    z_ax = p.z_axle if p.z_axle is not None else 23.0
    x_post = x_ax + p.band_span
    wind_r = r + 5.0                         # envelope of a fully wound band (2 strands x ~6 wraps)
    z_floor = z_ax - wind_r - 1.0            # channel / cockpit floor
    Hd = 26.0 * s
    lay = dict(s=s, L=L, B=B, R=R, r=r, x_ax=x_ax, z_ax=z_ax, x_post=x_post, z_floor=z_floor, Hd=Hd,
               H_top=45.0 * s, bow_len=0.33 * L, tip_r=8.0 * s, stern_r=10.0 * s,
               rake_run=16.0 * s, rake_h=20.0 * s, chamfer_in=3.5 * s, chamfer_h=4.0 * s, deck_r=4.0 * s,
               ch_w=11.0, wind_r=wind_r,
               pocket=(x_post - 14.0, x_post + 7.0), pocket_w=26.0,
               cowl_h=max(Hd, z_ax + r + 2.5), post_r=3.5, post_head=5.5, z_post_top=z_ax + 3.5,
               slot_r=r + p.run_clear,
               wheel_y0=B / 2 + p.wheel_gap, wheel_y1=B / 2 + p.wheel_gap + p.paddle_width)
    lay["axle_len"] = 2 * lay["wheel_y1"]
    lay["coaming"] = (lay["pocket"][0] - 4.0, lay["pocket"][1] + 2.0)
    lay["ws"] = (lay["pocket"][1] - 1.0, lay["pocket"][1] + 15.0 * s)
    return lay


def planform(lay):
    from shapely.geometry import Point
    from shapely.ops import unary_union
    L, B, rs, rt = lay["L"], lay["B"], lay["stern_r"], lay["tip_r"]
    xb = L / 2 - lay["bow_len"]
    pts = [Point(-L / 2 + rs, B / 2 - rs).buffer(rs, quad_segs=16), Point(-L / 2 + rs, -B / 2 + rs).buffer(rs, quad_segs=16),
           Point(xb, B / 2 - rs).buffer(rs, quad_segs=16), Point(xb, -B / 2 + rs).buffer(rs, quad_segs=16),
           Point(L / 2 - rt, 0).buffer(rt, quad_segs=16)]
    return unary_union(pts).convex_hull


def _x_cut(lay, z):
    if z >= lay["rake_h"]:
        return 1e6
    return lay["L"] / 2 - lay["rake_run"] * (1 - z / lay["rake_h"])


def _hull_slice(lay, z, off):
    from shapely.geometry import box
    P = planform(lay)
    g = P.buffer(off, quad_segs=12) if abs(off) > 1e-9 else P
    return g.intersection(box(-1e4, -1e4, _x_cut(lay, z), 1e4))


def main_hull(lay):
    mf = _mf()
    zs = [(0.0, -lay["chamfer_in"]), (lay["chamfer_h"], 0.0)]
    zs += [(z, 0.0) for z in np.linspace(lay["chamfer_h"], lay["rake_h"], 5)[1:]]
    rr, Hd = lay["deck_r"], lay["Hd"]
    for k in range(8):
        a = k / 7 * math.pi / 2
        zs.append((Hd - rr + rr * math.sin(a), -(rr - rr * math.cos(a))))
    sl = [mf.Manifold.extrude(_cs(_hull_slice(lay, z, o)), 1e-3).translate((0, 0, z - (1e-3 if z > 0 else 0)))
          for z, o in zs]
    return mf.Manifold.batch_hull(sl)


def _rounded_block(geom, z0, z1, r_top):
    mf = _mf()
    sl = [mf.Manifold.extrude(_cs(geom), 1e-3).translate((0, 0, z0))]
    for k in range(7):
        a = k / 6 * math.pi / 2
        z = z1 - r_top + r_top * math.sin(a)
        o = -(r_top - r_top * math.cos(a))
        g = geom.buffer(o, quad_segs=8) if o < -1e-6 else geom
        sl.append(mf.Manifold.extrude(_cs(g), 1e-3).translate((0, 0, z - 1e-3)))
    return mf.Manifold.batch_hull(sl)


def _glyphs_2d(text, h, stroke):
    """Stroke numerals (shared with the Fibonacci cone jig), centred on (0,0)."""
    import fib_cone_jig as F
    from shapely import affinity
    from shapely.ops import unary_union
    gs, x = [], 0.0
    for ch in text:
        if ch == "0":
            from shapely.geometry import Point
            ring = affinity.scale(Point(0, 0).buffer(1.0, quad_segs=24).exterior, 0.3 * h, 0.5 * h)
            g = ring.buffer(stroke / 2, quad_segs=8)
        else:
            g = F.glyph_poly(int(ch), h, stroke)
        w = g.bounds[2] - g.bounds[0]
        gs.append(affinity.translate(g, x + w / 2, 0))
        x += w + 0.35 * h
    u = unary_union(gs)
    x0, y0, x1, y1 = u.bounds
    return affinity.translate(u, -(x0 + x1) / 2, -(y0 + y1) / 2)


def validate(p: BoatParams):
    t = p.race_number.strip()
    if not (1 <= len(t) <= 2 and t.isdigit()):
        raise ValueError("Race number must be 1 or 2 digits (0-9).")
    if p.paddles < 4 or p.paddles > 12:
        raise ValueError("Paddle count must be 4-12.")
    lay = layout(p)
    if lay["R"] - p.paddle_depth < lay["r"] + 3.0:
        raise ValueError("Paddle depth too large: the wheel drum must be at least 3 mm thicker than the axle bore.")
    if lay["ws"][1] > lay["L"] / 2 - 10.0 * lay["s"]:
        raise ValueError("Band span too long for this hull: the cockpit/windshield runs into the bow. "
                         "Shorten the span or lengthen the hull.")
    if lay["pocket"][0] < lay["x_ax"] + lay["slot_r"] + 6.0:
        raise ValueError("Band span too short: the cockpit would overlap the axle slot.")
    if lay["z_floor"] < 4.0:
        raise ValueError("Axle sits too low for the band channel (floor < 4 mm). Use a bigger wheel or less submersion.")
    return lay


# ------------------------------------------------------------------------------------------------ parts
def hull(p: BoatParams, lay: dict | None = None):
    from shapely.geometry import box, Point, Polygon
    from shapely.ops import unary_union
    mf = _mf()
    lay = lay or validate(p)
    s, L, B, Hd = lay["s"], lay["L"], lay["B"], lay["Hd"]
    P = planform(lay)
    deck_in = P.buffer(-2.5, quad_segs=12)
    body = main_hull(lay)

    # stern 'engine cowling' carrying the axle slot
    xa = lay["x_ax"]
    cowl = _rounded_block(_rrect(xa - 9.0, xa + 9.0, B - 2 * lay["deck_r"] + 0.5, 4.0).intersection(deck_in.buffer(1.5)),
                          Hd - 1.0, lay["cowl_h"], 3.0)
    body = body + cowl
    # cockpit coaming
    c0, c1 = lay["coaming"]
    coam = _rounded_block(_rrect(c0, c1, lay["pocket_w"] + 8.0, 5.0).intersection(deck_in), Hd - 1.0, Hd + 6.0 * s, 2.5)
    # windshield: sloped front, vertical back, rounded top
    w0, w1 = lay["ws"]
    Wb, Wt = lay["pocket_w"] + 8.0, lay["pocket_w"] + 4.0
    ws = mf.Manifold.batch_hull([
        _slab(_rrect(w0, w1, Wb, 4.0).intersection(deck_in), Hd - 1.0, 1e-3),
        _slab(_rrect(w0, w0 + 4.5, Wt, 2.2), lay["H_top"] - 2.0, 1e-3),
        _slab(_rrect(w0 + 0.7, w0 + 3.8, Wt - 1.4, 1.5), lay["H_top"] - 0.6, 1e-3),
        _slab(_rrect(w0 + 1.4, w0 + 3.1, Wt - 2.8, 0.8), lay["H_top"] - 1e-3, 1e-3)]) ^ _slab(deck_in, 0, 200)
    body = body + coam + ws
    # deck racing stripes (bow, ahead of the windshield) - raised 0.6
    stripes = unary_union([box(w1 - 2.0, y - 2.0, L, y + 2.0) for y in (-8.0 * s, 8.0 * s)]).intersection(P.buffer(-5.0 * s))
    if not stripes.is_empty:
        body = body + _slab(stripes, Hd - 0.5, 1.1)
    # side speed stripes (ahead of the wheels, behind the bow taper), 45-deg stepped lower edge
    xs0 = xa + lay["R"] + p.wheel_gap + 3.0
    xs1 = L / 2 - lay["bow_len"] + 6.0 * s
    zc = 0.58 * Hd
    side_parts = []
    for k, (dw, dz) in enumerate([(0.6, 0.0), (0.4, -0.25), (0.2, -0.5)]):
        ring = P.buffer(dw, quad_segs=12).difference(P.buffer(-1.0))
        ring = ring.intersection(box(xs0, -1e4, xs1, 1e4))
        side_parts.append(_slab(ring, zc - 2.0 - dz, 4.0 + dz))
    body = body + mf.Manifold.batch_boolean(side_parts, mf.OpType.Add)
    # race-number roundels (45-deg bevel) with debossed numerals, both sides, readable from outside
    xr, zr, R0 = lay["pocket"][0] - 2.0, 0.5 * Hd + 0.5, 8.0 * s
    glyph = _glyphs_2d(p.race_number.strip(), 8.4 * s, 1.5 * s)
    from shapely import affinity
    for side in (-1, 1):
        rd = mf.Manifold.cylinder(1.4, R0 + 0.6 * 1.25, R0 - 1.0, SEG).rotate((90, 0, 0))   # base y=0 -> y=-1.4
        rd = rd.translate((xr, -(B / 2 - 0.6), zr))
        g = affinity.translate(glyph, xr, zr)
        cut = _side_extrude(g, B / 2 + 0.8 - 0.5, B / 2 + 3.0)
        part = rd - cut
        if side > 0:
            part = part.mirror((0, 1, 0))
            # mirroring flips text; rebuild with u mirrored about xr so it reads from starboard
            rd2 = mf.Manifold.cylinder(1.4, R0 + 0.6 * 1.25, R0 - 1.0, SEG).rotate((90, 0, 0)).translate((xr, -(B / 2 - 0.6), zr))
            g2 = affinity.translate(affinity.scale(glyph, -1, 1, origin=(0, 0)), xr, zr)
            part = (rd2 - _side_extrude(g2, B / 2 + 0.8 - 0.5, B / 2 + 3.0)).mirror((0, 1, 0))
        body = body + part
    # bow loop for a pull string: upright fin with a teardrop hole (point up)
    if p.bow_loop:
        fx0, fx1 = L / 2 - 18.0 * s, L / 2 - 7.5 * s
        fin = _rounded_block(_rrect(fx0, fx1, 5.0, 2.4), Hd - 1.0, Hd + 10.0, 2.4)
        hr, hz = 2.4, Hd + 4.6
        td = Point(0, 0).buffer(hr, quad_segs=16).union(Polygon([(-hr * 0.7071, hr * 0.7071), (0, hr * 1.4142), (hr * 0.7071, hr * 0.7071)]))
        td = affinity.translate(td, (fx0 + fx1) / 2, hz)
        hole = _side_extrude(td, -5.0, 5.0)
        body = body + (fin - hole)

    # ---- cuts: cockpit pocket, band channel, axle slot
    zf = lay["z_floor"]
    pk0, pk1 = lay["pocket"]
    cuts = [_slab(_rrect(pk0, pk1, lay["pocket_w"], 6.0), zf, 200.0),
            _slab(_rrect(xa - lay["wind_r"] - 2.0, pk0 + 4.0, lay["ch_w"], lay["ch_w"] / 2 - 0.01), zf, 200.0)]
    sr, za = lay["slot_r"], lay["z_ax"]
    yb = B / 2 + 5.0
    cuts.append(_ycyl(sr, -yb, yb, xa, za))
    mouth = sr - p.snap_lip
    cuts.append(_slab(box(xa - mouth, -yb, xa + mouth, yb), za, 200.0))
    body = body - mf.Manifold.batch_boolean(cuts, mf.OpType.Add)
    # steering-post band anchor with a 45-deg flared head
    pr, ph = lay["post_r"], lay["post_head"]
    zt = lay["z_post_top"]
    post = mf.Manifold.cylinder(zt - (ph - pr) - 1.5 - zf + 0.5, pr, pr, SEG).translate((lay["x_post"], 0, zf - 0.5))
    head = mf.Manifold.cylinder(ph - pr, pr, ph, SEG).translate((lay["x_post"], 0, zt - (ph - pr) - 1.5))
    cap = mf.Manifold.cylinder(1.5, ph, ph - 1.0, SEG).translate((lay["x_post"], 0, zt - 1.5))
    body = body + post + head + cap
    return body


def axle(p: BoatParams, lay: dict | None = None):
    """D-section axle along y (assembly frame), flat facing -z... returned in PRINT frame: lying on its flat on z=0."""
    from shapely.geometry import Point, box
    mf = _mf()
    lay = lay or layout(p)
    r = lay["r"]
    A = lay["axle_len"]
    D = Point(0, 0).buffer(r, quad_segs=24).intersection(box(-r, -D_FLAT_K * r, r, r))
    ch = 0.5
    sl = [mf.Manifold.extrude(_cs(D.buffer(-ch, quad_segs=6)), 1e-3),
          mf.Manifold.extrude(_cs(D), 1e-3).translate((0, 0, ch)),
          mf.Manifold.extrude(_cs(D), 1e-3).translate((0, 0, A - ch - 1e-3)),
          mf.Manifold.extrude(_cs(D.buffer(-ch, quad_segs=6)), 1e-3).translate((0, 0, A - 1e-3))]
    m = mf.Manifold.batch_hull(sl)                        # axis along z, flat at y = -0.7r
    m = m.rotate((0, 90, 0))                              # axis along x; (u,v,w)->(w, v, -u)
    m = m.rotate((90, 0, 0))                              # flat (v=-0.7r) -> z = -0.7r
    bb = m.bounding_box()
    return m.translate((-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]))


def wheel(p: BoatParams, n: int | None = None, lay: dict | None = None):
    """Paddle wheel in PRINT frame: axis z, flat on the bed. Straight radial paddles -> identical left/right."""
    from shapely.geometry import Point, LineString, box
    from shapely.ops import unary_union
    mf = _mf()
    lay = lay or layout(p)
    n = n or p.paddles
    R, r, W = lay["R"], lay["r"], p.paddle_width
    Rd = R - p.paddle_depth
    blades = []
    for k in range(n):
        a = 2 * math.pi * k / n
        e = np.array([math.cos(a), math.sin(a)])
        blades.append(LineString([e * (Rd - 1.0), e * (R - p.paddle_t / 2)]).buffer(p.paddle_t / 2, quad_segs=8))
    g = unary_union(blades + [Point(0, 0).buffer(Rd, quad_segs=48)])
    # fillets at blade roots (kid-friendly, stronger)
    g = g.buffer(0.8, quad_segs=6).buffer(-0.8, quad_segs=6)
    m = _slab(g, 0, W)
    # soften the drum's outer edges: 0.6 chamfer rings top & bottom
    rc = r + p.fit_clear
    bore2d = Point(0, 0).buffer(rc, quad_segs=32).intersection(box(-rc, -(D_FLAT_K * r + p.fit_clear), rc, rc))
    bore = _slab(bore2d, -1, W + 2)
    lead = mf.Manifold.cylinder(0.6, rc + 0.5, rc, SEG)       # lead-in chamfers both ends
    m = m - bore - lead.translate((0, 0, -1e-3)) - lead.rotate((180, 0, 0)).translate((0, 0, W + 1e-3))
    return m


# ------------------------------------------------------------------------------------------------ assembly
def _place_wheel(tm_wheel, lay, side):
    import trimesh
    w = tm_wheel.copy()
    W = w.bounds[1, 2]
    # wheel print frame: axis z; bore flat at y=-0.7r. Assembly: axis along y, flat facing -z.
    # rotate -90 about x: (x,y,z)->(x, z, -y): bore flat y=-0.7r -> z=+0.7r. Use +90: (x,y,z)->(x,-z,y): flat -> z=-0.7r
    T = trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0])
    w.apply_transform(T)                                  # axial now y in [-W, 0]
    if side > 0:
        w.apply_translation((0, lay["wheel_y0"] + W, 0))
    else:
        M = trimesh.transformations.reflection_matrix([0, 0, 0], [0, 1, 0])   # identical part, flipped over
        w.apply_transform(M)
        w.apply_translation((0, -lay["wheel_y0"] - W, 0))
        w.fix_normals()
    w.apply_translation((lay["x_ax"], 0, lay["z_ax"]))
    return w


def _place_axle(tm_axle, lay):
    a = tm_axle.copy()
    # print frame: axis x, flat on z=0. Assembly: axis y, flat facing -z, centre at (x_ax, 0, z_ax)
    import trimesh
    a.apply_translation((0, 0, -lay["r"] * D_FLAT_K))     # axis to z = 0
    a.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1]))
    a.apply_translation((lay["x_ax"], 0, lay["z_ax"]))
    return a


def band_mesh(lay, wound=False, r_band=0.9):
    """Two strands from the post (front tangent) to the axle top/bottom tangents; wound=True adds the wrap envelope."""
    import trimesh
    xp, za, xa = lay["x_post"], lay["z_ax"], lay["x_ax"]
    zt = lay["z_post_top"] - lay["post_head"] + lay["post_r"] - 2.5      # hooked just below the head
    rr = lay["r"] + r_band
    parts = []
    for y in (-1.6, 1.6):
        for zz in (za + rr, za - rr):
            a, b = np.array([xp, np.sign(y) * (lay["post_r"] + r_band + 0.05), zt]), np.array([xa, y, zz])
            c = trimesh.creation.cylinder(radius=r_band, segment=[a - (b - a) * 0.0, b], sections=16)
            parts.append(c)
    if wound:
        parts.append(trimesh.creation.cylinder(radius=lay["wind_r"], segment=[[xa, -4.0, za], [xa, 4.0, za]], sections=48))
    else:
        parts.append(trimesh.creation.annulus(r_min=lay["r"] + 0.05, r_max=rr + r_band, segment=[[xa, -3.5, za], [xa, 3.5, za]], sections=48))
    return trimesh.util.concatenate(parts)


# ------------------------------------------------------------------------------------------------ mass & float
def part_mass(tm, walls=3, line_w=0.42, infill=0.15, top=1.0, bottom=0.8, solid_below=None):
    """Printed mass: perimeter shell (walls*line_w, top/bottom shells ~same) + infill fraction of the interior.
    Returns (grams, centre of mass)."""
    t = walls * line_w
    A = float(tm.area)
    V = float(tm.volume)
    tri_c = tm.triangles_center
    a = tm.area_faces
    c_shell = (tri_c * a[:, None]).sum(0) / a.sum()
    v_shell = min(V, A * (t + (top + bottom) / 2) / 2)   # side walls t, flat skins ~0.9: average the two
    v_int = max(0.0, V - v_shell)
    c_vol = np.asarray(tm.center_mass)
    c_int = (c_vol * V - c_shell * v_shell) / v_int if v_int > 1e-6 else c_vol
    m_eff = v_shell + infill * v_int
    cg = (c_shell * v_shell + c_int * infill * v_int) / m_eff
    return RHO_PLA * m_eff, cg


def _submerged(meshes, zw):
    import trimesh
    vol, mom = 0.0, np.zeros(3)
    for m in meshes:
        if m.bounds[0, 2] >= zw:
            continue
        if m.bounds[1, 2] <= zw:
            v = float(m.volume); vol += v; mom += v * np.asarray(m.center_mass); continue
        sub = trimesh.intersections.slice_mesh_plane(m, plane_normal=[0, 0, -1], plane_origin=[0, 0, zw], cap=True)
        if len(sub.faces) == 0:
            continue
        v = abs(float(sub.volume))
        vol += v; mom += v * np.asarray(sub.center_mass)
    return vol, (mom / vol if vol > 0 else mom)


def _rot_y(meshes, theta, about):
    import trimesh
    T = trimesh.transformations.rotation_matrix(theta, [0, 1, 0], point=about)
    out = []
    for m in meshes:
        c = m.copy(); c.apply_transform(T); out.append(c)
    return out, T


def _waterline(meshes, vol_target):
    lo = min(m.bounds[0, 2] for m in meshes); hi = max(m.bounds[1, 2] for m in meshes)
    for _ in range(40):
        mid = (lo + hi) / 2
        v, _ = _submerged(meshes, mid)
        if v < vol_target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.005:
            break
    zw = (lo + hi) / 2
    return zw, _submerged(meshes, zw)


def _second_moments(poly):
    """Waterplane second moments about its centroid: (I_roll about x-axis, I_pitch about y-axis, area, centroid)."""
    def ring(c):
        x, y = np.asarray(c.coords).T
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        return (cr.sum() / 2, (cr * (x + x1)).sum() / 6, (cr * (y + y1)).sum() / 6,
                (cr * (y * y + y * y1 + y1 * y1)).sum() / 12, (cr * (x * x + x * x1 + x1 * x1)).sum() / 12)
    from shapely.geometry.polygon import orient
    tot = np.zeros(5)
    for g in getattr(poly, "geoms", [poly]):
        g = orient(g, 1.0)
        tot += np.array(ring(g.exterior))
        for h in g.interiors:
            tot += np.array(ring(h))
    A, Sx, Sy, Ixx, Iyy = tot
    cx, cy = Sx / A, Sy / A
    return Ixx - A * cy * cy, Iyy - A * cx * cx, A, (cx, cy)


def float_check(p: BoatParams, out: dict, lay: dict, band_g=1.5) -> dict:
    """Free-floating equilibrium (heave + pitch) in fresh water, roll/pitch metacentric heights."""
    hull_tm = out["hull"]
    wl = _place_wheel(out["wheel"], lay, -1); wr = _place_wheel(out["wheel"], lay, +1)
    ax = _place_axle(out["axle"], lay)
    items = [("hull", hull_tm, dict(walls=p.walls, infill=p.infill)),
             ("axle", ax, dict(walls=p.walls, infill=p.infill)),
             ("wheel_L", wl, dict(walls=p.walls, infill=p.infill)),
             ("wheel_R", wr, dict(walls=p.walls, infill=p.infill))]
    masses, cgs = {}, {}
    for k, m, kw in items:
        g, c = part_mass(m, **kw); masses[k] = g; cgs[k] = c
    masses["band"] = band_g
    cgs["band"] = np.array([(lay["x_post"] + lay["x_ax"]) / 2, 0.0, lay["z_ax"]])
    M = sum(masses.values())
    CG = sum(masses[k] * cgs[k] for k in masses) / M
    meshes = [m for _, m, _ in items]
    Vt = M / RHO_WATER

    def solve_theta(th):
        ms, _ = _rot_y(meshes, th, CG)
        zw, (v, cb) = _waterline(ms, Vt)
        return cb[0] - CG[0], zw, cb, ms

    lo, hi = math.radians(-12), math.radians(12)
    flo = solve_theta(lo)[0]; fhi = solve_theta(hi)[0]
    th = 0.0
    if flo * fhi < 0:
        for _ in range(22):
            mid = (lo + hi) / 2
            fm = solve_theta(mid)[0]
            if (fm < 0) == (flo < 0):
                lo, flo = mid, fm
            else:
                hi = mid
            if hi - lo < math.radians(0.02):
                break
        th = (lo + hi) / 2
    f, zw, cb, ms = solve_theta(th)
    import trimesh
    T = trimesh.transformations.rotation_matrix(th, [0, 1, 0], point=CG)
    hull_f = ms[0]
    sec = hull_f.section(plane_origin=[0, 0, zw], plane_normal=[0, 0, 1])
    poly = None
    if sec is not None:
        p2, to3 = sec.to_2D(to_2D=np.eye(4))
        polys = p2.polygons_full
        from shapely.ops import unary_union
        poly = unary_union(polys)
    Ir, Ip, Awp, cwp = _second_moments(poly)
    BMr, BMp = Ir / Vt, Ip / Vt
    GMr = cb[2] + BMr - CG[2]
    GMp = cb[2] + BMp - CG[2]
    # hull draft at bow/stern/axle (floating frame z of the hull bottom points)
    def z_of(pt):
        q = T @ np.array([*pt, 1.0]); return q[:3]
    L = lay["L"]
    bot_st = z_of([-L / 2 + 6, 0, 0]); bot_bw = z_of([L / 2 - lay["rake_run"] - 4, 0, 0])
    deck_mid = z_of([0, lay["B"] / 2, lay["Hd"]])
    ax_c = z_of([lay["x_ax"], 0, lay["z_ax"]])
    tip_depth = zw - (ax_c[2] - lay["R"])
    # hull-frame height of the waterline at the axle (for solving axle height)
    inv = np.linalg.inv(T)
    # water plane in hull frame: points with floating z = zw. Height at x_ax (y=0): solve along hull-frame z
    def hull_frame_wl(x):
        # find z such that floating z == zw for hull point (x,0,z): linear in z
        z0, z1 = z_of([x, 0, 0])[2], z_of([x, 0, 10])[2]
        return (zw - z0) / (z1 - z0) * 10.0
    return dict(
        mass_g={k: round(v, 1) for k, v in masses.items()}, total_mass_g=round(M, 1),
        displacement_ml=round(Vt / 1000, 1),
        trim_deg=round(math.degrees(th), 2),
        trim_note="bow up" if th < -1e-4 else ("bow down" if th > 1e-4 else "level"),
        draft_stern_mm=round(zw - bot_st[2], 2), draft_bow_mm=round(zw - bot_bw[2], 2),
        draft_mean_mm=round(hull_frame_wl(0.0), 2),
        freeboard_mid_mm=round(deck_mid[2] - zw, 2),
        waterline_at_axle_hull_frame_mm=round(hull_frame_wl(lay["x_ax"]), 2),
        paddle_tip_submersion_mm=round(tip_depth, 2),
        cg_mm=[round(float(c), 2) for c in CG], cb_mm=[round(float(c), 2) for c in cb],
        waterplane_area_mm2=round(Awp, 0), GM_roll_mm=round(GMr, 1), GM_pitch_mm=round(GMp, 1),
        roll_stable=bool(GMr > 0), pitch_stable=bool(GMp > 0),
        _theta=th, _zw=zw, _CG=CG.tolist())


# ------------------------------------------------------------------------------------------------ build / verify
def build_once(p: BoatParams):
    lay = validate(p)
    out = dict(hull=_tm(hull(p, lay)), axle=_tm(axle(p, lay)), wheel=_tm(wheel(p, None, lay)))
    return out, lay


def solve_axle(p: BoatParams, iters=3):
    """Iterate axle height so the paddle tips sit p.submersion below the floating waterline."""
    q = replace(p, z_axle=p.z_axle if p.z_axle is not None else 23.0 * p.hull_length / 130.0)
    fl = None
    for _ in range(iters):
        out, lay = build_once(q)
        fl = float_check(q, out, lay)
        err = fl["paddle_tip_submersion_mm"] - p.submersion
        if abs(err) < 0.25:
            break
        q = replace(q, z_axle=round(q.z_axle + err, 2))
    return q


def build(p: BoatParams, solve: bool = True):
    q = solve_axle(p) if (solve and p.z_axle is None) else p
    out, lay = build_once(q)
    out["wheel_6paddle"] = _tm(wheel(q, 6, lay))
    out["wheel_8paddle"] = _tm(wheel(q, 8, lay))
    return q, out, lay


def check(tm) -> dict:
    parts = tm.split(only_watertight=False)
    ext = tm.extents
    return dict(watertight=bool(tm.is_watertight), winding_consistent=bool(tm.is_winding_consistent),
                bodies=len(parts), volume_cm3=round(float(tm.volume) / 1000, 3),
                min_z=round(float(tm.bounds[0, 2]), 4), size_mm=[round(float(x), 2) for x in ext],
                fits_bed=bool(max(ext[:2]) <= BED_XY and ext[2] <= BED_Z), triangles=int(len(tm.faces)))


def small_parts_ok(tm) -> dict:
    """Heuristic 16 CFR 1501 check: a part cannot fit the 31.7 x 57.1 mm cylinder if its longest bounding-box side
    exceeds the cylinder's diagonal, or if two sides each exceed the cylinder diameter."""
    e = sorted(tm.bounding_box_oriented.primitive.extents)
    diag = math.hypot(SMALL_PARTS_D, SMALL_PARTS_L)
    ok = bool(e[2] > diag or (e[1] > SMALL_PARTS_D and e[2] > SMALL_PARTS_D))
    return dict(extents_sorted_mm=[round(x, 1) for x in e], passes=ok)


def overhang_report(tm, crit_deg=45.0, z_skip=0.05) -> dict:
    n = tm.face_normals; c = tm.triangles_center; a = tm.area_faces
    down = n[:, 2] < 0
    ang = np.degrees(np.arccos(np.clip(-n[:, 2], -1, 1)))
    bed = c[:, 2] < z_skip
    bad = down & ~bed & (ang < 90 - crit_deg - 0.5)
    return dict(overhang_area_mm2=round(float(a[bad].sum()), 2),
                overhang_max_z_extent=round(float(np.ptp(c[bad][:, 2])) if bad.any() else 0.0, 2))


def _ivol(a, b):
    return float((_man(a) ^ _man(b)).volume())


def assembled(out, lay):
    return dict(hull=out["hull"], axle=_place_axle(out["axle"], lay),
                wheel_L=_place_wheel(out["wheel"], lay, -1), wheel_R=_place_wheel(out["wheel"], lay, +1))


def verify(p: BoatParams, out: dict, lay: dict) -> dict:
    res = {}
    for k in ("hull", "axle", "wheel_6paddle", "wheel_8paddle"):
        c = check(out[k]); c["small_parts"] = small_parts_ok(out[k]); c["overhang"] = overhang_report(out[k])
        c["ok"] = bool(c["watertight"] and c["winding_consistent"] and c["bodies"] == 1 and c["volume_cm3"] > 0
                       and c["fits_bed"] and c["min_z"] >= -1e-6 and c["small_parts"]["passes"])
        res[k] = c
    A = assembled(out, lay)
    hm, am = _man(A["hull"]), _man(A["axle"])
    inter = {"hull&axle": _ivol(A["hull"], A["axle"]), "hull&wheel_L": _ivol(A["hull"], A["wheel_L"]),
             "hull&wheel_R": _ivol(A["hull"], A["wheel_R"]), "axle&wheel_L": _ivol(A["axle"], A["wheel_L"]),
             "axle&wheel_R": _ivol(A["axle"], A["wheel_R"])}
    band = band_mesh(lay, wound=False); bandw = band_mesh(lay, wound=True)
    band_hit = sum(_ivol(A["hull"], b) for b in band.split(only_watertight=False) if b.is_volume)
    wound = [b for b in bandw.split(only_watertight=False) if b.is_volume][-1]
    wound_hit = _ivol(A["hull"], wound)
    gaps = dict(wheel_to_hull_mm=round(min(_man(A["wheel_L"]).min_gap(hm, 10.0), _man(A["wheel_R"]).min_gap(hm, 10.0)), 3),
                axle_to_slot_mm=round(am.min_gap(hm, 5.0), 3),
                wheel_bore_clearance_per_side_mm=p.fit_clear, slot_running_clearance_per_side_mm=p.run_clear,
                slot_mouth_mm=round(2 * (lay["slot_r"] - p.snap_lip), 2), axle_d_mm=p.axle_d,
                axle_across_flat_mm=round(lay["r"] * (1 + D_FLAT_K), 2))
    res["fit"] = dict(interference_mm3={k: round(v, 4) for k, v in inter.items()},
                      band_strands_vs_hull_mm3=round(band_hit, 4), wound_band_envelope_vs_hull_mm3=round(wound_hit, 4),
                      **gaps)
    f = res["fit"]
    f["ok"] = bool(all(v < 0.05 for v in inter.values()) and band_hit < 0.05 and wound_hit < 0.05
                   and f["wheel_to_hull_mm"] >= p.wheel_gap - 0.3 and f["axle_to_slot_mm"] > 0.05)
    return res


def band_recommendation(p: BoatParams, lay: dict | None = None) -> dict:
    """Pick the #3x band whose flat length is 1.05-1.35 x the anchor-to-axle span (slight slack: the band winds
    onto the axle; too long = slack first turns, too short = over-stretched at full wind)."""
    lay = lay or layout(p)
    span = p.band_span
    wrap = math.pi * (p.axle_d + 2 * 0.8)            # band length taken per axle turn (two strands side by side)
    rows = []
    for name, (l0, w, t) in BANDS.items():
        ratio = l0 / span
        # safe working stretch ~3.5x flat length; extra length available for wrapping
        turns = max(0.0, (3.5 * l0 - span) / wrap)
        rows.append(dict(band=name, flat_len_mm=l0, width_mm=w, ratio=round(ratio, 2), est_turns=round(turns, 1)))
    ok = [r for r in rows if 1.05 <= r["ratio"] <= 1.35 and r["width_mm"] < 4]
    best = min(ok, key=lambda r: abs(r["ratio"] - 1.17)) if ok else min(rows, key=lambda r: abs(r["ratio"] - 1.17))
    run = best["est_turns"] * math.pi * p.wheel_d * 0.5    # ~50 % paddle slip
    return dict(span_mm=span, recommended=best["band"], est_turns=best["est_turns"],
                est_run_m=round(run / 1000, 2), table=rows)


def report(p: BoatParams, lay: dict) -> dict:
    return dict(hull_LxBxH_mm=[round(lay["L"], 1), round(lay["B"], 1), round(lay["H_top"], 1)],
                overall_width_with_wheels_mm=round(lay["axle_len"], 1), axle_length_mm=round(lay["axle_len"], 1),
                axle_height_mm=round(lay["z_ax"], 2), axle_x_from_stern_mm=round(lay["x_ax"] + lay["L"] / 2, 1),
                band_span_mm=p.band_span, channel_floor_z_mm=round(lay["z_floor"], 2))


def stl_bytes(tm) -> bytes:
    return tm.export(file_type="stl")


def params_dict(p):
    return asdict(p)
