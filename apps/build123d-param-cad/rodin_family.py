"""CapelDesigns Rodin coil family expansion (mm): pendant, mini, large split coil + stands, winding stands, mold masters.

Reuses the parametric Rodin torus (``geometry.TorusParams`` + ``boolean_mesh.grooved_solid``, the same
manifold3d pipeline that made the 70/100/125 mm listing STLs) and the tower-v3 / Moai mold seating constants
(``moai_mold``: 0.25 mm/side frame clearance, 1.6 mm groove, 1.5 mm glue-bead channel, 1.6 x 3.0 mm vertical
outer lip, 3.0 mm frame wall, 0.4 mm chamfers). No logo or maker's mark anywhere.

Sizing rule (owner): royal cubit C = 523.6 mm, HALVING fractions only (C/2 ... C/64).  Every coil lands one real
diameter exactly on a halving fraction:
  * pendant  ID = C/32 = 16.3625, OD 40.0, 13 turns per direction, Ø3 bail loop (hole axis along the pendant face)
  * mini     ID = C/32 = 16.3625, OD 55.0, 25 turns per direction (same "eye" as the pendant)
  * large    centre-line Ø = C/4 = 130.9, OD 170.9, 2 x 12 grooves, printed as 2 keyed, glue-able halves

Lattice: the photo-replica crisscross (both rotational directions, one family each).  The sweep is chosen near the
150° signature so that each direction is ONE continuous closed groove of N turns: 2·sweep = 360·k/N, gcd(k, N) = 1
(13 -> 152.31°, 25 -> 151.20°, 12 -> 165°).  So a single wire per direction fills every groove (bifilar-ready).

Stand: round base with a concave saddle that fits the coil's lower tube, a wire-exit slot (front, between 4 and 5)
and a vortex-math index ring: 9 ticks + upright embossed numerals 1-9 (9 at the top, clockwise), 0.6 mm raised.
Winding stand: a flat "Γ" spindle plate (foot + upright + cantilever bar axle with a tip hook; the coil hangs on the
axle through its hole and turns like a wheel) + a cross foot that slots in with a halving joint.  Both flat parts
print with no supports.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

from boolean_mesh import _to_manifold, groove_tubes, grooved_solid
from geometry import MM_PER_IN, TorusParams, all_paths, cutter_radius, min_wall
from moai_mold import CLR, FRAME_CH, FRAME_WALL, GR_DEPTH, LIP_CH, LIP_CHANNEL, LIP_HEIGHT, LIP_WIDTH, PLATE_RIM, PLATE_T

CUBIT = 523.6
HALVING = {f"1/{2 ** n}": CUBIT / 2 ** n for n in range(1, 7)}  # 1/2 ... 1/64
BED = (225.0, 225.0, 245.0)
OVERLAP = 0.5  # half torus / keys sink this far into the plate (manifold union, as mold.py)
SEG = 192
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def halving_match(x: float, tol: float = 1e-3):
    """Name of the halving fraction equal to x (mm) within tol, else None."""
    for k, v in HALVING.items():
        if abs(v - x) <= tol:
            return k
    return None


def closing_sweep(n: int, target: float = 150.0) -> float:
    """Sweep (deg) nearest ``target`` that closes each direction into ONE groove loop through all n grooves."""
    best = None
    for k in range(1, 2 * n):
        if math.gcd(k, n) != 1:
            continue
        s = 180.0 * k / n
        if 0 < s <= 360 and (best is None or abs(s - target) < abs(best - target)):
            best = s
    return float(best)


@dataclass(frozen=True)
class Coil:
    name: str
    od: float  # mm, outer diameter (rim to rim)
    id: float  # mm, hole diameter
    turns: int  # grooves per rotational direction
    groove_w: float  # mm
    groove_d: float  # mm
    wire: str  # suggested magnet wire
    bail: bool = False
    split_keys: str = "filament"  # "filament" (Ø1.75 filament offcut pins) | "pegs" (printed pegs + sockets)
    sweep: float | None = None  # None = closing_sweep(turns)
    cubit_dim: str = "ID"  # which dimension is the halving fraction

    @property
    def R(self) -> float:
        return (self.od + self.id) / 4.0

    @property
    def r(self) -> float:
        return (self.od - self.id) / 4.0

    @property
    def centerline(self) -> float:
        return 2.0 * self.R

    @property
    def height(self) -> float:
        return 2.0 * self.r

    @property
    def sweep_deg(self) -> float:
        return closing_sweep(self.turns) if self.sweep is None else self.sweep


PENDANT = Coil("pendant", 40.0, HALVING["1/32"], 13, 1.2, 0.9, "18-20 AWG (1.0-0.8 mm) magnet wire", bail=True)
MINI = Coil("mini", 55.0, HALVING["1/32"], 25, 0.8, 0.65, "22 AWG (0.64 mm) magnet wire; 24 AWG fits loosely")
LARGE = Coil("large", 2 * HALVING["1/8"] + 40.0, 2 * HALVING["1/8"] - 40.0, 12, 3.175, 3.175,
             "12-10 AWG (2.05-2.59 mm) or 1/8 in soft copper", split_keys="pegs", cubit_dim="centerline")
PRESETS = {"pendant": PENDANT, "mini": MINI, "large": LARGE}

# bail loop (pendant): ring in the plane of the radius and the coil axis, so the chain runs across the face
BAIL_OUTER_R = 3.0
BAIL_HOLE_D = 3.0
BAIL_T = 2.2  # ring thickness along the rim tangent
BAIL_GAP = 1.6  # ring bottom stands this far off the rim (wire passes the rim nodes beside it)
BAIL_MARGIN = 0.3  # stalk keeps this off the groove edges


def torus_params(c: Coil) -> TorusParams:
    i = 1 / MM_PER_IN
    # rotate so a rim tile (midway between two groove nodes) faces +Y: the bail sits there
    rot = 90.0 - 180.0 / c.turns
    return TorusParams(major_radius=c.R * i, tube_radius=c.r * i, n_grooves=c.turns, groove_width=c.groove_w * i,
                       groove_depth=c.groove_d * i, pattern="photo", sweep_deg=c.sweep_deg, rotation_deg=rot)


RES_LADDER = (1.0, 0.97, 1.04, 0.93, 1.08)  # path-step multipliers tried until the STL round trip is watertight


def res_kw(c: Coil, hires: bool, attempt: int = 0) -> dict:
    """Mesh resolution in inches for grooved_solid (chord, path step, profile arc segments).

    hires: profile sagitta ρ(1 − cos(π/2n)) ≈ 0.008-0.014 mm, path step 0.5/0.6 mm, torus facets 0.012/0.02 mm.
    ``attempt`` nudges the path step: float32 STL rounding occasionally turns a boolean sliver into a
    non-manifold edge, and a slightly different sampling avoids it (the build script retries)."""
    if not hires:
        return dict(chord=0.05 / MM_PER_IN, ds=min(1.0, c.groove_w) / MM_PER_IN, n_arc=8)
    big = c.od > 100
    k = RES_LADDER[attempt % len(RES_LADDER)]
    return dict(chord=(0.02 if big else 0.012) / MM_PER_IN, ds=k * (0.6 if big else 0.5) / MM_PER_IN,
                n_arc=12 if big else 8)


def stl_roundtrip_ok(man) -> bool:
    """True if the part stays a single watertight shell after float32 STL export + re-import."""
    import io

    import trimesh

    b = to_trimesh(man).export(file_type="stl")
    r = trimesh.load(io.BytesIO(b), file_type="stl")
    return bool(r.is_watertight and len(r.split(only_watertight=False)) == 1)


def loops(c: Coil) -> int:
    from boolean_mesh import chain_paths

    p = torus_params(c)
    return len(chain_paths(all_paths(p, 241, radius=p.tube_radius)))


def wall_mm(c: Coil) -> Tuple[float, float]:
    w, th = min_wall(torus_params(c))
    return w * MM_PER_IN, th


# ---- manifold helpers ------------------------------------------------------------------------------------------

def _M():
    import manifold3d as mf

    return mf


def to_trimesh(man):
    import trimesh

    m = man.to_mesh64()
    tm = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3].astype(float), np.asarray(m.tri_verts).astype(np.int64),
                         process=True)
    return tm


def on_bed(man):
    b = man.bounding_box()
    return man.translate((0.0, 0.0, -b[2]))


def from_trimesh(tm):
    return _to_manifold(np.asarray(tm.vertices, float), np.asarray(tm.faces, np.int64))


# ---- coil ----------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=12)
def grooved_mm(c: Coil, hires: bool = False, attempt: int = 0):
    V, F = grooved_solid(torus_params(c), **res_kw(c, hires, attempt))
    return _to_manifold(V * MM_PER_IN, F)


def cutters_mm(c: Coil, hires: bool = False):
    mf = _M()
    kw = res_kw(c, hires)
    tubes = [_to_manifold(V * MM_PER_IN, F) for V, F in groove_tubes(torus_params(c), kw["ds"], kw["n_arc"])]
    return mf.Manifold.batch_boolean(tubes, mf.OpType.Add)


def bail_stalk_half_diagonals(c: Coil) -> Tuple[float, float]:
    """Rhombic rim tile between two groove nodes, inset so the stalk clears the groove edges by BAIL_MARGIN.

    At the rim the grooves run at slope dz/ds = r / ((R + r)·k), k = sweep/180°, through nodes spaced
    2π(R + r)/N along the rim.  Returns (half width along the rim, half height along z) of the inset rhombus.
    """
    a = (c.R + c.r) * math.pi / c.turns
    b = a * c.r / ((c.R + c.r) * c.sweep_deg / 180.0)
    rin = a * b / math.hypot(a, b)
    f = 1.0 - (c.groove_w / 2.0 + BAIL_MARGIN) / rin
    if f <= 0.2:
        raise ValueError("rim tile too small for a bail stalk")
    return f * a, f * b


def bail_mm(c: Coil, solid: bool = False, segs: int = 64):
    """Bail loop at +Y: rhombic stalk out of the rim tile + ring (Ø3 hole along X) standing in the YZ plane.

    ``solid`` fills the hole (mold masters: drill Ø3 along X after casting)."""
    mf = _M()
    ha, hb = bail_stalk_half_diagonals(c)
    y_rim = c.R + c.r
    y0, y1 = y_rim - 2.0, y_rim + BAIL_GAP + 1.0
    rh = mf.CrossSection([[(ha, 0.0), (0.0, hb), (-ha, 0.0), (0.0, -hb)]])  # (x, z)
    stalk = mf.Manifold.extrude(rh, y1 - y0).rotate((-90.0, 0.0, 0.0))  # extrude along +Y; rotate maps z->y
    stalk = stalk.translate((0.0, y0, 0.0))
    yc = y_rim + BAIL_GAP + BAIL_OUTER_R
    ring = mf.Manifold.cylinder(BAIL_T, BAIL_OUTER_R, BAIL_OUTER_R, segs, center=True)
    if not solid:
        ring = ring - mf.Manifold.cylinder(BAIL_T + 2, BAIL_HOLE_D / 2, BAIL_HOLE_D / 2, segs, center=True)
    ring = ring.rotate((0.0, 90.0, 0.0)).translate((0.0, yc, 0.0))  # cylinder axis Z -> X
    return stalk + ring


def coil_mm(c: Coil, hires: bool = False, solid_bail: bool = False, attempt: int = 0):
    """Finished coil former (bail included), centred, equator at z = 0."""
    g = grooved_mm(c, hires, attempt)
    return g + bail_mm(c, solid_bail) if c.bail else g


def bail_groove_interference(c: Coil) -> float:
    """mm³ of bail that would sit inside a groove cutter (should be ~0)."""
    if not c.bail:
        return 0.0
    return (bail_mm(c) ^ cutters_mm(c, False)).volume()


# ---- split halves --------------------------------------------------------------------------------------------------

PIN_D = 1.75  # filament offcut
PIN_SOCKET_D = 1.95
PEG_D = 6.0
PEG_CLR = 0.2  # per side
PEG_H = 4.0
GLUE_W, GLUE_D = 1.2, 0.6


def key_angles(c: Coil) -> List[float]:
    """Asymmetric so the halves only mate one way round (keeps the groove lattice continuous at the seam)."""
    return [10.0, 110.0, 230.0] if c.bail else [30.0, 130.0, 250.0]  # gaps 100/120/140°


def _at_R(c: Coil, man, ang: float):
    a = math.radians(ang)
    return man.translate((c.R * math.cos(a), c.R * math.sin(a), 0.0))


def key_pin_mm(c: Coil):
    """Printed key pin for 'pegs' halves: Ø6 x (2·depth − 0.6), 0.6 mm chamfers, prints standing on end."""
    mf = _M()
    L, ch, rr = 2 * socket_depth(c) - 0.6, 0.6, PEG_D / 2
    return mf.Manifold.revolve(mf.CrossSection([[(0, 0), (rr - ch, 0), (rr, ch), (rr, L - ch), (rr - ch, L), (0, L)]]),
                               48)


def socket_depth(c: Coil) -> float:
    return min(3.0, c.r - c.groove_d - 1.0) if c.split_keys == "filament" else PEG_H + 1.0


def halves_mm(c: Coil, hires: bool = False, attempt: int = 0) -> Dict[str, object]:
    """{'half_top', 'half_bottom'}: split at the equator, both printed flat face down (z = 0).

    filament: Ø1.95 sockets in BOTH halves for Ø1.75 filament pins (cut pins 2·depth − 0.5 long).
    pegs: Ø6.4 sockets (0.2 mm/side) in BOTH halves for 3 separately printed Ø6 x 9.4 key pins (printed standing,
    no supports) + a glue-relief channel ring on both faces.  Pegs moulded onto a face would point into the bed.
    Bottom half is turned over by a 180° rotation about X, (x, y, z) -> (x, −y, −z), so it is not mirrored."""
    mf = _M()
    solid = coil_mm(c, hires, attempt=attempt)
    top = solid.trim_by_plane((0, 0, 1), 0.0)
    bot = solid.trim_by_plane((0, 0, -1), 0.0)
    flip = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]], float)
    d = socket_depth(c)
    angs = key_angles(c)
    if c.split_keys == "filament":
        cut = [_at_R(c, mf.Manifold.cylinder(d + 1, PIN_SOCKET_D / 2, PIN_SOCKET_D / 2, 32).translate((0, 0, -1)), a)
               for a in angs]
        tool = mf.Manifold.batch_boolean(cut, mf.OpType.Add)
        top = top - tool
        bot = bot - tool.mirror((0, 0, 1))  # same angles, mirrored into the bottom half's face (z <= 0)
    else:
        sock_r = PEG_D / 2 + PEG_CLR
        sock = mf.Manifold.revolve(mf.CrossSection([[(0, -1.0), (sock_r + 0.4, -1.0), (sock_r + 0.4, 0.0),
                                                      (sock_r, 0.4), (sock_r, d), (0, d)]]), 48)
        socks = mf.Manifold.batch_boolean([_at_R(c, sock, a) for a in angs], mf.OpType.Add)
        gr = c.R + 0.55 * c.r
        glue = (mf.Manifold.cylinder(GLUE_D + 1, gr + GLUE_W / 2, gr + GLUE_W / 2, SEG)
                - mf.Manifold.cylinder(GLUE_D + 3, gr - GLUE_W / 2, gr - GLUE_W / 2, SEG).translate((0, 0, -1)))
        top = top - socks - glue.translate((0, 0, -1.0))
        bot = bot - socks.mirror((0, 0, 1)) - glue.mirror((0, 0, 1)).translate((0, 0, 1.0))
    # print pose: both halves flat face down (top half already is; bottom half turned over)
    top_p = top
    bot_p = bot.transform(flip)
    return {"half_top": on_bed(top_p), "half_bottom": on_bed(bot_p)}


# ---- stand ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StandDims:
    base_d: float
    base_t: float
    cradle_in: float
    cradle_out: float
    cradle_h: float
    seat_gap: float
    tick_r0: float
    tick_r1: float
    num_r: float
    num_h: float
    emboss: float
    slot_w: float
    cubit_dim: str
    cubit_value: float


def stand_dims(c: Coil) -> StandDims:
    big = c.od > 100
    base_t = 5.0 if big else 3.0
    cin, cout = c.R - 0.8 * c.r, c.R + 0.8 * c.r
    num_h = 9.0 if big else (5.0 if c.od < 45 else 5.5)
    t0 = cout + 1.0
    t1 = t0 + (3.5 if big else 2.0)
    if c.name == "pendant":
        base_d = HALVING["1/8"]
        num_r = base_d / 2 - 0.8 - num_h / 2 - 0.6
        cd, cv = "base OD", base_d
    elif c.name == "mini":
        num_r = HALVING["1/8"] / 2
        base_d = 2 * (num_r + num_h / 2 + 2.0)
        cd, cv = "index-circle Ø (numeral centres)", 2 * num_r
    else:
        num_r = t1 + 1.5 + num_h / 2
        base_d = 2 * (num_r + num_h / 2 + 2.0)
        cd, cv = "seat centre-line Ø (= coil centre-line)", c.centerline
    return StandDims(base_d, base_t, cin, cout, 0.30 * c.r + 1.0, 1.0, t0, t1, num_r, num_h, 0.6,
                     5.0 if big else 3.0, cd, cv)


def _numeral(text: str, h: float):
    """Polygon(s) of a bold numeral of cap height h, centred at the origin (matplotlib TextPath, DejaVu Sans Bold)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    tp = TextPath((0, 0), text, size=1.0, prop=FontProperties(fname=FONT))
    polys = [np.asarray(p) for p in tp.to_polygons() if len(p) >= 3]
    allp = np.vstack(polys)
    lo, hi = allp.min(0), allp.max(0)
    s = h / (hi[1] - lo[1])
    cen = (lo + hi) / 2
    return [((p - cen) * s) for p in polys]


def numeral_mm(text: str, h: float, height: float):
    mf = _M()
    polys = _numeral(text, h)
    cs = mf.CrossSection([p.tolist() for p in polys], mf.FillRule.EvenOdd)
    return mf.Manifold.extrude(cs, height)


def stand_mm(c: Coil):
    """Coil stand, base bottom at z = 0 (body + embossed index ring, one shell)."""
    body, marks = stand_parts(c)
    return body + marks


def stand_parts(c: Coil):
    """(body, index marks) as separate manifolds, base bottom at z = 0 (marks kept apart for two-colour renders
    or a filament swap at the emboss layer)."""
    mf = _M()
    d = stand_dims(c)
    T = d.base_t
    base = mf.Manifold.cylinder(T, d.base_d / 2, d.base_d / 2, SEG)
    cradle = (mf.Manifold.cylinder(d.cradle_h + OVERLAP, d.cradle_out, d.cradle_out, SEG)
              - mf.Manifold.cylinder(d.cradle_h + 2 * OVERLAP + 1, d.cradle_in, d.cradle_in, SEG).translate((0, 0, -1)))
    cradle = cradle.translate((0, 0, T - OVERLAP))
    # concave seat: torus of tube radius r + 0.6 (winding clearance), bottom d.seat_gap above the base top
    rs = c.r + 0.6
    seat = mf.Manifold.revolve(mf.CrossSection.circle(rs, 96).translate((c.R, 0.0)), SEG).translate(
        (0, 0, T + d.seat_gap + rs))
    body = base + cradle - seat
    # wire-exit slot: front (−Y), through the cradle and 1 mm into the base top out to the edge
    w = d.slot_w
    slot = mf.Manifold.cube((w, d.base_d / 2 + 2, d.cradle_h + 5)).translate((-w / 2, -d.base_d / 2 - 1, T - 1.0))
    body = body - slot
    # index ring: 9 ticks + numerals 1..9 (9 at +Y, clockwise seen from above), embossed d.emboss
    marks = []
    for n in range(1, 10):
        ang = math.radians(90.0 - 40.0 * n)
        tick = mf.Manifold.cube((d.tick_r1 - d.tick_r0, 0.9 if d.num_h < 8 else 1.4, d.emboss + OVERLAP)).translate(
            (d.tick_r0, -(0.45 if d.num_h < 8 else 0.7), T - OVERLAP))
        marks.append(tick.rotate((0, 0, math.degrees(ang))))
        num = numeral_mm(str(n), d.num_h, d.emboss + OVERLAP)
        # numerals stay upright (read from the front, like the classic vortex-math circle; 6 and 9 unambiguous)
        num = num.translate(
            (d.num_r * math.cos(ang), d.num_r * math.sin(ang), T - OVERLAP))
        marks.append(num)
    return body, mf.Manifold.batch_boolean(marks, mf.OpType.Add)


# ---- winding stand (spindle) -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SpindleDims:
    coils: Tuple[str, ...]
    plate_t: float  # thickness of both flat parts (= axle width across)
    axle_h: float  # axle bar height (in plane)
    axle_top: float  # axle top surface height above the table
    axle_len: float  # usable axle length (upright face -> hook)
    hook_h: float
    upright_w: float
    foot_len: float
    foot_h: float
    cross_len: float
    joint_clr: float
    coil_clear_below: float  # gap between the largest coil's lowest point and the table


def spindle_dims(cs: Tuple[Coil, ...]) -> SpindleDims:
    id_min = min(c.id for c in cs)
    od_max = max(c.od for c in cs)
    big = od_max > 100
    axle_h = 20.0 if big else 8.0
    t = 12.0 if big else 8.0
    if math.hypot(axle_h, t) > id_min - 2:
        raise ValueError("axle bar too big for the coil hole")
    need = od_max / 2 + min(c.id for c in cs if c.od == od_max) / 2 + (15.0 if big else 10.0)
    top = max(need, HALVING["1/8"]) if not big else math.ceil(need)
    hmax = max(c.height for c in cs)
    L = hmax + (30.0 if big else 14.0)
    return SpindleDims(tuple(c.name for c in cs), t, axle_h, top, L, 4.0 if big else 3.0, 16.0 if big else 10.0,
                       L + (60.0 if big else 30.0), 12.0 if big else 8.0, (od_max + 30.0) if big else 80.0, 0.15,
                       top - od_max / 2 - min(c.id for c in cs if c.od == od_max) / 2)


def spindle_parts(cs: Tuple[Coil, ...]):
    """{'spindle_plate', 'cross_foot'} lying flat (print pose) + the assembled pose of the plate for renders."""
    mf = _M()
    d = spindle_dims(cs)
    t, fh, uw = d.plate_t, d.foot_h, d.upright_w
    x_up0 = 0.0
    x_ax0 = uw
    # profile in (x, z): foot, upright, axle, hook (union of rectangles, rounded hook top via polygon)
    foot = mf.CrossSection.square((d.foot_len, fh)).translate((uw + d.axle_len / 2 - d.foot_len / 2, 0.0))
    upright = mf.CrossSection.square((uw, d.axle_top + 6.0)).translate((x_up0, 0.0))
    axle = mf.CrossSection.square((d.axle_len + 4.0, d.axle_h)).translate((x_ax0 - 1.0, d.axle_top - d.axle_h))
    hook = mf.CrossSection.square((4.0, d.axle_h + d.hook_h)).translate((x_ax0 + d.axle_len, d.axle_top - d.axle_h))
    # gusset under the axle root
    g = 0.6 * d.axle_h
    gus = mf.CrossSection([[(uw - 0.5, d.axle_top - d.axle_h - g), (uw + g, d.axle_top - d.axle_h + 0.1),
                            (uw - 0.5, d.axle_top - d.axle_h + 0.1)]])
    prof = foot + upright + axle + hook + gus
    # halving slot (from the bottom, half the foot height) at the foot centre
    xs = uw + d.axle_len / 2
    sw = t + 2 * d.joint_clr
    slot = mf.CrossSection.square((sw, fh / 2 + 0.1)).translate((xs - sw / 2, -0.1))
    prof = prof - slot
    plate = mf.Manifold.extrude(prof, t)  # lies flat: z = thickness
    # cross foot: bar along its length with a slot from the top half-way down
    cl = d.cross_len
    cross = mf.CrossSection.square((cl, fh)) - mf.CrossSection.square((sw, fh / 2 + 0.1)).translate(
        (cl / 2 - sw / 2, fh / 2))
    cross = mf.Manifold.extrude(cross, t)
    # assembled: plate stands in the XZ plane (y = thickness), cross foot along Y through the slot
    plate_asm = plate.rotate((90.0, 0.0, 0.0)).translate((0.0, t / 2, 0.0))
    cross_asm = cross.rotate((90.0, 0.0, 0.0)).rotate((0, 0, 90.0)).translate((xs + t / 2, -cl / 2, 0.0))
    return {"spindle_plate": plate, "cross_foot": cross}, {"plate": plate_asm, "cross": cross_asm, "xs": xs, "dims": d}


# ---- mold masters (pendant, mini) ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class MoldDims:
    key_r: float
    key_at: float  # key centre radius
    frame_id: float
    frame_od: float
    frame_len: float
    frame_gr_in: float
    frame_gr_out: float
    lip_d_in: float
    lip_d_out: float
    plate_d: float
    plate_t_a: float
    plate_t_b: float
    cover: float
    silicone_side: float
    clearance_per_side: float


MOLD_SIDE = 8.0  # silicone between the master's outermost point (bail / keys) and the frame inner wall
MOLD_COVER = 8.0


def mold_dims(c: Coil) -> MoldDims:
    kr = 3.0 if c.od < 45 else 4.0
    ka = c.R + c.r + 2.5 + kr
    reach = max(c.R + c.r + (BAIL_GAP + 2 * BAIL_OUTER_R if c.bail else 0.0), ka + kr)
    ri = reach + MOLD_SIDE
    gr_in, gr_out = ri - CLR, ri + FRAME_WALL + CLR
    li, lo = gr_out + LIP_CHANNEL, gr_out + LIP_CHANNEL + LIP_WIDTH
    plate_r = gr_out + PLATE_RIM
    fill = c.r + MOLD_COVER
    return MoldDims(kr, ka, 2 * ri, 2 * (ri + FRAME_WALL), fill + GR_DEPTH, gr_in, gr_out, 2 * li, 2 * lo, 2 * plate_r,
                    PLATE_T, max(PLATE_T, kr + 2.0), MOLD_COVER, MOLD_SIDE, CLR)


def _mold_plate(d: MoldDims, thick: float):
    mf = _M()
    li, lo = d.lip_d_in / 2, d.lip_d_out / 2
    plate = mf.Manifold.cylinder(thick, d.plate_d / 2, d.plate_d / 2, SEG).translate((0, 0, -thick))
    lip = mf.Manifold.revolve(mf.CrossSection([[(li, -0.5), (lo, -0.5), (lo, LIP_HEIGHT - LIP_CH),
                                               (lo - LIP_CH, LIP_HEIGHT), (li + LIP_CH, LIP_HEIGHT),
                                               (li, LIP_HEIGHT - LIP_CH)]]), SEG)
    ring = (mf.Manifold.cylinder(GR_DEPTH + 1, d.frame_gr_out, d.frame_gr_out, SEG)
            - mf.Manifold.cylinder(GR_DEPTH + 1, d.frame_gr_in, d.frame_gr_in, SEG))
    return plate + lip, ring.translate((0, 0, -GR_DEPTH))


def _mold_keys(d: MoldDims, z_cut):
    mf = _M()
    out = []
    for k in range(4):
        a = math.radians(45.0 + 90.0 * k)
        s = mf.Manifold.sphere(d.key_r, 96).translate((d.key_at * math.cos(a), d.key_at * math.sin(a), 0.0))
        out.append(s.trim_by_plane((0, 0, 1), z_cut) if z_cut is not None else s)
    return mf.Manifold.batch_boolean(out, mf.OpType.Add)


def mold_parts(c: Coil, hires: bool = False, attempt: int = 0):
    """{'master_A', 'master_B', 'pour_frame'} (print pose, z >= 0).  STANDARD = unvented.

    A = plate + top half of the finished coil (solid bail) + 4 hemisphere key bumps; B = thicker plate + bottom half
    turned over (180° about X) + 4 sockets.  Both plates carry the tower-v3 seating: frame groove (0.25 mm/side),
    1.5 mm glue-bead channel, vertical outer lip.  The coil is solid and continuous: no holes or tunnels; the hole
    in the middle is filled by silicone over the plate (2-part mold split at the equator)."""
    mf = _M()
    d = mold_dims(c)
    solid = coil_mm(c, hires, solid_bail=True, attempt=attempt)
    top = solid.trim_by_plane((0, 0, 1), -OVERLAP)
    flip = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]], float)
    bot = solid.transform(flip).trim_by_plane((0, 0, 1), -OVERLAP)
    pa, ring = _mold_plate(d, d.plate_t_a)
    pb, _ = _mold_plate(d, d.plate_t_b)
    a = (pa + top + _mold_keys(d, -OVERLAP)) - ring
    b = (pb + bot) - _mold_keys(d, None) - ring
    ri, ro = d.frame_id / 2, d.frame_od / 2
    z0, h = -GR_DEPTH, d.frame_len
    frame = mf.Manifold.revolve(mf.CrossSection([[(ri + FRAME_CH, z0), (ro - FRAME_CH, z0), (ro, z0 + FRAME_CH),
                                                  (ro, z0 + h), (ri, z0 + h), (ri, z0 + FRAME_CH)]]), SEG)
    return {"master_A": on_bed(a), "master_B": on_bed(b), "pour_frame": on_bed(frame)}


# ---- dims / verification ---------------------------------------------------------------------------------------------

def coil_dims(c: Coil) -> dict:
    w, th = wall_mm(c)
    dims = dict(name=c.name, od=c.od, id=c.id, centerline=c.centerline, tube_d=2 * c.r, height=c.height,
                turns_per_direction=c.turns, total_grooves=2 * c.turns, groove_w=c.groove_w, groove_d=c.groove_d,
                sweep_deg=round(c.sweep_deg, 3), continuous_loops=loops(c), min_wall_mm=round(w, 3),
                min_wall_at_theta_deg=round(th, 1), wire=c.wire,
                cubit={k: halving_match(v) for k, v in dict(od=c.od, id=c.id, centerline=c.centerline,
                                                             tube_d=2 * c.r, height=c.height).items()})
    if c.bail:
        ha, hb = bail_stalk_half_diagonals(c)
        dims["bail"] = dict(hole_d=BAIL_HOLE_D, ring_od=2 * BAIL_OUTER_R, ring_t=BAIL_T, stalk_w=2 * ha,
                            stalk_h=2 * hb, overall_with_bail=c.od + BAIL_GAP + 2 * BAIL_OUTER_R)
    return dims


def check(tm, bed=BED) -> dict:
    import trimesh

    ext = tm.extents
    return dict(watertight=bool(tm.is_watertight), winding=bool(tm.is_winding_consistent),
                bodies=int(len(tm.split(only_watertight=False))), min_z=round(float(tm.bounds[0, 2]), 4),
                extents=[round(float(x), 2) for x in ext], volume_cm3=round(float(tm.volume) / 1000, 2),
                fits_bed=bool(sorted(ext[:2])[1] <= bed[0] and ext[2] <= bed[2]))
