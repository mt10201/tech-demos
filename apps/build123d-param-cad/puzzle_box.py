"""'Nine Gate' mechanical puzzle box (CapelDesigns digital STL) — build123d solids, mm.

Assembly frame: cube x,y,z in [0, S]; front = -y face, left = -x face, top = +z face. Dial axis at (S/2, S/2).

Solution (4 steps, main 130.9 mm box):
  1. Slide the LEFT panel up ~15 mm (dovetail track) until a hidden stop catches it. Its inner finger arm lifts clear of the
     dial's tooth, freeing the dial (and a slot opens at the bottom of the left face).
  2. Turn the dial to 3, press it down (4 mm), turn to 6. Two fixed pins in the dial well ride a hidden two-level maze on the
     dial drum; pressing at 1 or 2 drops into blind dead ends, turning back past 3 while down is blocked.
  3. Between 5 and 6 the face cam under the dial pulls the locking bar back out of a pocket in the front panel; the FRONT
     panel then slides sideways (to the right) and comes off.
  4. The DRAWER (gift compartment) slides out. Turning the dial on to 9 lets it lift off: the hollow drum is the secret pocket.

Parts: shell, left panel, front panel, dial, locking bar, drawer (6). No hardware. Every part prints flat, support-free.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

CUBIT = 523.6
FRACTIONS = {f"1/{2 ** k}": CUBIT / 2 ** k for k in range(1, 7)}
SQ2 = math.sqrt(2.0)
PIN_ANGLES = (30.0, 150.0)            # world angles of pin A (lower) and pin B (upper), deg
POINTER_DEG = -90.0                   # index pointer on the shell top: front
STEP_DEG = 40.0                       # 9 numbers
PSI_THROUGH = 80.0                    # reading 3
PSI_DECOYS = (0.0, 40.0)              # readings 1, 2: blind drops
PSI_D_END = 320.0                     # reading 9 (lift-off)
CAM_START, CAM_END = 160.0, 200.0     # 5 -> 6


def reading_to_psi(k: int) -> float:
    return (k - 1) * STEP_DEG


@dataclass(frozen=True)
class BoxParams:
    size: str = "main"
    S: float = 130.9                  # outer cube (1/4 cubit)
    dial_od: float = 65.45            # dial disc OD (1/8 cubit)
    wall: float = 6.0                 # top / bottom / back / right
    inner_wall: float = 4.0           # inner left wall behind the left panel
    panel_t: float = 6.0              # left + front panel thickness
    tongue_root: float = 3.5          # tongue width at its root (across the panel thickness)
    tongue_reach: float = 2.5         # how far the tongue reaches into its groove (45 deg flank)
    post_len: float = 8.0             # front-left corner post (holds the left panel's front tongue)
    slide_clr: float = 0.30           # per side, sliders
    dial_clr: float = 0.35            # per side, dial in its well
    proud: float = 6.0                # disc top above the cube top (dial up)
    disc_t: float = 3.0
    Rd: float = 20.0                  # dial drum radius
    travel: float = 4.0               # press-down
    pin_w: float = 3.0                # pin diamond diagonal (tangential and vertical)
    pin_root: float = 1.5
    groove_depth: float = 2.2         # maze groove depth into the drum
    band_gap: float = 1.2             # wall between the two pins' maze bands
    tooth_h: float = 4.0
    tooth_w: float = 5.0
    tooth_r: float = 3.5              # radial protrusion of the dial tooth
    finger_y: float = 8.0             # finger arm thickness (y)
    finger_into: float = 3.0          # finger height inside the boss window when closed
    finger_clr: float = 0.6           # finger tip to drum
    lift: float = 15.0                # left panel travel
    boss_wall: float = 2.5            # countersink flare wall
    Rb: float = 26.5                  # boss outer radius
    peg_d: float = 4.0
    peg_engage: float = 3.0
    r_lock: float = 14.5
    r_unl: float = 10.0
    bar_w: float = 18.0               # bar bottom width (dovetail, 45 deg sides)
    bar_t: float = 4.0
    shelf_under: float = 3.0
    pocket_depth: float = 3.0         # bar-tip pocket in the front panel
    drawer_wall: float = 2.4
    drawer_floor: float = 2.4
    drawer_inner_h: float = 65.45     # 1/8 cubit
    pocket_r: float = 6.5             # secret pocket in the drum (0 = none)
    pocket_h: float = 24.0
    numeral_h: float = 7.0
    numeral_stroke: float = 1.3
    numeral_raise: float = 0.8
    knurl_n: int = 27
    knurl_r: float = 1.0
    line_w: float = 1.0               # engraved panel lines / ticks
    line_d: float = 0.5
    line_inset: float = 9.0
    finger_notch_r: float = 9.0

    @property
    def cx(self):
        return self.S / 2

    @property
    def cy(self):
        return self.S / 2


SIZES: Dict[str, BoxParams] = {
    "main": BoxParams(),
    "mini": BoxParams(size="mini", S=65.45, dial_od=32.725, wall=3.6, inner_wall=2.0, panel_t=3.6, tongue_root=2.5,
                      tongue_reach=1.6, post_len=5.0, slide_clr=0.25, dial_clr=0.30, proud=3.5, disc_t=2.0, Rd=11.0,
                      travel=3.0, pin_w=1.8, pin_root=1.0, groove_depth=1.4, band_gap=0.9, tooth_h=2.5, tooth_w=3.0,
                      tooth_r=2.5, finger_y=4.8, finger_into=3.5, finger_clr=0.5, lift=8.0, boss_wall=1.8, Rb=15.8,
                      peg_d=2.0, peg_engage=2.0, r_lock=7.0, r_unl=3.9, bar_w=10.0, bar_t=2.5, shelf_under=1.6,
                      pocket_depth=1.8, drawer_wall=1.6, drawer_floor=1.6, drawer_inner_h=0.0, pocket_r=0.0,
                      numeral_h=3.6, numeral_stroke=0.8, numeral_raise=0.6, knurl_n=18, knurl_r=0.6, line_w=0.8,
                      line_d=0.4, line_inset=5.0, finger_notch_r=5.0),
}


@dataclass(frozen=True)
class Stack:
    R_disc: float
    z_top: float
    z_rim: float
    z_flare: float
    g_up: float
    r_cs_top: float
    Rt: float
    z_fb: float
    gh: float
    zA: float
    zB: float
    zbb: float
    zdb: float
    zdD: float
    bar_z0: float
    bar_z1: float
    shelf_z0: float
    shelf_z1: float
    peg_top: float
    cam_depth: float
    fz0: float
    fz1: float
    z_stop: float
    finger_tip_x: float
    drawer_x0: float
    drawer_x1: float
    drawer_y0: float
    drawer_y1: float
    drawer_top: float
    drawer_inner_h: float
    ly0: float
    ly1: float
    tooth_deg: float                   # dial-frame angle of the tooth (world angle at reading 1)
    key_deg: float                     # world angle of the tooth at reading 9 (lift-off keyway)
    peg_y_lock: float
    bar_tip_lock: float
    bar_rear: float
    shelf_x0: float


def stack(p: BoxParams) -> Stack:
    S, c = p.S, p.dial_clr
    R_disc = p.dial_od / 2
    z_top = S + p.proud
    z_rim = z_top - p.disc_t
    z_flare = z_rim - (R_disc - p.Rd)
    g_up = p.travel + c * SQ2 + 0.05
    r_cs_top = R_disc - (z_rim - g_up - S)
    Rt = p.Rd + c
    z_fb = S - (r_cs_top - Rt)
    gh = p.pin_w + 2 * c
    zB = min(z_flare - 0.8 - p.groove_depth - gh / 2 - p.travel, z_fb - 0.5 - p.pin_w / 2)
    zA = zB - (p.travel + gh + p.groove_depth + p.band_gap)
    zbb = zA - p.pin_w / 2 - p.pin_root
    zdb = zbb - 0.5 - p.tooth_h
    zdD = zdb - p.travel
    bar_z1 = zdD - (0.8 if p.size == "main" else 0.6)
    bar_z0 = bar_z1 - p.bar_t
    shelf_z1 = bar_z1 + p.slide_clr
    shelf_z0 = bar_z0 - p.slide_clr - p.shelf_under
    peg_top = zdb + p.peg_engage
    cam_depth = peg_top + 0.5 - zdD
    fz0 = zdb - 0.4
    fz1 = zbb + p.finger_into
    z_stop = fz1 + p.lift + p.slide_clr
    finger_tip_x = p.cx - p.Rd - p.finger_clr
    drawer_x0 = p.panel_t + p.slide_clr + p.inner_wall + p.slide_clr
    drawer_x1 = S - p.wall - p.slide_clr
    drawer_y0 = p.panel_t + p.slide_clr
    drawer_y1 = S - p.wall - p.slide_clr
    room = shelf_z0 - 0.85 - (p.wall + p.drawer_floor)
    inner_h = p.drawer_inner_h if p.drawer_inner_h > 0 else math.floor(room * 10) / 10
    drawer_top = p.wall + p.drawer_floor + inner_h
    ly0 = p.panel_t + p.slide_clr + p.post_len + p.slide_clr
    ly1 = S - p.wall - p.slide_clr
    r_mid = p.Rd + p.tooth_r / 2
    delta = math.degrees((p.finger_y / 2 + p.slide_clr) / r_mid + (p.tooth_w / 2) / r_mid + 0.8 / r_mid)
    delta = math.ceil(delta)
    tooth_deg = 180.0 - delta
    key_deg = (tooth_deg + PSI_D_END) % 360
    peg_y_lock = p.cy - p.r_lock
    bar_tip_lock = p.panel_t - p.pocket_depth + p.slide_clr
    bar_rear = p.cy - p.r_unl + p.peg_d / 2 + 4.0
    shelf_x0 = max(finger_tip_x + 2.0, p.cx - p.bar_w / 2 - p.slide_clr - (4.7 if p.size == "main" else 2.5))
    return Stack(R_disc, z_top, z_rim, z_flare, g_up, r_cs_top, Rt, z_fb, gh, zA, zB, zbb, zdb, zdD, bar_z0, bar_z1,
                 shelf_z0, shelf_z1, peg_top, cam_depth, fz0, fz1, z_stop, finger_tip_x, drawer_x0, drawer_x1, drawer_y0,
                 drawer_y1, drawer_top, inner_h, ly0, ly1, tooth_deg, key_deg, peg_y_lock, bar_tip_lock, bar_rear, shelf_x0)


def cam_r(p: BoxParams, psi) -> np.ndarray:
    """Face-cam radius at dial angle psi (deg): locked until 5, eased retract 5 -> 6, unlocked to 9."""
    psi = np.asarray(psi, float)
    t = np.clip((psi - CAM_START) / (CAM_END - CAM_START), 0, 1)
    e = 0.5 - 0.5 * np.cos(np.pi * t)
    return p.r_lock + (p.r_unl - p.r_lock) * e


def bar_offset(p: BoxParams, psi) -> float:
    """Bar retraction (+y) from the locked pose for dial angle psi."""
    return float(p.r_lock - cam_r(p, psi))


def design_checks(p: BoxParams) -> Dict[str, object]:
    """Geometric sanity checks on the stack (feature sizes, clearances, bed fit). ok=False lists failures."""
    st = stack(p)
    f: List[str] = []
    mf = 0.8
    def need(cond, msg):
        if not cond:
            f.append(msg)
    need(p.wall >= 1.6 and p.inner_wall >= 1.6, "walls >= 1.6")
    need(p.tongue_root - p.tongue_reach >= mf, "tongue tip >= 0.8")
    need(p.panel_t - p.tongue_root >= 1.0, "panel skin >= 1.0")
    need(p.wall - (p.tongue_reach + p.slide_clr) >= 1.6, "plate left over the front-panel groove >= 1.6")
    need(p.post_len - (p.tongue_reach + p.slide_clr) >= 1.6, "post behind groove >= 1.6")
    need(p.slide_clr >= 0.25 and p.dial_clr >= 0.25, "clearance >= 0.25")
    need(p.band_gap >= mf, "maze band wall")
    cam_outer = p.r_lock + p.peg_d / 2 + p.slide_clr
    need((p.Rd - p.groove_depth) - cam_outer >= mf, f"cam groove to maze floor wall {(p.Rd - p.groove_depth) - cam_outer:.2f}")
    if p.pocket_r > 0:
        need(p.r_unl - p.peg_d / 2 - p.slide_clr - p.pocket_r >= mf, "pocket wall")
    need(p.r_unl - p.peg_d / 2 - p.slide_clr >= 1.0, "cam groove inner radius")
    need(p.Rb - (p.Rd + p.tooth_r + 0.5) >= 1.6, "keyway wall in the boss")
    need(st.z_stop <= p.S - p.wall - 0.8, "finger stop below top plate")
    need(st.fz1 + p.lift <= st.z_flare - p.travel - 0.4, "raised finger clear of the pressed dial flare")
    need(st.fz0 + p.lift >= st.zdb + p.tooth_h + 0.3, "raised finger clears the tooth")
    need(st.drawer_top + 0.3 + 0.5 <= st.shelf_z0, "drawer below the shelf")
    need(st.zA - st.gh / 2 > st.zdb + p.tooth_h, "maze above the tooth")
    need(st.shelf_x0 >= st.finger_tip_x + 1.0, "shelf clear of finger")
    need(p.panel_t - p.pocket_depth >= 1.6 - 1e-9, "front panel skin behind the bar pocket >= 1.6")
    stroke = p.r_lock - p.r_unl
    need(stroke >= p.pocket_depth + 0.6, f"bar stroke {stroke:.2f} clears pocket")
    need(p.S <= 225 and p.S + p.proud <= 245, "bed fit")
    return dict(ok=not f, failures=f)


def cubit_map(p: BoxParams) -> Dict[str, str]:
    st = stack(p)
    dims = {"outer cube": p.S, "dial OD": p.dial_od, "drawer inner height": st.drawer_inner_h}
    out = {}
    for k, v in dims.items():
        for name, fv in FRACTIONS.items():
            if abs(v - fv) < 1e-6:
                out[k] = f"{fv:g} mm = {name} royal cubit"
    return out


# =========================================================================================== build123d helpers
def _b():
    import build123d as b
    return b


def box(x0, x1, y0, y1, z0, z1):
    b = _b()
    return b.Pos(x0, y0, z0) * b.Box(x1 - x0, y1 - y0, z1 - z0, align=(b.Align.MIN, b.Align.MIN, b.Align.MIN))


def cyl(cx, cy, r, z0, z1):
    b = _b()
    return b.Pos(cx, cy, z0) * b.Cylinder(r, z1 - z0, align=(b.Align.CENTER, b.Align.CENTER, b.Align.MIN))


def cone(cx, cy, r0, r1, z0, z1):
    b = _b()
    return b.Pos(cx, cy, z0) * b.Cone(r0, r1, z1 - z0, align=(b.Align.CENTER, b.Align.CENTER, b.Align.MIN))


def face_from_shapely(poly, z=0.0):
    b = _b()
    def wire(coords):
        pts = [b.Vector(float(x), float(y), z) for x, y in list(coords)[:-1]]
        return b.Wire.make_polygon(pts, close=True)
    return b.Face(wire(poly.exterior.coords), [wire(i.coords) for i in poly.interiors])


def extrude_shapely(geom, z0, z1):
    """Extrude a shapely (Multi)Polygon from z0 to z1."""
    b = _b()
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    out = None
    for g in polys:
        s = b.extrude(face_from_shapely(g, z0), amount=z1 - z0, dir=(0, 0, 1))
        out = s if out is None else out + s
    return out


def prism_xy(pts, z0, z1):
    from shapely.geometry import Polygon
    return extrude_shapely(Polygon(pts), z0, z1)


def prism_along(pts2, axis, a0, a1):
    """Extrude a 2D profile along a world axis. axis='x': pts are (y,z); axis='y': pts are (x,z); axis='z': (x,y)."""
    b = _b()
    if axis == "z":
        return prism_xy(pts2, a0, a1)
    if axis == "x":
        pts = [b.Vector(a0, u, v) for u, v in pts2]
        f = b.Face(b.Wire.make_polygon(pts, close=True))
        return b.extrude(f, amount=a1 - a0, dir=(1, 0, 0))
    pts = [b.Vector(u, a0, v) for u, v in pts2]
    f = b.Face(b.Wire.make_polygon(pts, close=True))
    return b.extrude(f, amount=a1 - a0, dir=(0, 1, 0))


def revolve_profile(rz_pts, a0_deg, a1_deg, cx=0.0, cy=0.0):
    """Revolve an (r, z) polygon about the vertical axis through (cx, cy) from a0 to a1 (deg, CCW)."""
    b = _b()
    pts = [b.Vector(r, 0, z) for r, z in rz_pts]
    f = b.Face(b.Wire.make_polygon(pts, close=True))
    s = b.revolve(f, b.Axis.Z, revolution_arc=a1_deg - a0_deg)
    return b.Pos(cx, cy, 0) * (b.Rot(0, 0, a0_deg) * s)


def rot_z_about(shape, deg, cx, cy):
    b = _b()
    return b.Pos(cx, cy, 0) * (b.Rot(0, 0, deg) * (b.Pos(-cx, -cy, 0) * shape))


def union_all(shapes):
    out = None
    for s in shapes:
        out = s if out is None else out + s
    return out


def _single_solid(shape):
    b = _b()
    sols = shape.solids()
    if len(sols) == 1:
        return sols[0]
    sols = sorted(sols, key=lambda s: s.volume, reverse=True)
    return sols[0] if sols[1].volume < 1e-3 else b.Compound(sols)


# =========================================================================================== tongues / grooves
def left_tongue_profile(p: BoxParams, back: bool):
    """(x, y) polygon of the left panel's tongue (back: into the back wall; else into the corner post)."""
    st = stack(p)
    xr = p.panel_t - p.tongue_root
    if back:
        y = st.ly1
        return [(xr, y), (p.panel_t, y), (p.panel_t, y + p.tongue_reach), (xr + p.tongue_reach, y + p.tongue_reach)]
    y = st.ly0
    return [(xr, y), (xr + p.tongue_reach, y - p.tongue_reach), (p.panel_t, y - p.tongue_reach), (p.panel_t, y)]


def front_tongue_profile(p: BoxParams, top: bool):
    """(y, z) polygon of the front panel's top / bottom tongue (inner side, 45 deg outer flank)."""
    yr = p.panel_t - p.tongue_root
    if top:
        z = p.S - p.wall - p.slide_clr
        return [(yr, z), (p.panel_t, z), (p.panel_t, z + p.tongue_reach), (yr + p.tongue_reach, z + p.tongue_reach)]
    z = p.wall + p.slide_clr
    return [(yr, z), (yr + p.tongue_reach, z - p.tongue_reach), (p.panel_t, z - p.tongue_reach), (p.panel_t, z)]


def _grown(pts, d):
    from shapely.geometry import Polygon
    return list(Polygon(pts).buffer(d, join_style=2, mitre_limit=3.0).exterior.coords)[:-1]


FRONT_TONGUE_X0 = {"main": 12.0, "mini": 7.0}


# =========================================================================================== parts
def build_shell(p: BoxParams):
    b = _b()
    st = stack(p)
    S, w, c = p.S, p.wall, p.slide_clr
    cx, cy = p.cx, p.cy
    parts = [
        box(0, S, 0, S, S - w, S),                                    # top
        box(0, S, 0, S, 0, w),                                        # bottom
        box(0, S, S - w, S, 0, S),                                    # back
        box(S - w, S, p.panel_t + c, S, 0, S),                        # right
        box(p.panel_t + c, p.panel_t + c + p.inner_wall, p.panel_t + c, S - w, 0, S),   # inner left wall
        box(0, p.panel_t + c, p.panel_t + c, st.ly0 - c, 0, S),       # front-left post
        box(st.shelf_x0, S - w, p.panel_t + 0.6, S - w, st.shelf_z0, st.shelf_z1),     # bar shelf
    ]
    # dial boss: cylinder + teardrop toward +y (print-down side) + 45 deg flare under the countersink
    from shapely.geometry import Point, Polygon
    Rb = p.Rb
    td = Point(cx, cy).buffer(Rb, quad_segs=48).union(Polygon([(cx + Rb * math.cos(math.radians(45)), cy + Rb * math.sin(math.radians(45))),
                                                              (cx, cy + Rb * SQ2),
                                                              (cx - Rb * math.cos(math.radians(45)), cy + Rb * math.sin(math.radians(45))), (cx, cy)]))
    z_boss_top = S - w + 0.5
    parts.append(extrude_shapely(td, st.zbb, z_boss_top))
    r_fl_top = st.r_cs_top - (S - z_boss_top) + p.boss_wall
    z_f0 = z_boss_top - (r_fl_top - Rb)
    parts.append(cone(cx, cy, Rb, r_fl_top, z_f0, z_boss_top))
    shell = union_all(parts)

    cuts = []
    cuts.append(box(-1, S + 1, -1, p.panel_t + c, w, S - w))                       # front panel bay
    cuts.append(box(-1, p.panel_t + c, st.ly0 - c, st.ly1 + c, -1, S + 1))         # left panel bay
    for back in (True, False):                                                   # left panel tongue grooves
        cuts.append(prism_xy(_grown(left_tongue_profile(p, back), c), -1, S + 1))
    x0 = FRONT_TONGUE_X0[p.size] - c
    for top in (True, False):                                                    # front panel tongue grooves
        cuts.append(prism_along(_grown(front_tongue_profile(p, top), c), "x", x0, S + 1))
    # dial well: bore + countersink cone + truncated teardrop (toward -y) + lift-off keyway + finger window
    cuts.append(cyl(cx, cy, st.Rt, st.zbb - 1, st.z_fb + 0.01))
    h_cs = (S + 1) - st.z_fb
    cuts.append(cone(cx, cy, st.Rt, st.Rt + h_cs, st.z_fb, S + 1))
    r_cut = Rb - 1.6
    tip = st.Rt * SQ2
    hw = tip - r_cut
    a = math.radians(45)
    tdb = Polygon([(cx + st.Rt * math.cos(a), cy - st.Rt * math.sin(a)), (cx + hw, cy - r_cut), (cx - hw, cy - r_cut),
                   (cx - st.Rt * math.cos(a), cy - st.Rt * math.sin(a)), (cx, cy)])
    cuts.append(extrude_shapely(tdb, st.zbb - 1, st.z_fb + 0.01))
    kd = math.radians(st.key_deg)
    r_key = p.Rd + p.tooth_r + 0.5
    kw = p.tooth_w / 2 + 0.5
    z_key_top = S - (st.r_cs_top - r_key) + 0.5
    ux, uy = math.cos(kd), math.sin(kd)
    vx, vy = -uy, ux
    kp = [(cx + ux * (st.Rt - 1) + vx * s * kw, cy + uy * (st.Rt - 1) + vy * s * kw) for s in (-1, 1)]
    kp += [(cx + ux * r_key + vx * s * kw, cy + uy * r_key + vy * s * kw) for s in (1, -1)]
    cuts.append(prism_xy(kp, st.zbb - 1, z_key_top))
    fy0, fy1 = cy - p.finger_y / 2 - c, cy + p.finger_y / 2 + c
    cuts.append(box(cx - r_fl_top - 3, cx - st.Rt + 0.5, fy0, fy1, st.zbb - 1, st.z_stop))          # boss window
    cuts.append(box(p.panel_t - 0.5, p.panel_t + c + p.inner_wall + 0.5, fy0, fy1, -1, st.z_stop))   # inner-wall slot
    cuts.append(box(p.panel_t - 0.5, st.finger_tip_x + c, fy0, fy1, -1, w + 1))                     # bottom notch
    # engraved: 9 index ticks + pointer round the dial; panel lines on right & back faces
    cuts += _top_ticks(p)
    cuts += _face_lines(p, "right") + _face_lines(p, "back")
    shell = shell - union_all(cuts)
    # pins (diamond prisms) in the bore
    for ang, z in zip(PIN_ANGLES, (st.zA, st.zB)):
        shell = shell + _pin(p, ang, z)
    return _single_solid(shell)


def _pin(p: BoxParams, ang, z):
    b = _b()
    st = stack(p)
    r_tip = p.Rd - p.groove_depth + 0.3
    h = p.pin_w / 2
    pts = [b.Vector(r_tip, 0, h), b.Vector(r_tip, h, 0), b.Vector(r_tip, 0, -h), b.Vector(r_tip, -h, 0)]
    f = b.Face(b.Wire.make_polygon(pts, close=True))
    s = b.extrude(f, amount=st.Rt + 1.0 - r_tip, dir=(1, 0, 0))
    return b.Pos(p.cx, p.cy, z) * (b.Rot(0, 0, ang) * s)


def _top_ticks(p: BoxParams):
    st = stack(p)
    S = p.S
    out = []
    r0 = st.r_cs_top + 1.5 * (p.S / 130.9) + 0.5
    for k in range(9):
        a = math.radians(POINTER_DEG + k * STEP_DEG)
        ux, uy, vx, vy = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
        if k == 0:     # pointer: a small triangle
            L, W = 6.0 * S / 130.9, 4.0 * S / 130.9
            pts = [(p.cx + ux * r0, p.cy + uy * r0), (p.cx + ux * (r0 + L) + vx * W / 2, p.cy + uy * (r0 + L) + vy * W / 2),
                   (p.cx + ux * (r0 + L) - vx * W / 2, p.cy + uy * (r0 + L) - vy * W / 2)]
        else:
            L, W = 4.0 * S / 130.9, p.line_w
            pts = [(p.cx + ux * r + vx * s * W / 2, p.cy + uy * r + vy * s * W / 2) for r, s in ((r0, -1), (r0, 1), (r0 + L, 1), (r0 + L, -1))]
        out.append(prism_xy(pts, S - p.line_d, S + 1))
    return out


def _frame_ring(u0, u1, v0, v1, inset, lw):
    from shapely.geometry import box as sbox
    o = sbox(u0 + inset, v0 + inset, u1 - inset, v1 - inset)
    return o.difference(o.buffer(-lw, join_style=2))


def _face_lines(p: BoxParams, face):
    """Recessed rectangular panel line on a shell face ('right' or 'back')."""
    return [_map_uvw(_frame_ring(0, p.S, 0, p.S, p.line_inset, p.line_w), p.line_d, face, p)]


def _map_uvw(ring, d, face, p: BoxParams):
    """Build the engraving solid directly in world coordinates."""
    b = _b()
    S = p.S
    polys = list(ring.geoms) if hasattr(ring, "geoms") else [ring]
    out = None
    for g in polys:
        def wire(coords):
            if face == "right":
                pts = [b.Vector(S - d, float(u), float(v)) for u, v in list(coords)[:-1]]
            else:
                pts = [b.Vector(float(u), S - d, float(v)) for u, v in list(coords)[:-1]]
            return b.Wire.make_polygon(pts, close=True)
        f = b.Face(wire(g.exterior.coords), [wire(i.coords) for i in g.interiors])
        s = b.extrude(f, amount=d + 1, dir=(1, 0, 0) if face == "right" else (0, 1, 0))
        out = s if out is None else out + s
    return out


def build_left_panel(p: BoxParams):
    """Closed pose. Outer skin x in [0, panel_t] + 45-deg tongues + finger arm + leg (rests on the drawer rim)."""
    b = _b()
    st = stack(p)
    S, c = p.S, p.slide_clr
    body = box(0, p.panel_t, st.ly0, st.ly1, 0, S)
    body = body + prism_xy(left_tongue_profile(p, True), 0, S) + prism_xy(left_tongue_profile(p, False), 0, S)
    fy0, fy1 = p.cy - p.finger_y / 2, p.cy + p.finger_y / 2
    arm = box(p.panel_t - 0.5, st.finger_tip_x, fy0, fy1, st.fz0, st.fz1)
    leg = box(p.panel_t - 0.5, st.drawer_x0 + 0.75 * p.drawer_wall, fy0, fy1, st.drawer_top + c, st.fz0 + 0.5)
    part = body + arm + leg
    # engraved panel line on the outer face (x = 0)
    ring = _frame_ring(st.ly0, st.ly1, 0, S, p.line_inset * 0.75, p.line_w)
    polys = list(ring.geoms) if hasattr(ring, "geoms") else [ring]
    for gg in polys:
        def wire(coords):
            return b.Wire.make_polygon([b.Vector(-1, float(u), float(v)) for u, v in list(coords)[:-1]], close=True)
        f = b.Face(wire(gg.exterior.coords), [wire(i.coords) for i in gg.interiors])
        part = part - b.extrude(f, amount=1 + p.line_d, dir=(1, 0, 0))
    return _single_solid(part)


def build_front_panel(p: BoxParams):
    b = _b()
    st = stack(p)
    S, w, c = p.S, p.wall, p.slide_clr
    body = box(0, S, 0, p.panel_t, w + c, S - w - c)
    x0 = FRONT_TONGUE_X0[p.size]
    for top in (True, False):
        body = body + prism_along(front_tongue_profile(p, top), "x", x0, S)
    # bar-tip pocket in the inner face
    hw = p.bar_w / 2 + c
    body = body - box(p.cx - hw, p.cx + hw, p.panel_t - p.pocket_depth, p.panel_t + 1, st.bar_z0 - c, st.bar_z1 + c)
    ring = _frame_ring(0, S, w, S - w, p.line_inset * 0.75, p.line_w)
    polys = list(ring.geoms) if hasattr(ring, "geoms") else [ring]
    for gg in polys:
        def wire(coords):
            return b.Wire.make_polygon([b.Vector(float(u), -1, float(v)) for u, v in list(coords)[:-1]], close=True)
        f = b.Face(wire(gg.exterior.coords), [wire(i.coords) for i in gg.interiors])
        body = body - b.extrude(f, amount=1 + p.line_d, dir=(0, 1, 0))
    return _single_solid(body)


def maze_segments(p: BoxParams):
    """Groove segments in the DIAL frame: (kind, pin, a_lo, a_hi, z_lo, z_hi). Angles deg, z = pin-centre heights (dial up)."""
    st = stack(p)
    segs = []
    for pin, (alpha, zP) in enumerate(zip(PIN_ANGLES, (st.zA, st.zB))):
        zD = zP + p.travel
        segs.append(("U", pin, alpha - PSI_THROUGH, alpha, zP, zP))
        segs.append(("through", pin, alpha - PSI_THROUGH, alpha - PSI_THROUGH, zP, zD))
        segs.append(("D", pin, alpha - PSI_D_END, alpha - PSI_THROUGH, zD, zD))
        for d in PSI_DECOYS:
            segs.append(("decoy", pin, alpha - d, alpha - d, zP, zD))
        segs.append(("exit", pin, alpha - PSI_D_END, alpha - PSI_D_END, st.zdb - 2.0, zD))
    return segs


def build_dial(p: BoxParams, numerals: bool = True):
    b = _b()
    st = stack(p)
    Rd = p.Rd
    drum = cyl(0, 0, Rd, st.zdb, st.z_flare + 0.01)
    flare = cone(0, 0, Rd, st.R_disc, st.z_flare, st.z_rim + 0.01)
    disc = cyl(0, 0, st.R_disc, st.z_rim, st.z_top)
    td = math.radians(st.tooth_deg)
    ux, uy, vx, vy = math.cos(td), math.sin(td), -math.sin(td), math.cos(td)
    tw = p.tooth_w / 2
    tp = [(ux * (Rd - 0.6) + vx * s * tw, uy * (Rd - 0.6) + vy * s * tw) for s in (-1, 1)]
    tp += [(ux * (Rd + p.tooth_r) + vx * s * tw, uy * (Rd + p.tooth_r) + vy * s * tw) for s in (1, -1)]
    tooth = prism_xy(tp, st.zdb, st.zdb + p.tooth_h)
    dial = drum + flare + disc + tooth
    if numerals:
        dial = dial + extrude_shapely(dial_numerals_2d(p), st.z_top - 0.01, st.z_top + p.numeral_raise)
    cuts = []
    # knurl scallops on the disc rim (multiples of 9)
    for k in range(p.knurl_n):
        a = 2 * math.pi * (k + 0.5) / p.knurl_n
        cuts.append(cyl(st.R_disc * math.cos(a), st.R_disc * math.sin(a), p.knurl_r, st.z_rim - 0.01, st.z_top + 1))
    # maze grooves
    r_f = Rd - p.groove_depth
    r_o = Rd + 0.6
    hw = math.degrees((p.pin_w / 2 + p.dial_clr) / r_f)
    for kind, pin, a_lo, a_hi, z_lo, z_hi in maze_segments(p):
        z0, z1 = z_lo - st.gh / 2, z_hi + st.gh / 2
        prof = [(r_f, z0), (r_o, z0), (r_o, z1 + (r_o - r_f)), (r_f, z1)]
        cuts.append(revolve_profile(prof, a_lo - hw, a_hi + hw))
    # face-cam groove (spiral) in the drum bottom
    cuts.append(extrude_shapely(cam_groove_2d(p), st.zdb - 1, st.zdb + st.cam_depth))
    if p.pocket_r > 0:
        z1 = st.zdb + p.pocket_h
        cuts.append(cyl(0, 0, p.pocket_r, st.zdb - 1, z1 + 0.01))
        cuts.append(cone(0, 0, p.pocket_r, 0.3, z1, z1 + p.pocket_r - 0.3))
    dial = dial - union_all(cuts)
    return _single_solid(dial)


def cam_groove_2d(p: BoxParams):
    from shapely.geometry import LineString
    psi = np.arange(-4.0, PSI_D_END + 4.01, 1.0)
    r = cam_r(p, psi)
    phi = np.radians(POINTER_DEG - psi)
    line = LineString(np.c_[r * np.cos(phi), r * np.sin(phi)])
    return line.buffer(p.peg_d / 2 + p.slide_clr, quad_segs=12).simplify(0.01)


def dial_numerals_2d(p: BoxParams):
    """Raised numerals 1-9 on the disc top, dial frame: number k at angle POINTER - (k-1)*40, upright from outside."""
    from shapely import affinity
    from shapely.ops import unary_union
    from fib_cone_jig import glyph_poly
    st = stack(p)
    rn = st.R_disc - p.knurl_r - 0.9 - p.numeral_h / 2
    out = []
    for k in range(1, 10):
        a = math.radians(POINTER_DEG - (k - 1) * STEP_DEG)
        g = glyph_poly(k, p.numeral_h, p.numeral_stroke)
        q = affinity.affine_transform(g, [-math.sin(a), -math.cos(a), math.cos(a), -math.sin(a), rn * math.cos(a), rn * math.sin(a)])
        out.append(q)
    return unary_union(out)


def bar_profile(p: BoxParams):
    """(x, z) trapezoid: wide bottom, 45-deg sides (dovetail in the shelf)."""
    st = stack(p)
    hb = p.bar_w / 2
    ht = hb - p.bar_t
    return [(p.cx - hb, st.bar_z0), (p.cx + hb, st.bar_z0), (p.cx + ht, st.bar_z1), (p.cx - ht, st.bar_z1)]


def build_bar(p: BoxParams):
    """Locked pose."""
    st = stack(p)
    body = prism_along(bar_profile(p), "y", st.bar_tip_lock, st.bar_rear - (p.r_lock - p.r_unl))
    peg = cyl(p.cx, st.peg_y_lock, p.peg_d / 2, st.bar_z1 - 0.01, st.peg_top)
    return _single_solid(body + peg)


def build_shelf_groove(p: BoxParams):
    st = stack(p)
    return prism_along(_grown(bar_profile(p), p.slide_clr), "y", p.panel_t, p.S - p.wall + 0.01)


def build_drawer(p: BoxParams):
    b = _b()
    st = stack(p)
    x0, x1, y0, y1 = st.drawer_x0, st.drawer_x1, st.drawer_y0, st.drawer_y1
    z0, z1 = p.wall, st.drawer_top
    dw, df = p.drawer_wall, p.drawer_floor
    d = box(x0, x1, y0, y1, z0, z1) - box(x0 + dw, x1 - dw, y0 + dw, y1 - dw, z0 + df, z1 + 1)
    # finger notch on the front wall top edge (half round)
    r = p.finger_notch_r
    xm = (x0 + x1) / 2
    from shapely.geometry import Point
    notch = Point(xm, z1).buffer(r, quad_segs=24)
    pts = list(notch.exterior.coords)[:-1]
    d = d - prism_along(pts, "y", y0 - 1, y0 + dw + 1)
    return _single_solid(d)


def build_parts(p: BoxParams) -> Dict[str, object]:
    """All six parts in the closed assembly pose (dial at 1, up)."""
    shell = build_shell(p)
    shell = _single_solid(shell - build_shelf_groove(p))
    b = _b()
    dial = b.Pos(p.cx, p.cy, 0) * build_dial(p)
    return dict(shell=shell, left_panel=build_left_panel(p), front_panel=build_front_panel(p), dial=dial,
                bar=build_bar(p), drawer=build_drawer(p))


PART_ORDER = ("shell", "left_panel", "front_panel", "dial", "bar", "drawer")
PART_LABEL = {"shell": "Shell", "left_panel": "Left panel", "front_panel": "Front panel", "dial": "Dial",
              "bar": "Locking bar", "drawer": "Drawer"}
PRINT_NOTE = {
    "shell": "back face down (front opening up); every plate stands vertical, no bridges over 8 mm",
    "left_panel": "outer face down; finger arm stands up",
    "front_panel": "outer face down; bar pocket faces up",
    "dial": "drum bottom down, numerals up (45-deg flare under the disc)",
    "bar": "wide face down, peg up",
    "drawer": "floor down, open top up",
}


# =========================================================================================== poses / print transforms
def _rz(deg, cx, cy):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [cx - c * cx + s * cy, cy - s * cx - c * cy]
    return T


def _tr(x=0.0, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


@dataclass(frozen=True)
class State:
    left_lift: float = 0.0       # left panel up (mm)
    psi: float = 0.0             # dial angle (deg; reading k -> (k-1)*40)
    down: float = 0.0            # dial press (mm, 0..travel)
    dial_lift: float = 0.0       # extra lift (lift-off)
    bar_dy: float | None = None  # None = follow the cam
    front_dx: float = 0.0        # front panel slide (+x)
    drawer_dy: float = 0.0       # drawer pull (-y positive)
    left_dx: float = 0.0         # left panel pulled outward (-x positive) - must be blocked
    front_dy: float = 0.0        # front panel pulled outward (-y positive) - must be blocked
    bar_dz: float = 0.0          # bar lifted - must be blocked


def pose(p: BoxParams, part: str, s: State) -> np.ndarray:
    if part == "shell":
        return np.eye(4)
    if part == "left_panel":
        return _tr(x=-s.left_dx, z=s.left_lift)
    if part == "front_panel":
        return _tr(x=s.front_dx, y=-s.front_dy)
    if part == "dial":
        return _tr(z=-s.down + s.dial_lift) @ _rz(s.psi, p.cx, p.cy)
    if part == "bar":
        dy = bar_offset(p, s.psi) if s.bar_dy is None else s.bar_dy
        return _tr(y=dy, z=s.bar_dz)
    if part == "drawer":
        return _tr(y=-s.drawer_dy)
    raise KeyError(part)


def print_transform(p: BoxParams, part: str) -> np.ndarray:
    """Assembly -> print orientation (before dropping to z = 0 and centring on the bed)."""
    if part == "shell":          # back face (y = S) down: z' = S - y, y' = z
        R = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, p.S], [0, 0, 0, 1]], float)
    elif part == "left_panel":   # outer face (x = 0) down: z' = x
        R = np.array([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], float)
    elif part == "front_panel":  # outer face (y = 0) down: z' = y
        R = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    else:
        R = np.eye(4)
    return R


# =========================================================================================== meshes
def to_trimesh(shape, tol=0.03, ang=0.15):
    import trimesh
    v, f = shape.tessellate(tol, ang)
    m = trimesh.Trimesh(np.array([[q.X, q.Y, q.Z] for q in v]), np.array(f), process=True)
    m.merge_vertices()
    trimesh.repair.fix_normals(m)
    return m


def print_mesh(p: BoxParams, part: str, m):
    """Mesh in print orientation, on z = 0, centred on the bed origin."""
    mm = m.copy()
    mm.apply_transform(print_transform(p, part))
    lo, hi = mm.bounds
    mm.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return mm


def mesh_checks(m, bed=(225.0, 225.0, 245.0)) -> Dict[str, object]:
    ext = np.ptp(m.bounds, axis=0)
    bodies = len(m.split(only_watertight=False))
    return dict(watertight=bool(m.is_watertight), bodies=int(bodies), volume_cm3=round(float(m.volume) / 1000, 2),
                extents_mm=[round(float(e), 2) for e in ext], z_min=round(float(m.bounds[0][2]), 4),
                fits_bed=bool(ext[0] <= bed[0] and ext[1] <= bed[1] and ext[2] <= bed[2]),
                ok=bool(m.is_watertight and bodies == 1 and abs(m.bounds[0][2]) < 1e-6 and ext[0] <= bed[0] and ext[1] <= bed[1] and ext[2] <= bed[2]))


def overhang_report(m, limit_deg=45.0, bed_tol=0.25) -> Dict[str, float]:
    """Down-facing area steeper than limit (not on the bed) and the widest flat down-facing patch (a bridge),
    width estimated as 2*area/perimeter per connected patch (exact for long strips)."""
    n = m.face_normals
    cz = m.triangles_center[:, 2]
    thr = -math.cos(math.radians(limit_deg)) - 1e-3
    sel = (n[:, 2] < thr) & (cz > bed_tol)
    area = float(m.area_faces[sel].sum())
    widths = []
    idx = np.where(sel)[0]
    if len(idx):
        import trimesh
        keep = np.zeros(len(m.faces), bool)
        keep[idx] = True
        adj = m.face_adjacency
        adj = adj[keep[adj[:, 0]] & keep[adj[:, 1]]]
        comps = trimesh.graph.connected_components(adj, nodes=idx, min_len=1)
        for cf in comps:
            cf = np.asarray(cf)
            e = np.sort(m.faces[cf][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
            u, cnt = np.unique(e, axis=0, return_counts=True)
            bnd = u[cnt == 1]
            per = float(np.linalg.norm(m.vertices[bnd[:, 0]] - m.vertices[bnd[:, 1]], axis=1).sum())
            if per > 0:
                widths.append(2 * float(m.area_faces[cf].sum()) / per)
    return dict(steep_down_area_mm2=round(area, 1), widest_bridge_mm=round(max(widths), 2) if widths else 0.0)


def params_dict(p: BoxParams):
    return asdict(p)


def report(p: BoxParams) -> Dict[str, object]:
    st = stack(p)
    return dict(
        size=p.size, outer_cube_mm=p.S, dial_od_mm=p.dial_od, dial_proud_up_mm=p.proud, dial_press_mm=p.travel,
        left_panel_lift_mm=p.lift, drum_dia_mm=2 * p.Rd, drawer_inner_mm=[round(st.drawer_x1 - st.drawer_x0 - 2 * p.drawer_wall, 2),
                                                                           round(st.drawer_y1 - st.drawer_y0 - 2 * p.drawer_wall, 2),
                                                                           round(st.drawer_inner_h, 4)],
        secret_pocket_mm=(dict(dia=2 * p.pocket_r, depth=round(p.pocket_h + p.pocket_r, 1)) if p.pocket_r > 0 else None),
        bar_stroke_mm=round(p.r_lock - p.r_unl, 2), bar_engagement_mm=round(p.pocket_depth - p.slide_clr, 2),
        clearances_mm=dict(sliders_per_side=p.slide_clr, dial_per_side=p.dial_clr, pins_radial=0.3, finger_to_drum=p.finger_clr),
        tooth_angle_deg=st.tooth_deg, cubit=cubit_map(p), checks=design_checks(p))


# =========================================================================================== mechanism simulation
FREE_TOL = 0.05     # mm^3: overlap below this = touching / tessellation noise
BLOCK_TOL = 1.0     # mm^3: overlap above this = a real collision


class Sim:
    """Rigid-body interference checker: every part as a manifold in the assembly frame, posed per State."""

    def __init__(self, p: BoxParams, meshes: Dict[str, object]):
        import manifold3d as mf
        self.p = p
        self.mf = {}
        for k, m in meshes.items():
            self.mf[k] = mf.Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32),
                                             tri_verts=np.asarray(m.faces, np.uint32)))
        self.bounds = {k: np.asarray(m.bounds) for k, m in meshes.items()}

    def posed(self, part, s: State):
        T = pose(self.p, part, s)
        return self.mf[part].transform(T[:3, :4].tolist()), T

    def overlaps(self, s: State, parts=PART_ORDER, pairs=None) -> Dict[Tuple[str, str], float]:
        P = {k: self.posed(k, s) for k in parts}
        out = {}
        keys = list(P)
        todo = pairs or [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
        for a, b in todo:
            ma, Ta = P[a]
            mb, Tb = P[b]
            ba = _xbounds(self.bounds[a], Ta)
            bb = _xbounds(self.bounds[b], Tb)
            if np.any(ba[1] < bb[0]) or np.any(bb[1] < ba[0]):
                continue
            v = (ma ^ mb).volume()
            if v > FREE_TOL:
                out[(a, b)] = round(float(v), 3)
        return out


def _xbounds(b, T):
    c = np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])
    c = c @ T[:3, :3].T + T[:3, 3]
    return np.array([c.min(0), c.max(0)])


def _path(sim: Sim, states, parts=PART_ORDER):
    worst = {}
    for s in states:
        o = sim.overlaps(s, parts)
        for k, v in o.items():
            worst[k] = max(worst.get(k, 0), v)
    return (not worst), worst


def _blocked(sim: Sim, states, parts=PART_ORDER):
    for s in states:
        o = sim.overlaps(s, parts)
        hit = {k: v for k, v in o.items() if v > BLOCK_TOL}
        if hit:
            return True, dict(at=_sdesc(s), hit={f"{a}~{b}": v for (a, b), v in hit.items()})
    return False, None


def _sdesc(s: State):
    return {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in asdict(s).items() if v not in (0.0, None)}


def mechanism_check(p: BoxParams, meshes: Dict[str, object], fine: bool = True) -> Dict[str, object]:
    """Step the solution in order (every move must be interference-free) and try the wrong moves (each must collide)."""
    sim = Sim(p, meshes)
    st = stack(p)
    S, L, T = p.S, p.lift, p.travel
    dpsi = 2.0 if fine else 5.0
    lin = lambda a, b, d: [float(x) for x in np.arange(a, b, d)] + [float(b)]
    up = State(left_lift=L)
    res_ok, res_block = [], []

    def ok(name, states, parts=PART_ORDER):
        f, w = _path(sim, states, parts)
        res_ok.append(dict(move=name, free=f, worst={f"{a}~{b}": v for (a, b), v in w.items()}, samples=len(states)))

    def blk(name, states, parts=PART_ORDER):
        bl, info = _blocked(sim, states, parts)
        res_block.append(dict(move=name, blocked=bl, first_hit=info))

    s0 = State()
    ok("assembled, closed", [s0])
    blk("turn dial forward before step 1", [replace(s0, psi=a) for a in lin(0.5, 12, 0.5)])
    blk("turn dial backward (below 1)", [replace(s0, psi=-a) for a in lin(0.5, 8, 0.5)])
    blk("lift dial out at 1", [replace(s0, dial_lift=z) for z in lin(0.25, 3, 0.25)])
    blk("slide front panel (bar locked)", [replace(s0, front_dx=x) for x in lin(0.25, 4, 0.25)])
    blk("slide front panel left", [replace(s0, front_dx=-x) for x in lin(0.25, 3, 0.25)])
    blk("pull drawer (front panel on)", [replace(s0, drawer_dy=y) for y in lin(0.25, 3, 0.25)])
    blk("pull left panel off sideways", [replace(s0, left_dx=x) for x in lin(0.1, 2, 0.1)])
    blk("pull front panel off forward", [replace(s0, front_dy=y) for y in lin(0.1, 2, 0.1)])
    blk("lift the locking bar out of its pocket", [replace(s0, bar_dz=z) for z in lin(0.1, 2, 0.1)])
    blk("left panel down", [replace(s0, left_lift=-z) for z in lin(0.1, 2, 0.1)])
    ok("decoy: press at 1", [replace(s0, down=z) for z in lin(0, T, 0.25)])
    blk("decoy at 1: turn while pressed", [replace(s0, down=T, psi=a) for a in lin(0.5, 10, 0.5)] + [replace(s0, down=T, psi=-a) for a in lin(0.5, 10, 0.5)])
    ok("step 1: left panel up", [State(left_lift=z) for z in lin(0, L, 0.5)])
    blk("left panel past the hidden stop", [State(left_lift=L + z) for z in lin(0.1, 2.0, 0.1)])
    ok("step 2a: turn 1 -> 3 (up)", [replace(up, psi=a) for a in lin(0, PSI_THROUGH, dpsi)])
    blk("overshoot past 3 while up", [replace(up, psi=PSI_THROUGH + a) for a in lin(0.5, 10, 0.5)])
    a2 = reading_to_psi(2)
    ok("decoy: press at 2", [replace(up, psi=a2, down=z) for z in lin(0, T, 0.25)])
    blk("decoy at 2: turn while pressed", [replace(up, psi=a2 + d, down=T) for d in lin(0.5, 10, 0.5)] +
        [replace(up, psi=a2 - d, down=T) for d in lin(0.5, 10, 0.5)])
    for a in (20.0, 60.0):
        blk(f"press between numbers (psi {a:g})", [replace(up, psi=a, down=z) for z in lin(0.25, T, 0.25)])
    ok("step 2b: press at 3", [replace(up, psi=PSI_THROUGH, down=z) for z in lin(0, T, 0.25)])
    dn = replace(up, down=T)
    blk("turn back below 3 while pressed", [replace(dn, psi=PSI_THROUGH - a) for a in lin(0.5, 10, 0.5)])
    ok("step 2c: turn 3 -> 6 (pressed; bar follows cam)", [replace(dn, psi=a) for a in lin(PSI_THROUGH, CAM_END, dpsi)])
    for k in (4, 5):
        a = reading_to_psi(k)
        blk(f"front panel at {k} (bar still in)", [replace(dn, psi=a, front_dx=x) for x in lin(0.25, 4, 0.25)])
        blk(f"lift dial at {k}", [replace(dn, psi=a, down=T - z) for z in lin(0.25, 2 * T, 0.25)])
    blk("bar forced locked at 6 (cam drives it)", [replace(dn, psi=CAM_END, bar_dy=0.0)], parts=("dial", "bar"))
    blk("bar forced retracted at 1 (cam holds it)", [replace(s0, bar_dy=p.r_lock - p.r_unl)], parts=("dial", "bar"))
    six = replace(dn, psi=CAM_END)
    ok("step 3: front panel slides off (right)", [replace(six, front_dx=x) for x in lin(0, S + 2, 2.0)])
    off = replace(six, front_dx=S + 5)
    ok("step 4: drawer slides out", [replace(off, drawer_dy=y) for y in lin(0, S, 2.0)])
    out = replace(off, drawer_dy=S + 5)
    ok("turn 6 -> 9 (pressed)", [replace(out, psi=a) for a in lin(CAM_END, PSI_D_END, dpsi)])
    blk("overshoot past 9", [replace(out, psi=PSI_D_END + a) for a in lin(0.5, 10, 0.5)])
    nine = replace(out, psi=PSI_D_END)
    lift_h = (st.z_top - st.zdD) + 2.0
    ok("dial lifts off at 9 (secret pocket)", [replace(nine, dial_lift=z) for z in lin(0, lift_h, 0.5)])
    allok = all(r["free"] for r in res_ok) and all(r["blocked"] for r in res_block)
    return dict(ok=allok, allowed=res_ok, blocked=res_block)
