"""Build the CapelDesigns Rodin coil family (pendant / mini / large split) + stands, winding stands, mold masters.

    python scripts/build_rodin_family.py [OUT]      (default /workspace/exports/capeldesigns_rodin_family/v1)

Writes STLs (mm, z=0 print pose), STEP where practical, renders, dimensions.md/json, verify.json and zips (< 24 MB).
Never writes into the original listing folder.
"""
import json, os, sys, time, zipfile
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent))
import numpy as np, trimesh, pyrender
from PIL import Image, ImageDraw, ImageFont
import rodin_family as F
from rodin_family_render import FONT, FONT_S, render, shifted

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/exports/capeldesigns_rodin_family/v1")
assert "rodin_listing/files" not in str(OUT)
STL, STEP, IMG = OUT / "stl", OUT / "step", OUT / "renders"
for d in (STL, STEP, IMG):
    d.mkdir(parents=True, exist_ok=True)
COPPER, PLA, STAND, MOLD, FRAME, PIN = (0.80, 0.52, 0.30), (0.86, 0.80, 0.68), (0.25, 0.27, 0.31), (0.47, 0.66, 0.52), (0.55, 0.62, 0.75), (0.85, 0.35, 0.25)
MARK = (0.96, 0.95, 0.90)
SKIP_STEP = os.environ.get("SKIP_STEP") == "1"
t0 = time.time()

def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- build
parts = {}  # filename stem -> (manifold, group, color)
C = F.PRESETS
attempts = {}


def robust(fn, c, label):
    """Build fn(attempt) -> {stem: manifold}; nudge the groove sampling until every part survives the STL round trip."""
    for a in range(len(F.RES_LADDER)):
        out = fn(a)
        bad = [k for k, m in out.items() if not F.stl_roundtrip_ok(m)]
        if not bad:
            attempts[label] = a
            return out
        log(label, "attempt", a, "not watertight after STL round trip:", bad)
    raise RuntimeError(label)


for name, c in C.items():
    g = f"coil_{name}"
    def coil_set(a, c=c, name=name):
        o = {f"rodin_{name}_{c.od:g}mm_{c.turns}x2_whole": F.on_bed(F.coil_mm(c, hires=True, attempt=a))}
        o.update({f"rodin_{name}_{c.od:g}mm_{k}": m for k, m in F.halves_mm(c, hires=True, attempt=a).items()})
        return o
    for k, m in robust(coil_set, c, f"coil_{name}").items():
        parts[k] = (m, g, COPPER)
    if c.split_keys == "pegs":
        parts[f"rodin_{name}_key_pin_6x{2 * F.socket_depth(c) - 0.6:g}mm_print3"] = (F.key_pin_mm(c), g, PIN)
    parts[f"stand_{name}"] = (F.stand_mm(c), "stands", STAND)
    log("built", name)
sp_s, asm_s = F.spindle_parts((C["pendant"], C["mini"]))
sp_l, asm_l = F.spindle_parts((C["large"],))
for k, m in sp_s.items():
    parts[f"winding_stand_S_pendant_mini_{k}"] = (m, "winding_stands", PLA)
for k, m in sp_l.items():
    parts[f"winding_stand_L_large_{k}"] = (m, "winding_stands", PLA)
molds = {}
for name in ("pendant", "mini"):
    molds[name] = robust(lambda a, n=name: F.mold_parts(C[n], hires=True, attempt=a), C[name], f"mold_{name}")
    for k, m in molds[name].items():
        parts[f"mold_{name}_{k}_STANDARD"] = (m, f"mold_{name}", FRAME if k == "pour_frame" else MOLD)
log("built all", len(parts))

# ---------------------------------------------------------------- export + verify (re-read what was written)
ver, meshes = {}, {}
for stem, (m, grp, col) in parts.items():
    tm = F.to_trimesh(m)
    f = STL / grp / f"{stem}.stl"; f.parent.mkdir(exist_ok=True)
    tm.export(f)
    rt = trimesh.load(f, force="mesh")
    ver[stem] = dict(F.check(rt), file=str(f.relative_to(OUT)), mb=round(f.stat().st_size / 1e6, 2))
    meshes[stem] = rt
log("exported STLs")
ver["_checks"] = {
    "bail_groove_interference_mm3": F.bail_groove_interference(C["pendant"]),
    "continuous_loops": {n: F.loops(c) for n, c in C.items()},
    "resolution_attempts": attempts,
}

# STEP: flat parts via build123d (exact), coils via OpenCascade groove cut (rodin_torus.finished_solid) when present
def step_from_manifold_prism(man_cs, thick, path):
    """Exact STEP of a flat part: extrude its mid-plane section (outer loops minus holes) with build123d."""
    import build123d as bd
    loops = []
    for p in man_cs.to_polygons():
        pts = [(float(x), float(y)) for x, y in p]
        area = 0.5 * sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts)))
        loops.append((area, bd.Face(bd.Wire.make_polygon([bd.Vector(x, y, 0) for x, y in pts], close=True))))
    outer = [f for a, f in loops if a > 0]
    holes = [f for a, f in loops if a < 0]
    face = outer[0]
    for f in outer[1:]:
        face = face + f
    for f in holes:
        face = face - f
    solid = bd.extrude(face, thick)
    bd.export_step(solid, str(path))
    return solid

# ---------------------------------------------------------------- renders
ISO, TOP = (1.0, -1.25, 0.95), (0, 0, 1)
shots = {}
def pair(key, items, title, **kw):
    shots[f"{key}_iso"] = render(items, IMG / f"{key}_iso.png", ISO, title + " · iso", **kw)["path"]
    shots[f"{key}_top"] = render(items, IMG / f"{key}_top.png", TOP, title + " · top", up=(0, 1, 0), **kw)["path"]

def M(stem):
    return meshes[stem]

for name, c in C.items():
    whole = M(f"rodin_{name}_{c.od:g}mm_{c.turns}x2_whole")
    cub = {"ID": f"ID {c.id:g} = 1/32 cubit", "centerline": f"centre-line Ø{c.centerline:g} = 1/4 cubit"}[c.cubit_dim]
    pair(f"coil_{name}", [(whole, COPPER)], f"{name}: OD {c.od:g} · {cub} · {c.turns}+{c.turns} grooves")
    sd = F.stand_dims(c)
    sb, sm = (F.to_trimesh(x) for x in F.stand_parts(c))  # same geometry as the STL, marks coloured for legibility
    st = [(sb, STAND), (sm, MARK)]
    seated = F.to_trimesh(F.coil_mm(c))  # torus axis on z, lowest tube point sits seat_gap + 0.6 above the base top
    seated.apply_translation((0, 0, c.r + sd.base_t + sd.seat_gap + 0.6))
    pair(f"stand_{name}", st, f"stand for {name}: Ø{sd.base_d:g}, vortex index 1-9")
    shots[f"stand_{name}_with_coil"] = render(st + [(seated, COPPER)], IMG / f"stand_{name}_with_coil.png",
                                              (0.9, -1.3, 0.75), f"{name} on its stand (wire-exit slot at front)")["path"]
log("coil + stand renders")

# large halves + exploded
lt, lb = M("rodin_large_170.9mm_half_top"), M("rodin_large_170.9mm_half_bottom")
pin = [k for k in meshes if k.startswith("rodin_large_key_pin")][0]
pair("large_halves", [(lt, COPPER), (shifted(lb, 185, 0, 0), COPPER)], "large: 2 printable halves (face down), Ø6.4 sockets + glue ring")
flip = np.diag([1.0, -1.0, -1.0, 1.0])
top_asm = lt.copy(); top_asm.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0])); top_asm.apply_translation((0, 0, 70))  # face down, above
bot_asm = lb.copy(); bot_asm.apply_translation((0, 0, -lb.bounds[1, 2]))  # bottom half face up, top at z=0
# put the bottom half the right way: printed pose is face-down, assembled it is face-up -> flip
bot_asm = lb.copy(); bot_asm.apply_transform(flip); bot_asm.apply_translation((0, 0, -bot_asm.bounds[1, 2]))
top_asm = lt.copy(); top_asm.apply_translation((0, 0, 60 - top_asm.bounds[0, 2]))
c = C["large"]
pins = []
for a in F.key_angles(c):
    pm = M(pin).copy(); pm.apply_translation((c.R * np.cos(np.radians(a)), c.R * np.sin(np.radians(a)), -F.socket_depth(c) + 0.1))
    pins.append((pm, PIN))
shots["large_exploded"] = render([(bot_asm, COPPER), (top_asm, COPPER)] + pins, IMG / "large_exploded.png", (1.0, -1.4, 0.55),
                                 "large split: exploded, 3 key pins (asymmetric = one way only)")["path"]
log("large renders")

# spindles assembled with coils hanging
def spindle_scene(asm, coil, xpos):
    d = asm["dims"]
    plate = F.to_trimesh(asm["plate"]); cross = F.to_trimesh(asm["cross"])
    tm = F.to_trimesh(F.coil_mm(coil))  # axis z -> hang with axis along x
    tm.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    cy = d.axle_top - coil.id / 2  # hole top rests on the axle top
    tm.apply_translation((xpos - tm.bounds.mean(0)[0], 0, cy - tm.bounds.mean(0)[2] + (0 if not coil.bail else 0)))
    if coil.bail:  # bail offset shifts the bounds centre; recentre on the torus axis
        tm = F.to_trimesh(F.grooved_mm(coil)); tm.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
        tm.apply_translation((xpos, 0, cy))
    return [(plate, PLA), (cross, PLA), (tm, COPPER)]
d_s, d_l = asm_s["dims"], asm_l["dims"]
items = spindle_scene(asm_s, C["mini"], d_s.upright_w + d_s.axle_len / 2 - 1)
shots["winding_stand_S"] = render(items, IMG / "winding_stand_S_with_mini.png", (1.0, -1.3, 0.6),
                                  "winding stand S (pendant + mini): coil hangs on the axle and turns")["path"]
items = spindle_scene(asm_l, C["large"], d_l.upright_w + d_l.axle_len / 2 - 2)
shots["winding_stand_L"] = render(items, IMG / "winding_stand_L_with_large.png", (1.0, -1.3, 0.6),
                                  "winding stand L (large)")["path"]
pair("winding_stand_S_parts", [(M("winding_stand_S_pendant_mini_spindle_plate"), PLA),
                                (shifted(M("winding_stand_S_pendant_mini_cross_foot"), 0, -20, 0), PLA)], "winding stand S: 2 flat parts as printed")
pair("winding_stand_L_parts", [(M("winding_stand_L_large_spindle_plate"), PLA),
                                (shifted(M("winding_stand_L_large_cross_foot"), -30, -30, 0), PLA)], "winding stand L: 2 flat parts as printed")
log("spindle renders")

# molds
for name in ("pendant", "mini"):
    A, B, Fr = (M(f"mold_{name}_{k}_STANDARD") for k in ("master_A", "master_B", "pour_frame"))
    w = A.extents[0] + 10
    row = [(A, MOLD), (shifted(B, w, 0, 0), MOLD), (shifted(Fr, 2 * w - 8, 0, 0), FRAME)]
    pair(f"mold_{name}", row, f"{name} mold masters A / B + pour frame (STANDARD, unvented)", size=(1600, 800),
         mag=0.36 * (3 * w))
    md = F.mold_dims(C[name])
    seat = shifted(Fr, 0, 0, md.plate_t_a - F.GR_DEPTH)
    shots[f"mold_{name}_seated"] = render([(A, MOLD), (seat, (0.55, 0.62, 0.75))], IMG / f"mold_{name}_A_with_frame.png",
                                          (1.0, -1.2, 1.1), f"{name} master A with frame seated (lip + glue-bead channel)")["path"]
log("mold renders")

# lineup with scale bar
items, x = [], 0.0
order = ["pendant", "mini", "large"]
pos = {}
for name in order:
    tm = M(f"rodin_{name}_{C[name].od:g}mm_{C[name].turns}x2_whole")
    w = tm.extents[0]
    pos[name] = x + w / 2
    items.append((shifted(tm, x - tm.bounds[0, 0], -tm.bounds.mean(0)[1], 0), COPPER)); x += w + 20
allb = trimesh.util.concatenate([m for m, _ in items]).bounds
size = (1800, 800)
mag = max(0.5 * (allb[1, 0] - allb[0, 0] + 40) * size[1] / size[0], 0.5 * (allb[1, 1] - allb[0, 1]) + 45)
tgt = allb.mean(0)
r = render(items, IMG / "size_lineup.png", (0, -0.35, 1), "", size=size, target=tgt, mag=mag, up=(0, 1, 0))
im = Image.open(r["path"]); dr = ImageDraw.Draw(im)
pxmm = size[1] / (2 * mag)
x0, y0 = 60, size[1] - 70
dr.rectangle([x0, y0, x0 + 50 * pxmm, y0 + 10], fill=(20, 20, 20))
for k in range(6):
    dr.line([x0 + k * 10 * pxmm, y0 - 8, x0 + k * 10 * pxmm, y0 + 10], fill=(20, 20, 20), width=2)
dr.text((x0, y0 - 40), "50 mm", fill=(20, 20, 20), font=FONT)
dr.text((16, 12), "Rodin family lineup (to scale): pendant 40 · mini 55 · large 170.9 mm OD", fill=(20, 20, 20), font=FONT)
for name in order:
    c = C[name]
    px = (pos[name] - (tgt[0] - mag * size[0] / size[1])) * pxmm
    for j, lab in enumerate((name, f"OD {c.od:g}", f"{c.turns}+{c.turns} turns")):
        wpx = dr.textlength(lab, font=FONT_S)
        dr.text((px - wpx / 2, 60 + 24 * j), lab, fill=(20, 20, 20), font=FONT_S)
im.save(r["path"]); shots["size_lineup"] = r["path"]
log("lineup")

# contact sheet
keys = ["size_lineup", "coil_pendant_iso", "coil_mini_iso", "coil_large_iso", "large_exploded", "stand_pendant_with_coil",
        "stand_mini_with_coil", "stand_large_with_coil", "stand_mini_top", "winding_stand_S", "winding_stand_L",
        "mold_pendant_seated", "mold_mini_iso", "coil_pendant_top", "large_halves_top"]
thumbs = []
for k in keys:
    im = Image.open(shots[k]).convert("RGB"); im.thumbnail((600, 540)); thumbs.append(im)
cols = 5; rows = (len(thumbs) + cols - 1) // cols
S = Image.new("RGB", (cols * 610 + 10, rows * 550 + 60), (255, 255, 255))
ImageDraw.Draw(S).text((12, 12), "CapelDesigns Rodin coil family v1 — contact sheet", fill=(0, 0, 0), font=FONT)
for i, im in enumerate(thumbs):
    S.paste(im, (10 + (i % cols) * 610, 55 + (i // cols) * 550))
S.save(IMG / "contact_sheet.png"); shots["contact_sheet"] = str(IMG / "contact_sheet.png")
log("contact sheet")

# ---------------------------------------------------------------- STEP
steps = {}
if not SKIP_STEP:
    import manifold3d as mf
    for tag, asm, parts_ in (("S_pendant_mini", asm_s, sp_s), ("L_large", asm_l, sp_l)):
        for k, man in parts_.items():
            cs = man.slice(0.5 * asm["dims"].plate_t)  # exact prism: its mid-plane slice is the profile
            p = STEP / f"winding_stand_{tag}_{k}.step"
            step_from_manifold_prism(cs, asm["dims"].plate_t, p); steps[p.name] = str(p)
    # coil bodies (no bail): exact OpenCascade groove cut, minutes per coil (mini ~1 h). Opt-in cache dir:
    #   COIL_STEP_DIR=/path  -> reuse /path/<name>.step, or build it there if COIL_STEP_BUILD=1
    src = os.environ.get("COIL_STEP_DIR")
    if src:
        import rodin_torus as RT
        for name in C:
            s = Path(src) / f"{name}.step"
            if not s.is_file() and os.environ.get("COIL_STEP_BUILD") == "1":
                s.write_bytes(RT.finished_step_bytes(F.torus_params(C[name])))
            if s.is_file():
                dst = STEP / f"rodin_{name}_{C[name].od:g}mm_coil_body_no_bail_mm.step"
                dst.write_bytes(s.read_bytes()); steps[dst.name] = str(dst)
    log("STEP", list(steps))

# ---------------------------------------------------------------- dimensions
dims = {"cubit_mm": F.CUBIT, "halving_fractions_mm": F.HALVING, "coils": {}, "stands": {}, "winding_stands": {}, "molds": {}}
for n, c in C.items():
    dims["coils"][n] = F.coil_dims(c)
    dims["coils"][n]["split"] = ("Ø1.75 filament pins in Ø1.95 x %.1f sockets (3, asymmetric)" % F.socket_depth(c)
                                 if c.split_keys == "filament" else
                                 "3 printed Ø6 x %.1f key pins in Ø6.4 x %.1f sockets + 1.2 x 0.6 glue ring" % (2 * F.socket_depth(c) - 0.6, F.socket_depth(c)))
    sd = F.stand_dims(c); dims["stands"][n] = F.asdict(sd)
dims["winding_stands"] = {"S": F.asdict(d_s), "L": F.asdict(d_l)}
for n in molds:
    dims["molds"][n] = F.asdict(F.mold_dims(C[n]))
(OUT / "dimensions.json").write_text(json.dumps(dims, indent=2, default=float))
(OUT / "verify.json").write_text(json.dumps(ver, indent=2, default=float))
(OUT / "renders.json").write_text(json.dumps({k: str(v) for k, v in shots.items()}, indent=2))
log("json")

def f2(x):
    return f"{x:.5f}".rstrip("0").rstrip(".")
def cub(x):
    k = F.halving_match(x)
    return f"**{f2(x)} = {k}**" if k else f2(x)
L = ["# CapelDesigns Rodin coil family v1 — dimensions", "",
     f"Royal cubit {F.CUBIT} mm, halving fractions only: " + ", ".join(f"{k} = {f2(v)}" for k, v in F.HALVING.items()) + " mm.",
     "Bold = lands exactly on a halving fraction. All mm.", "",
     "## Coils", "",
     "| piece | OD | ID | centre-line Ø | tube Ø / height | turns | groove w × d | min wall | sweep | wire | split |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for n, c in C.items():
    d = dims["coils"][n]
    L.append(f"| {n} | {cub(c.od)} | {cub(c.id)} | {cub(c.centerline)} | {f2(c.height)} | {c.turns}+{c.turns} (one continuous groove per direction) | "
             f"{f2(c.groove_w)} × {f2(c.groove_d)} U | {d['min_wall_mm']:.2f} | {c.sweep_deg:.2f}° | {c.wire} | {d['split']} |")
pb = dims["coils"]["pendant"]["bail"]
L += ["", f"Pendant bail: ring Ø{f2(pb['ring_od'])} × {f2(pb['ring_t'])} thick, Ø{f2(pb['hole_d'])} hole along the face (chain runs across the pendant), "
      f"on a {pb['stalk_w']:.2f} × {pb['stalk_h']:.2f} mm rhombic stalk that sits inside the rim tile between two groove nodes "
      f"(groove interference {ver['_checks']['bail_groove_interference_mm3']:.3g} mm³). Overall height with bail {f2(pb['overall_with_bail'])}.", "",
      "## Stands (vortex-math index ring 1-9, upright numerals, 0.6 mm emboss)", "",
      "| for | base Ø | base t | saddle (in–out) | numeral h | cubit dimension |", "|---|---|---|---|---|---|"]
for n, s in dims["stands"].items():
    L.append(f"| {n} | {cub(s['base_d'])} | {f2(s['base_t'])} | {f2(s['cradle_in'])}–{f2(s['cradle_out'])} | {f2(s['num_h'])} | {s['cubit_dim']} = {cub(s['cubit_value'])} |")
L += ["", "## Winding stands (flat Γ spindle plate + slotted cross foot)", "",
      "| stand | coils | axle (h × t) | axle top above table | usable axle | coil clearance below | cross foot | cubit |", "|---|---|---|---|---|---|---|---|"]
for k, s in dims["winding_stands"].items():
    L.append(f"| {k} | {', '.join(s['coils'])} | {f2(s['axle_h'])} × {f2(s['plate_t'])} | {cub(s['axle_top'])} | {f2(s['axle_len'])} | "
             f"{f2(s['coil_clear_below'])} | {f2(s['cross_len'])} | {'axle height' if F.halving_match(s['axle_top']) else 'off-cubit (set by coil clearance)'} |")
L += ["", "## Mold masters (STANDARD, unvented; tower-v3 seating)", "",
      "| for | plate Ø | plate A/B t | frame ID / OD | frame height | groove (0.25/side) | glue-bead channel | lip | keys | cover |", "|---|---|---|---|---|---|---|---|---|---|"]
for n, m in dims["molds"].items():
    L.append(f"| {n} | {f2(m['plate_d'])} | {f2(m['plate_t_a'])}/{f2(m['plate_t_b'])} | {f2(m['frame_id'])} / {f2(m['frame_od'])} | {f2(m['frame_len'])} | "
             f"{f2(m['frame_gr_in'])}–{f2(m['frame_gr_out'])} r, 1.6 deep | 1.5 | 1.6 × 3.0 vertical | 4 × R{f2(m['key_r'])} hemispheres | {f2(m['cover'])} |")
L += ["", "## Files", "", "| file | MB | watertight | shells | extents |", "|---|---|---|---|---|"]
for k, v in ver.items():
    if not k.startswith("_"):
        L.append(f"| {v['file']} | {v['mb']} | {v['watertight']} | {v['bodies']} | {' × '.join(f2(x) for x in v['extents'])} |")
PRINT_NOTES = """# Orca Slicer notes (CapelDesigns Rodin family v1) — files are in mm, not sliced

* **Coil halves (pendant, mini, large)**: print flat face down, NO supports. Grooves are U-shaped and every overhang
  is a dome surface; the U-groove roofs near the equator bridge <= 1.6 mm (large) and < 0.6 mm (pendant/mini).
  0.4 nozzle: 0.12-0.16 mm layers for pendant/mini (0.8 / 1.2 mm grooves), 0.2 mm for the large. Arachne wall
  generator ON (thin walls at the hole: mini 0.88 mm = 2 lines, pendant 1.37 mm, large 7 mm). 3-4 walls, 15 % gyroid.
  Brim off (or 3 mm on the large halves if the bed is cool). Seam: aligned/back.
* **Join**: pendant + mini use Ø1.75 filament offcuts as pins (cut 5.5 mm; sockets Ø1.95 x 3) — 3 per coil.
  Large uses the 3 printed Ø6 x 9.4 key pins (print standing, 100 % infill). Pin spacing is 100/120/140° so the
  halves only mate the one way that keeps every groove continuous. CA (pendant/mini) or 5-min epoxy (large); the
  large faces have a 1.2 x 0.6 glue-relief ring.
* **Whole coils**: for resin, or FDM with tree supports (organic) under the lower half only; the split halves give a
  much cleaner lattice on FDM.
* **Pendant bail**: Ø3 hole runs along the pendant face (chain passes across). On the halves the ring splits at the
  equator and is glued with the body.
* **Stands**: flat, no supports. Numerals are 0.6 mm raised (3 layers @ 0.2): filament swap at the first numeral
  layer (Orca: right-click layer slider -> add color change) for a two-tone index ring. Upright numerals 5-9 mm high,
  stroke >= 0.8 mm.
* **Winding stands**: both parts print flat (8 or 12 mm thick), no supports; slide the cross foot onto the halving
  slot (0.15 mm/side) — glue optional. Hang the coil on the axle through its hole; it turns like a wheel while
  you thread the wire; lift it off over the tip hook when done.
* **Mold masters (STANDARD, unvented)**: print master A, master B and the pour frame flat, no supports, 0.12-0.16 mm
  layers, 100 % top surfaces ironed if you like. Frame drops into the 1.6 mm groove (0.25 mm/side); run a hot-glue
  bead in the 1.5 mm channel against the vertical outer lip. Pour A, demold, release-coat, then B. The pendant bail is
  cast solid: drill Ø3 mm along the face after casting.
* No supports anywhere except optional whole-coil FDM prints.
"""
(OUT / "PRINT_NOTES.md").write_text(PRINT_NOTES)
(OUT / "dimensions.md").write_text("\n".join(L) + "\n")

# ---------------------------------------------------------------- zips (< 24 MB each, python zipfile)
def zipit(name, files, allow_lzma=False):
    """Deflate zip; if that is >= 24 MB and allow_lzma, re-pack with LZMA (opens in 7-Zip / The Unarchiver / WinRAR)."""
    z = OUT / "zips" / name; z.parent.mkdir(exist_ok=True)
    for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_LZMA):
        with zipfile.ZipFile(z, "w", method, **({"compresslevel": 9} if method == zipfile.ZIP_DEFLATED else {})) as zf:
            for f in files:
                zf.write(f, f.relative_to(OUT))
        mb = z.stat().st_size / 1e6
        if mb < 24 or not allow_lzma:
            break
        log("zip", name, round(mb, 2), "MB deflated -> retry LZMA")
    log("zip", name, round(mb, 2), "MB", "LZMA" if method == zipfile.ZIP_LZMA else "deflate")
    assert mb < 24, name
    return dict(mb=round(mb, 2), method="lzma" if method == zipfile.ZIP_LZMA else "deflate", files=[f.name for f in files])
zs = {}
for grp in sorted({g for _, g, _ in parts.values()}):
    files = sorted((STL / grp).glob("*.stl"))
    whole = [f for f in files if f.stem.endswith("_whole")]
    rest = [f for f in files if f not in whole]
    if whole and sum(f.stat().st_size for f in files) > 40e6:  # keep each zip < 24 MB: whole body on its own
        zs[grp + "_whole"] = zipit(f"capeldesigns_rodin_{grp}_whole_v1.zip", whole)
        zs[grp + "_split"] = zipit(f"capeldesigns_rodin_{grp}_split_halves_v1.zip", rest)
    else:
        zs[grp] = zipit(f"capeldesigns_rodin_{grp}_v1.zip", files)
if steps:
    flat = sorted(STEP.glob("winding_stand_*.step"))
    zs["step_winding_stands"] = zipit("capeldesigns_rodin_step_winding_stands_v1.zip", flat)
    for f in sorted(STEP.glob("rodin_*_coil_body_*.step")):
        zs["step_" + f.stem] = zipit(f"capeldesigns_{f.stem}_v1.zip", [f], allow_lzma=True)
zs["renders"] = zipit("capeldesigns_rodin_renders_v1.zip", sorted(IMG.glob("*.png")))
(OUT / "zips.json").write_text(json.dumps(zs, indent=2))
log("done")
