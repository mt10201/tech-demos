"""Build the Fibonacci cone coil-winding jig set (4 sizes x 3 grooves x CW/CCW), verify, render, bundle.
Usage: build_fib_cone_jig.py [OUT]   (default /workspace/exports/capeldesigns_fib_cone_jigs/v1)"""
import os, sys, json, zipfile
from pathlib import Path
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, trimesh, pyrender
from PIL import Image, ImageDraw, ImageFont
import fib_cone_jig as F
from moai_render import look_at, board

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/exports/capeldesigns_fib_cone_jigs/v1")
STL, IMG = OUT / "stl", OUT / "renders"
for d in (STL, IMG): d.mkdir(parents=True, exist_ok=True)
JIG, CU, NUM = (0.16, 0.42, 0.45), (0.80, 0.45, 0.22), (0.93, 0.80, 0.42)
_R = {}
try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 18); FONT_S = ImageFont.truetype("DejaVuSans.ttf", 14)
except Exception:
    FONT = FONT_S = ImageFont.load_default()


def split_numerals(p, tm):
    """Render helper: colour the raised numerals (faces on/above the plinth top inside the numeral annulus)."""
    c = tm.triangles_center; r = np.hypot(c[:, 0], c[:, 1])
    sel = (c[:, 2] > p.ring_h + 1e-3) & (c[:, 2] < p.ring_h + p.numeral_raise + 1e-3) & (r > p.base_od / 2 + 0.3) & (r < p.base_od / 2 + p.ring_w)
    a = tm.submesh([np.where(~sel)[0]], append=True); b = tm.submesh([np.where(sel)[0]], append=True)
    return [(a, JIG), (b, NUM)]


def render(items, path, direction, title="", size=(900, 900), target=None, mag=None, up=(0, 0, 1), bg=(0.95, 0.95, 0.93)):
    allm = trimesh.util.concatenate([m for m, _ in items])
    target = allm.bounds.mean(0) if target is None else np.asarray(target, float)
    mag = mag or 0.6 * np.ptp(allm.bounds, 0).max()
    if size not in _R: _R[size] = pyrender.OffscreenRenderer(*size)
    sc = pyrender.Scene(bg_color=[*bg, 1], ambient_light=[0.22] * 3)
    for m, col in items:
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*col, 1], metallicFactor=0.0, roughnessFactor=0.6)
        sc.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    sc.add(pyrender.OrthographicCamera(xmag=mag * size[0] / size[1], ymag=mag, znear=1, zfar=4000), pose=look_at(target + d * 1500, target, up))
    sc.add(pyrender.DirectionalLight(intensity=3.0), pose=look_at(target + 800 * (d + np.array([0.5, 0.3, 0.9])), target, up))
    sc.add(pyrender.DirectionalLight(intensity=1.3), pose=look_at(target + 800 * (d + np.array([-0.7, 0.1, -0.1])), target, up))
    c, _ = _R[size].render(sc)
    im = Image.fromarray(c)
    if title: ImageDraw.Draw(im).text((14, 12), title, fill=(20, 20, 20), font=FONT)
    im.save(path); return path, mag


summary, files = {}, []
ISO = (1.0, -1.35, 0.95)
for s in F.SIZES:
    for w in F.WIRES:
        for hand in F.HANDS:
            p = F.size_params(s, w, hand)
            tm, h = F.build(p)
            f = STL / f"fibcone_{s}_{w:.1f}mm_{hand}.stl"
            tm.export(f)
            re = trimesh.load(f)
            ver = F.verify(p, re); ver.update(F.overhang_report(re))
            rep = F.report(p, h)
            summary[f.name] = dict(report=rep, verify=ver, params=F.params_dict(p), bytes=f.stat().st_size)
            assert ver["ok"] and ver["steep_overhang_area_mm2"] == 0, (f.name, ver)
            files.append(f)
            print(f.name, ver["ok"], ver["bodies"], rep["turns"], f"{f.stat().st_size/1e6:.1f} MB", flush=True)

# ---------------- renders (2.0 mm groove; CW unless noted)
imgs = {}
meshes = {}
for s in F.SIZES:
    p = F.size_params(s, 2.0, "CW"); tm = trimesh.load(STL / f"fibcone_{s}_2.0mm_CW.stl"); meshes[s] = (p, tm)
    rep = summary[f"fibcone_{s}_2.0mm_CW.stl"]["report"]
    wire = F.wire_mesh(p)
    t = (f"{s}: base {p.base_od:.4g} x H {p.height:g} mm, top {p.top_od:.4g} | {rep['turns']:.2f} golden turns | "
         + ", ".join(f"{k} = {v.split(' (')[0]}" for k, v in rep["cubit"].items()))
    J = split_numerals(p, tm)
    imgs[f"{s}_iso"] = render(J, IMG / f"{s}_iso.png", ISO, t)[0]
    imgs[f"{s}_iso_wound"] = render(J + [(wire, CU)], IMG / f"{s}_iso_wound_2.0mm.png", ISO, t + " | 2.0 mm wire")[0]
    imgs[f"{s}_side"] = render(J + [(wire, CU)], IMG / f"{s}_side.png", (0, -1, 0), t + " | side")[0]
pM = F.size_params("M", 2.0, "CCW"); tmM = trimesh.load(STL / "fibcone_M_2.0mm_CCW.stl")
imgs["M_iso_CCW"] = render(split_numerals(pM, tmM) + [(F.wire_mesh(pM), CU)], IMG / "M_iso_wound_2.0mm_CCW.png", ISO, "M CCW (mirror): numbers run counter-clockwise from 9")[0]
for w in (2.5, 3.2):
    pw = F.size_params("L", w, "CW"); tw = trimesh.load(STL / f"fibcone_L_{w:.1f}mm_CW.stl")
    imgs[f"L_{w}"] = render(split_numerals(pw, tw) + [(F.wire_mesh(pw), CU)], IMG / f"L_iso_wound_{w:.1f}mm.png", ISO, f"L, {w} mm wire groove")[0]

p, tm = meshes["M"]
imgs["M_back"] = render(split_numerals(p, tm), IMG / "M_iso_back_lift_kerf.png", (-0.9, 1.35, 0.8), "M back: 1.2 mm lift kerf (tie the coil through it, then lift each turn out)")[0]
# top view (index ring + numbering direction)
p, tm = meshes["M"]
imgs["M_top"] = render(split_numerals(p, tm), IMG / "M_top.png", (0, -0.001, 1), "M top: 9 at the groove start, 1-8 clockwise (CW jig)", up=(0, 1, 0))[0]

# numerals close-up: notch 9 and neighbours, looking down from the front
for s in ("S", "L"):
    p, tm = meshes[s]
    R = p.base_od / 2 + p.ring_w / 2
    tgt = np.array([0, -R + p.ring_w * 1.2, p.ring_h])
    imgs[f"{s}_numerals"] = render(split_numerals(p, tm), IMG / f"{s}_index_ring_closeup.png", (0.0, -0.75, 1.0),
                                   f"{s} index ring close-up (numeral height {p.numeral_h} mm, stroke {p.stroke} mm, raised {p.numeral_raise} mm)",
                                   target=tgt, mag=0.5 * (p.base_od / 2 + p.ring_w), size=(1000, 700))[0]
p, tm = meshes["M"]
imgs["M_bottom"] = render([(tm, JIG)], IMG / "M_bottom.png", (0.45, -0.6, -1), "M bottom: flat bed face, 1/4 in hex socket (spin on a hex bit)", mag=55)[0]

# lineup with scale (orthographic side view, all on one ground line)
gap = 25.0; x = 0.0; items = []; centers = []
for s in F.SIZES:
    p, tm = meshes[s]
    R = p.base_od / 2 + p.ring_w
    x += R
    items += [(m.copy().apply_translation((x, 0, 0)), col) for m, col in split_numerals(p, tm)]; centers.append((s, x, p)); x += R + gap
allm = trimesh.util.concatenate([m for m, _ in items]); b = allm.bounds
size = (1800, 800); W = b[1][0] - b[0][0]
mag = max(W * size[1] / size[0] / 2 * 1.08, 95.0)
tgt = np.array([(b[0][0] + b[1][0]) / 2, 0, 75.0])
path, mag = render(items, IMG / "lineup_all_sizes.png", (0, -1, 0), "", size=size, target=tgt, mag=mag)
im = Image.open(path); dr = ImageDraw.Draw(im)
pxmm = size[1] / (2 * mag)
X = lambda xm: size[0] / 2 + (xm - tgt[0]) * pxmm
Z = lambda zm: size[1] / 2 - (zm - tgt[2]) * pxmm
y0 = Z(0) + 28
x0 = X(b[0][0]); dr.line([(x0, y0), (X(b[0][0] + 100), y0)], fill=(0, 0, 0), width=3)
for k in range(11):
    xx = X(b[0][0] + 10 * k); dr.line([(xx, y0 - (10 if k % 5 == 0 else 5)), (xx, y0)], fill=(0, 0, 0), width=2)
dr.text((x0, y0 + 6), "100 mm", fill=(0, 0, 0), font=FONT_S)
for s, xc, p in centers:
    dr.text((X(xc) - 40, Z(p.height) - 48), f"{s}", fill=(0, 0, 0), font=FONT)
    dr.text((X(xc) - 70, Z(p.height) - 26), f"{p.base_od:.4g} x {p.height:g} mm", fill=(40, 40, 40), font=FONT_S)
dr.text((14, 12), "Fibonacci cone jigs S / M / L / XL (2.0 mm groove), orthographic, true relative scale", fill=(0, 0, 0), font=FONT)
im.save(path); imgs["lineup"] = path

order = ["lineup", "S_iso_wound", "M_iso_wound", "L_iso_wound", "XL_iso_wound", "S_side", "M_side", "L_side", "XL_side",
         "M_top", "M_back", "M_bottom", "S_numerals", "L_numerals", "M_iso_CCW", "L_2.5", "L_3.2", "S_iso", "M_iso", "L_iso", "XL_iso"]
thumbs = []
for k in order:
    im = Image.open(imgs[k]).convert("RGB"); im.thumbnail((600, 600)); tp = IMG / f"_thumb_{k}.png"; im.save(tp); thumbs.append(tp)
board(thumbs, IMG / "contact_sheet.png", "Fibonacci cone coil-winding jigs v1: renders", cols=4)
for tp in thumbs: tp.unlink()

# ---------------- dimensions
dims = {}
for s in F.SIZES:
    rows = {}
    for w in F.WIRES:
        r = summary[f"fibcone_{s}_{w:.1f}mm_CW.stl"]["report"]
        rows[f"{w:.1f}mm"] = dict(turns=r["turns"], first_pitch_mm=r["first_pitch_mm"], pitches_axial_mm_top_to_base=r["pitches_axial_mm_top_to_base"],
                                 groove_seat_dia_mm=r["groove_seat_dia_mm"], groove_depth_mm=r["groove_depth_mm"], min_ridge_mm=r["min_ridge_mm"],
                                 wire_length_mm=r["wire_length_mm"])
    r = summary[f"fibcone_{s}_2.0mm_CW.stl"]["report"]
    dims[s] = dict(base_od_mm=r["base_od_mm"], top_od_mm=r["top_od_mm"], height_mm=r["height_mm"], mean_diameter_mm=r["mean_diameter_mm"],
                   plinth_od_mm=r["plinth_od_mm"], plinth_h_mm=r["plinth_h_mm"], half_angle_deg=r["half_angle_deg"],
                   cubit_mapping=r["cubit"], bbox_mm=summary[f"fibcone_{s}_2.0mm_CW.stl"]["verify"]["bbox_mm"], grooves=rows)
(OUT / "dimensions.json").write_text(json.dumps(dims, indent=1))
(OUT / "build_summary.json").write_text(json.dumps(summary, indent=1))
md = ["# Fibonacci cone coil-winding jigs v1 - dimensions", "", "Royal cubit 523.6 mm, halving fractions only. Height = overall (plinth included). "
      "Pitch = axial rise per turn, top turn first, x1.618 per turn (last value = partial bottom turn).", "",
      "| Size | Base OD | Top OD | Height | Mean dia | Plinth OD | Cubit mapping |", "|---|---|---|---|---|---|---|"]
for s, d in dims.items():
    md.append(f"| {s} | {d['base_od_mm']} | {d['top_od_mm']} | {d['height_mm']} | {d['mean_diameter_mm']} | {d['plinth_od_mm']} | "
              + "; ".join(f"{k} = {v}" for k, v in d["cubit_mapping"].items()) + " |")
md += ["", "| Size | Wire | Seat x depth | Turns | Pitches (mm, top to base) | Min ridge | Wire length |", "|---|---|---|---|---|---|---|"]
for s, d in dims.items():
    for w, g in d["grooves"].items():
        md.append(f"| {s} | {w} | {g['groove_seat_dia_mm']} x {g['groove_depth_mm']} | {g['turns']} | {', '.join(map(str, g['pitches_axial_mm_top_to_base']))} | {g['min_ridge_mm']} | {g['wire_length_mm']} |")
(OUT / "dimensions.md").write_text("\n".join(md) + "\n")

# ---------------- bundles (< 24 MB each)
LIMIT = 24e6
def zipit(name, paths):
    z = OUT / name
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for q in paths: zf.write(q, q.relative_to(OUT))
        for q in (OUT / "dimensions.md", OUT / "dimensions.json"): zf.write(q, q.name)
    assert z.stat().st_size < LIMIT, (name, z.stat().st_size)
    return z
zips = []
for s in F.SIZES:
    zips.append(zipit(f"fibcone_{s}_all_grooves.zip", sorted(STL.glob(f"fibcone_{s}_*.stl"))))
three = [q for q in sorted(STL.glob("*.stl")) if q.name.split("_")[1] in ("S", "M", "L")]
zips.append(zipit("fibcone_set3_S_M_L.zip", three)) if sum(q.stat().st_size for q in three) < 60e6 else None
zips.append(zipit("fibcone_renders.zip", sorted(IMG.glob("*.png"))))
print(json.dumps({z.name: round(z.stat().st_size / 1e6, 2) for z in zips}, indent=1))
