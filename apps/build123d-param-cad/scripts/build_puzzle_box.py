"""Build the 'Nine Gate' puzzle box v1 (main 130.9 + mini 65.45): STL + STEP per part, mechanism check, renders,
SOLUTION.md/.pdf, dimensions.md, PRINT_NOTES.md, zips (< 24 MB, python zipfile).
Usage: build_puzzle_box.py [OUT]   (default /workspace/exports/capeldesigns_puzzle_box/v1)"""
import os, sys, json, zipfile, time, math
from pathlib import Path
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, trimesh
from PIL import Image, ImageDraw, ImageFont
import puzzle_box as P

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/exports/capeldesigns_puzzle_box/v1")
assert "rodin_listing" not in str(OUT)
STL, STEP, IMG = OUT / "stl", OUT / "step", OUT / "renders"
for d in (STL, STEP, IMG): d.mkdir(parents=True, exist_ok=True)
SKIP_STEP = "--no-step" in sys.argv
COL = dict(shell=(0.20, 0.22, 0.25), left_panel=(0.33, 0.36, 0.40), front_panel=(0.33, 0.36, 0.40),
           dial=(0.80, 0.60, 0.28), bar=(0.78, 0.22, 0.18), drawer=(0.66, 0.47, 0.30))
try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 20); FONT_S = ImageFont.truetype("DejaVuSans.ttf", 15)
    FONT_B = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
except Exception:
    FONT = FONT_S = FONT_B = ImageFont.load_default()
_R = {}


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    f = target - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4); M[:3, 0] = s; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = eye
    return M


def render(items, path, direction, title="", size=(1000, 900), target=None, mag=None, up=(0, 0, 1), bg=(0.96, 0.95, 0.93), light=1.0):
    import pyrender
    allm = trimesh.util.concatenate([m for m, _ in items])
    target = allm.bounds.mean(0) if target is None else np.asarray(target, float)
    mag = mag or 0.58 * np.ptp(allm.bounds, 0).max()
    if size not in _R: _R[size] = pyrender.OffscreenRenderer(*size)
    sc = pyrender.Scene(bg_color=[*bg, 1], ambient_light=[0.25] * 3)
    for m, col in items:
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*col, 1], metallicFactor=0.1 if col == COL["dial"] else 0.0, roughnessFactor=0.55)
        sc.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    sc.add(pyrender.OrthographicCamera(xmag=mag * size[0] / size[1], ymag=mag, znear=1, zfar=6000), pose=look_at(target + d * 2000, target, up))
    sc.add(pyrender.DirectionalLight(intensity=3.2 * light), pose=look_at(target + 900 * (d + np.array([0.4, 0.3, 1.0])), target, up))
    sc.add(pyrender.DirectionalLight(intensity=1.2 * light), pose=look_at(target + 900 * (d + np.array([-0.8, 0.2, -0.1])), target, up))
    c, _ = _R[size].render(sc)
    im = Image.fromarray(c)
    if title:
        ImageDraw.Draw(im).text((16, 12), title, fill=(25, 25, 25), font=FONT)
    im.save(path)
    return path


NUM_COL, TICK_COL = (0.22, 0.14, 0.06), (0.88, 0.86, 0.80)


def split_colour(p, k, m):
    """Dial: dark raised numerals. Shell: light-filled engraved ticks on the top face."""
    st = P.stack(p)
    c = m.triangles_center
    if k == "dial":
        sel = c[:, 2] > st.z_top + 0.02
        col = NUM_COL
    elif k == "shell":
        r = np.hypot(c[:, 0] - p.cx, c[:, 1] - p.cy)
        sel = (c[:, 2] > p.S - p.line_d - 0.02) & (c[:, 2] < p.S - 0.02) & (r > st.r_cs_top + 0.2) & (r < st.r_cs_top + 12 * p.S / 130.9)
        col = TICK_COL
    else:
        return [(m, COL[k])]
    if not sel.any():
        return [(m, COL[k])]
    a = m.submesh([np.where(~sel)[0]], append=True); b = m.submesh([np.where(sel)[0]], append=True)
    return [(a, COL[k]), (b, col)]


def posed(p, meshes, s, parts=P.PART_ORDER, extra=None):
    out = []
    for k in parts:
        for m0, col in split_colour(p, k, meshes[k]):
            m = m0.copy(); m.apply_transform(P.pose(p, k, s))
            if extra and k in extra: m.apply_translation(extra[k])
            out.append((m, col))
    return out


def board(paths, out, title, cols=3, cell=(600, 540)):
    ims = [Image.open(x).convert("RGB") for x in paths]
    rows = math.ceil(len(ims) / cols)
    W, H = cols * cell[0], rows * cell[1] + 50
    B = Image.new("RGB", (W, H), (250, 249, 246)); dr = ImageDraw.Draw(B)
    dr.text((16, 12), title, fill=(20, 20, 20), font=FONT_B)
    for i, im in enumerate(ims):
        im.thumbnail(cell)
        B.paste(im, ((i % cols) * cell[0] + (cell[0] - im.width) // 2, 50 + (i // cols) * cell[1] + (cell[1] - im.height) // 2))
    B.save(out); return out


t0 = time.time()
summary = {}
ISO_FL = (-1.0, -1.35, 0.62)        # front-left, low: the "close-up side view"
for size, p in P.SIZES.items():
    st = P.stack(p)
    parts = P.build_parts(p)
    meshes, info = {}, {}
    for k in P.PART_ORDER:
        m = P.to_trimesh(parts[k], 0.02, 0.1)
        meshes[k] = m
        pm = P.print_mesh(p, k, m)
        f = STL / f"nine_gate_{size}_{k}.stl"
        pm.export(f)
        re = trimesh.load(f)
        chk = P.mesh_checks(re); chk.update(P.overhang_report(re))
        assert chk["ok"], (f.name, chk)
        info[k] = dict(file=f.name, bytes=f.stat().st_size, print_orientation=P.PRINT_NOTE[k], **chk)
        print(f.name, chk, flush=True)
    if not SKIP_STEP:
        import build123d as b
        rots = dict(shell=b.Pos(0, 0, p.S) * b.Rot(-90, 0, 0), left_panel=b.Rot(0, -90, 0), front_panel=b.Rot(90, 0, 0))
        asm = []
        for k in P.PART_ORDER:
            sh = parts[k]
            asm.append(sh)
            ps = rots.get(k, b.Pos(0, 0, 0)) * sh
            bb = ps.bounding_box()
            ps = b.Pos(-(bb.min.X + bb.max.X) / 2, -(bb.min.Y + bb.max.Y) / 2, -bb.min.Z) * ps
            b.export_step(ps, str(STEP / f"nine_gate_{size}_{k}.step"), unit=b.Unit.MM)
        b.export_step(b.Compound(asm), str(STEP / f"nine_gate_{size}_assembly_closed.step"), unit=b.Unit.MM)
    sim = P.mechanism_check(p, {k: P.to_trimesh(parts[k], 0.03, 0.12) for k in P.PART_ORDER}, fine=True)
    print(size, "mechanism ok:", sim["ok"], flush=True)
    assert sim["ok"], json.dumps(sim, indent=1)
    summary[size] = dict(report=P.report(p), stack={k: round(v, 4) for k, v in st.__dict__.items()}, parts=info, mechanism=sim,
                         params=P.params_dict(p))

    # ------------------------------------------------------------------ renders
    S = p.S
    tag = f"Nine Gate {size} - {p.S:g} mm cube (1/{4 if size == 'main' else 8} royal cubit), dial {p.dial_od:g} mm"
    s0 = P.State()
    render(posed(p, meshes, s0), IMG / f"{size}_assembled_side.png", ISO_FL, tag, mag=0.80 * S)
    render(posed(p, meshes, s0), IMG / f"{size}_assembled_side_right.png", (1.0, -1.1, 0.5), tag + " - front-right", mag=0.80 * S)
    render(posed(p, meshes, s0), IMG / f"{size}_left_side.png", (-1, 0, 0.12), tag + " - left side", mag=0.68 * S)
    ex = dict(left_panel=(-0.62 * S, 0.1 * S, 0.0), front_panel=(-0.25 * S, -0.85 * S, 0.0), dial=(0, 0, 0.62 * S),
              bar=(0.15 * S, -0.55 * S, 0.62 * S), drawer=(1.0 * S, -0.75 * S, -0.0 * S))
    render(posed(p, meshes, s0, extra=ex), IMG / f"{size}_exploded.png", (-1.0, -1.25, 0.75), tag + " - exploded (6 parts)", mag=1.5 * S, size=(1300, 1000))
    # dial top view
    render(posed(p, meshes, s0, parts=("shell", "dial")), IMG / f"{size}_dial_top.png", (0, -0.0001, 1), f"{size}: dial top - pointer at the front, reading 1",
           target=(p.cx, p.cy, S), mag=0.36 * S, up=(0, 1, 0), size=(900, 900), light=0.45)
    # mechanism (shell hidden)
    mech = P.State(left_lift=p.lift, psi=P.reading_to_psi(6), down=p.travel)
    render(posed(p, meshes, P.State(), parts=("left_panel", "front_panel", "dial", "bar", "drawer")), IMG / f"{size}_mechanism_locked.png",
           (0.85, 1.25, 0.8), f"{size}: hidden mechanism, LOCKED (shell hidden) - finger blocks tooth, bar in front-panel pocket", mag=0.75 * S)
    render(posed(p, meshes, mech, parts=("left_panel", "front_panel", "dial", "bar", "drawer")), IMG / f"{size}_mechanism_open.png",
           (0.85, 1.25, 0.8), f"{size}: after steps 1-2 (panel up, dial pressed at 6) - bar pulled back", mag=0.75 * S)
    # solution sequence
    seq = [("Closed", P.State()),
           ("1. Left panel up %g mm" % p.lift, P.State(left_lift=p.lift)),
           ("2. Dial 3, press, turn to 6", P.State(left_lift=p.lift, psi=P.reading_to_psi(6), down=p.travel)),
           ("3. Front panel slides right", P.State(left_lift=p.lift, psi=P.reading_to_psi(6), down=p.travel, front_dx=0.42 * S)),
           ("4. Drawer out", P.State(left_lift=p.lift, psi=P.reading_to_psi(6), down=p.travel, front_dx=1.6 * S, drawer_dy=0.6 * S)),
           ("Dial to 9: lifts off" + (" (secret pocket)" if p.pocket_r > 0 else ""),
            P.State(left_lift=p.lift, psi=P.reading_to_psi(9), down=p.travel, front_dx=1.6 * S, drawer_dy=0.6 * S, dial_lift=0.5 * S))]
    seq_files = []
    for i, (cap, s) in enumerate(seq):
        f = IMG / f"_{size}_seq{i}.png"
        render(posed(p, meshes, s), f, ISO_FL, cap, mag=0.98 * S, size=(800, 760), target=(0.55 * S, 0.25 * S, 0.62 * S))
        seq_files.append(f)
    board(seq_files, IMG / f"{size}_solution_sequence.png", f"Nine Gate ({size}) - solution sequence", cols=3, cell=(800, 760))
    for f in seq_files: f.unlink()
    # print layout views (each part as printed)
    pl = []
    for k in P.PART_ORDER:
        f = IMG / f"_{size}_print_{k}.png"
        render([(P.print_mesh(p, k, meshes[k]), COL[k])], f, (0.9, -1.2, 0.9), f"{P.PART_LABEL[k]} - as printed", size=(700, 640))
        pl.append(f)
    board(pl, IMG / f"{size}_print_orientation.png", f"Nine Gate ({size}) - print orientation (no supports)", cols=3, cell=(700, 640))
    for f in pl: f.unlink()

# contact sheet
sheet = [IMG / f"{s}_{v}.png" for s in P.SIZES for v in ("assembled_side", "exploded", "dial_top", "mechanism_locked", "mechanism_open", "left_side")]
board(sheet, IMG / "contact_sheet.png", "Nine Gate puzzle box v1 - main 130.9 mm and mini 65.45 mm", cols=4, cell=(560, 500))
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

import puzzle_box_docs as D
D.write_docs(OUT, summary)
# ------------------------------------------------------------------ zips (python zipfile, < 24 MB each)
def zipit(name, files):
    z = OUT / name
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in files:
            zf.write(f, f.relative_to(OUT))
    mb = z.stat().st_size / 1e6
    print(name, f"{mb:.1f} MB"); assert mb < 24, name
    return z
docs = [OUT / n for n in ("SOLUTION.md", "SOLUTION.pdf", "dimensions.md", "PRINT_NOTES.md")]
for size in P.SIZES:
    zipit(f"nine_gate_v1_{size}_stl.zip", sorted(STL.glob(f"nine_gate_{size}_*.stl")) + docs +
          [IMG / f"{size}_{v}.png" for v in ("assembled_side", "exploded", "solution_sequence", "dial_top", "print_orientation")])
if not SKIP_STEP:
    zipit("nine_gate_v1_step.zip", sorted(STEP.glob("*.step")))
zipit("nine_gate_v1_renders.zip", sorted(IMG.glob("*.png")))
print("done", round(time.time() - t0, 1), "s")
