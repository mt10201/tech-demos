"""Build the chestahedron drill-rod pieces (flat + rounded, 50 mm edge), verify and render.
Usage: build_chestahedron.py [OUT]   default OUT = /workspace/exports/chestahedron_drill_rod"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import pyrender  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import chestahedron as C  # noqa: E402
from moai_render import look_at  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/exports/chestahedron_drill_rod")
OUT.mkdir(parents=True, exist_ok=True)
_R = {}


def render(items, path, direction, title="", size=(900, 800), mag=None, up=(0, 0, 1)):
    allm = trimesh.util.concatenate([m for m, _ in items])
    target = allm.bounds.mean(0)
    mag = mag or 0.62 * np.ptp(allm.bounds, 0).max()
    if size not in _R:
        _R[size] = pyrender.OffscreenRenderer(*size)
    sc = pyrender.Scene(bg_color=[0.93, 0.94, 0.96, 1], ambient_light=[0.3] * 3)
    for m, col in items:
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*col, 1], metallicFactor=0.0, roughnessFactor=0.7)
        sc.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    sc.add(pyrender.OrthographicCamera(xmag=mag * size[0] / size[1], ymag=mag, znear=1, zfar=3000),
           pose=look_at(target + d * 900, target, up))
    sc.add(pyrender.DirectionalLight(intensity=3.0), pose=look_at(target + 600 * (d + np.array([0.4, 0.2, 0.7])), target, up))
    sc.add(pyrender.DirectionalLight(intensity=1.2), pose=look_at(target + 600 * (d + np.array([-0.6, 0, -0.2])), target, up))
    c, _ = _R[size].render(sc)
    im = Image.fromarray(c); ImageDraw.Draw(im).text((10, 10), title, fill=(0, 0, 0)); im.save(path)
    return im


def half(tm, normal):
    return tm.slice_plane([0, 0, 0], normal, cap=True)


summary = {"geometry_check_unit": C.geometry_check(1.0)}
COL = {"flat": (0.25, 0.45, 0.75), "rounded": (0.30, 0.62, 0.55)}
previews = {}
for version in C.VERSIONS:
    p = C.ChestaParams(version=version)
    tm, info = C.build(p)
    stl = OUT / f"chestahedron_{version}_50mm.stl"
    tm.export(stl)
    files = {"stl": str(stl)}
    if version == "flat":
        step = OUT / "chestahedron_flat_50mm.step"
        step.write_bytes(C.step_bytes(p))
        files["step"] = str(step)
        s = C.b3d_solid(p)
        summary["flat_step_brep"] = dict(solids=len(s.solids()), valid=bool(s.is_valid), volume_mm3=round(s.volume, 1),
                                         faces=len(s.faces()))
    re = trimesh.load(stl)
    v = C.verify(p, re, info)
    if version == "rounded":
        v["contains_flat_solid"] = C.contains_flat(p)
    v["files"] = files
    v["report"] = C.report(p)
    summary[version] = v
    a = render([(re, COL[version])], OUT / f"preview_{version}_iso.png", (1.2, -1.4, 0.9),
               f"Chestahedron {version}, 50 mm edge: {v['bbox_mm'][0]} x {v['bbox_mm'][1]} x {v['height_mm']} mm")
    b = render([(half(re, (0, 1, 0)), COL[version])], OUT / f"preview_{version}_section.png", (0, -1, 0.05),
               f"{version}: cutaway - 6.5 mm bore, base hex nut pocket 10.3 AF x 5.5 deep, apex flat")
    c = render([(re, COL[version])], OUT / f"preview_{version}_bottom.png", (0.6, -0.8, -1.0),
               f"{version}: base with recessed hex pocket for M6 nut")
    w, h = a.size
    board = Image.new("RGB", (w * 3, h), "white")
    for i, im in enumerate((a, b, c)):
        board.paste(im, (i * w, 0))
    board.save(OUT / f"preview_{version}.png")
    previews[version] = str(OUT / f"preview_{version}.png")

# quarter-inch rod option check
p = C.ChestaParams(bore_d=6.6)
tm, info = C.build(p)
summary["flat_bore_6p6_option"] = {k: C.verify(p, tm, info)[k] for k in ("bore_d_mm", "watertight", "shells", "ok")}
summary["previews"] = previews
(OUT / "verification.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: summary[k] for k in ("flat", "rounded", "flat_step_brep", "flat_bore_6p6_option")}, indent=1))
