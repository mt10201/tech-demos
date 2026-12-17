"""Build the chestahedron with integral round shank (flat + rounded, 50 mm edge, 10 mm x 90 mm shank), verify, render.
Usage: build_chestahedron.py [OUT]   default OUT = /workspace/exports/chestahedron_shank"""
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

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/exports/chestahedron_shank")
OUT.mkdir(parents=True, exist_ok=True)
_R = {}


def render(items, path, direction, title="", size=(900, 1100), mag=None, up=(0, 0, 1)):
    allm = trimesh.util.concatenate([m for m, _ in items])
    target = allm.bounds.mean(0)
    mag = mag or 0.58 * max(np.ptp(allm.bounds, 0)[2], np.ptp(allm.bounds, 0)[0] * size[1] / size[0])
    if size not in _R:
        _R[size] = pyrender.OffscreenRenderer(*size)
    sc = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.55] * 3)
    for m, col in items:
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*col, 1], metallicFactor=0.0, roughnessFactor=0.6)
        sc.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    sc.add(pyrender.OrthographicCamera(xmag=mag * size[0] / size[1], ymag=mag, znear=1, zfar=3000),
           pose=look_at(target + d * 900, target, up))
    sc.add(pyrender.DirectionalLight(intensity=3.2), pose=look_at(target + 600 * (d + np.array([0.4, 0.2, 0.7])), target, up))
    sc.add(pyrender.DirectionalLight(intensity=1.6), pose=look_at(target + 600 * (d + np.array([-0.6, 0, -0.2])), target, up))
    c, _ = _R[size].render(sc)
    im = Image.fromarray(c)
    ImageDraw.Draw(im).text((10, 10), title, fill=(0, 0, 0))
    im.save(path)
    return im


def closeup(tm, path, title):
    """Junction of shank and body, seen from the side."""
    H = C.UNIT_HEIGHT * 50
    part = tm.slice_plane([0, 0, H - 25], [0, 0, 1], cap=True)
    allm = part
    target = np.array([0, 0, H - 10])
    size = (900, 800)
    if size not in _R:
        _R[size] = pyrender.OffscreenRenderer(*size)
    sc = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.55] * 3)
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.45, 0.68, 0.95, 1], roughnessFactor=0.6)
    sc.add(pyrender.Mesh.from_trimesh(allm, material=mat, smooth=False))
    d = np.array([1.0, -1.2, 0.35]); d /= np.linalg.norm(d)
    sc.add(pyrender.OrthographicCamera(xmag=26 * size[0] / size[1], ymag=26, znear=1, zfar=3000),
           pose=look_at(target + d * 900, target))
    sc.add(pyrender.DirectionalLight(intensity=3.2), pose=look_at(target + 600 * (d + np.array([0.4, 0.2, 0.7])), target))
    c, _ = _R[size].render(sc)
    im = Image.fromarray(c); ImageDraw.Draw(im).text((10, 10), title, fill=(0, 0, 0)); im.save(path)
    return im


summary = {"geometry_check_unit": C.geometry_check(1.0)}
COL = {"flat": (0.45, 0.68, 0.95), "rounded": (0.45, 0.80, 0.72)}
for version in C.VERSIONS:
    p = C.ChestaParams(version=version)
    tm, info = C.build(p)
    stl = OUT / f"chestahedron_{version}_50mm_shank10.stl"
    tm.export(stl)
    files = {"stl": str(stl)}
    if version == "flat":
        step = OUT / "chestahedron_flat_50mm_shank10.step"
        step.write_bytes(C.step_bytes(p))
        files["step"] = str(step)
        s = C.b3d_solid(p)
        summary["flat_step_brep"] = dict(solids=len(s.solids()), valid=bool(s.is_valid), volume_mm3=round(s.volume, 1),
                                         faces=len(s.faces()))
    re = trimesh.load(stl)
    v = C.verify(p, re, info)
    if version == "rounded":
        v["contains_flat_solid"] = C.contains_flat(p)
    # genus / voids double-check with manifold
    man = C._man(np.asarray(re.vertices), np.asarray(re.faces))
    v["manifold_genus"] = int(man.genus())
    v["files"] = files
    summary[version] = v
    a = render([(re, COL[version])], OUT / f"preview_{version}_iso.png", (1.2, -1.4, 0.6),
               f"Chestahedron {version}, 50 mm edge, shank 10 x 90: {v['bbox_mm'][0]} x {v['bbox_mm'][1]} x {v['total_height_mm']} mm")
    b = render([(re, COL[version])], OUT / f"preview_{version}_front.png", (0, -1, 0.05), f"{version}: front view, base down, shank up")
    c = closeup(re, OUT / f"preview_{version}_junction.png", f"{version}: shank-to-apex junction" + (" (1 mm fillet)" if version == "flat" else ""))
    h = a.size[1]
    b2 = b.resize((int(b.size[0] * h / b.size[1]), h))
    c2 = c.resize((int(c.size[0] * h / c.size[1]), h))
    board = Image.new("RGB", (a.size[0] + b2.size[0] + c2.size[0], h), "white")
    board.paste(a, (0, 0)); board.paste(b2, (a.size[0], 0)); board.paste(c2, (a.size[0] + b2.size[0], 0))
    board.save(OUT / f"preview_{version}.png")

p = C.ChestaParams(edge=90.0, shank_len=150.0)
tm, info = C.build(p)
summary["edge90_shank150_capped"] = dict(total_height_mm=round(float(tm.extents[2]), 2), **{k: info[k] for k in ("shank_len", "shank_len_capped")})
(OUT / "verification.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: summary[k] for k in ("flat", "rounded", "flat_step_brep", "edge90_shank150_capped")}, indent=1))
