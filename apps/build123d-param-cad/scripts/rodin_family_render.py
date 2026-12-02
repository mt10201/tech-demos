"""Off-screen pyrender helpers for scripts/build_rodin_family.py (orthographic, two directional lights)."""
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np, trimesh, pyrender
from PIL import Image, ImageDraw, ImageFont
import rodin_family as F
from moai_render import look_at

FONT = ImageFont.truetype(F.FONT, 28)
FONT_S = ImageFont.truetype(F.FONT, 20)
_R = {}
def render(items, path, direction, title="", size=(1000, 900), target=None, mag=None, up=(0, 0, 1), bg=(0.95, 0.94, 0.92)):
    allm = trimesh.util.concatenate([m for m, _ in items])
    target = allm.bounds.mean(0) if target is None else np.asarray(target, float)
    mag = mag or 0.62 * np.ptp(allm.bounds, 0).max()
    if size not in _R:
        _R[size] = pyrender.OffscreenRenderer(*size)
    sc = pyrender.Scene(bg_color=[*bg, 1], ambient_light=[0.25] * 3)
    for m, col in items:
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*col, 1], metallicFactor=0.15, roughnessFactor=0.6)
        sc.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    sc.add(pyrender.OrthographicCamera(xmag=mag * size[0] / size[1], ymag=mag, znear=1, zfar=5000),
           pose=look_at(target + d * 1500, target, up))
    sc.add(pyrender.DirectionalLight(intensity=3.2), pose=look_at(target + 800 * (d + np.array([0.5, -0.2, 0.9])), target))
    sc.add(pyrender.DirectionalLight(intensity=1.3), pose=look_at(target + 800 * (d + np.array([-0.7, 0.3, -0.1])), target))
    col, _ = _R[size].render(sc)
    im = Image.fromarray(col)
    if title:
        ImageDraw.Draw(im).text((16, 12), title, fill=(20, 20, 20), font=FONT)
    im.save(path)
    return dict(path=path, mag=mag, size=size)

def shifted(tm, dx=0, dy=0, dz=0):
    m = tm.copy(); m.apply_translation((dx, dy, dz)); return m

