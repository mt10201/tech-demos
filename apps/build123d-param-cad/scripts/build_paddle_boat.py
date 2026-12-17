"""Build the rubber-band paddle-wheel speedboat: STLs, verification JSON, float check, renders, README.
Usage: build_paddle_boat.py [OUT] [drive]   drive v2 (default, grip axle + single-strand U-path -> /workspace/exports/paddle_boat_v2)
                                            or v1 (draped band; pass an explicit OUT, never the v1 folder of record)"""
import os, json, sys, math
from pathlib import Path
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, trimesh, pyrender
from PIL import Image, ImageDraw
import paddle_boat as B
from moai_render import look_at, board

DRIVE = sys.argv[2] if len(sys.argv) > 2 else "v2"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/exports/paddle_boat_v2"); OUT.mkdir(parents=True, exist_ok=True)
SH = OUT / "screenshots"; SH.mkdir(exist_ok=True)
HULL, WHEEL, AXLE, BAND, WATER = (0.85, 0.16, 0.14), (0.98, 0.80, 0.10), (0.25, 0.25, 0.28), (0.95, 0.55, 0.15), (0.30, 0.60, 0.95)
_R = {}


def render(items, path, direction, title="", size=(1000, 760), target=None, mag=None, up=(0, 0, 1)):
    allm = trimesh.util.concatenate([m for m, *_ in items])
    target = allm.bounds.mean(0) if target is None else np.asarray(target)
    mag = mag or 0.6 * np.ptp(allm.bounds, 0).max()
    if size not in _R: _R[size] = pyrender.OffscreenRenderer(*size)
    sc = pyrender.Scene(bg_color=[0.94, 0.95, 0.97, 1], ambient_light=[0.3] * 3)
    for it in items:
        m, col = it[0], it[1]
        alpha = it[2] if len(it) > 2 else 1.0
        mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[*col, alpha], metallicFactor=0.0, roughnessFactor=0.6,
                                                 alphaMode="BLEND" if alpha < 1 else "OPAQUE")
        sc.add(pyrender.Mesh.from_trimesh(m, material=mat, smooth=False))
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    sc.add(pyrender.OrthographicCamera(xmag=mag * size[0] / size[1], ymag=mag, znear=1, zfar=3000), pose=look_at(target + d * 900, target, up))
    sc.add(pyrender.DirectionalLight(intensity=3.0), pose=look_at(target + 600 * (d + np.array([0.4, 0.2, 0.7])), target, up))
    sc.add(pyrender.DirectionalLight(intensity=1.2), pose=look_at(target + 600 * (d + np.array([-0.6, 0, -0.2])), target, up))
    c, _ = _R[size].render(sc, flags=pyrender.RenderFlags.RGBA)
    im = Image.fromarray(c).convert("RGB"); ImageDraw.Draw(im).text((12, 10), title, fill=(0, 0, 0)); im.save(path)
    return str(path)


def main():
    q, out, lay = B.build(B.BoatParams(drive=DRIVE, band_span=B.DEFAULT.band_span if DRIVE == "v2" else 65.0))
    fl = B.float_check(q, out, lay)
    ver = B.verify(q, out, lay)
    band = B.band_recommendation(q, lay)
    rep = B.report(q, lay)
    files = {"hull": "paddle_boat_hull.stl", "axle": "paddle_boat_axle.stl",
             "wheel_6paddle": "paddle_boat_wheel_6paddle.stl", "wheel_8paddle": "paddle_boat_wheel_8paddle.stl"}
    for k, fn in files.items():
        out[k].export(OUT / fn)
        re = trimesh.load(OUT / fn)                      # re-check the file on disk
        ver[k]["reloaded"] = dict(watertight=bool(re.is_watertight), bodies=len(re.split(only_watertight=False)),
                                  volume_cm3=round(float(re.volume) / 1000, 3))
    A = B.assembled(out, lay)
    bm = B.band_mesh(lay)
    asm = [(A["hull"], HULL), (A["axle"], AXLE), (A["wheel_L"], WHEEL), (A["wheel_R"], WHEEL), (bm, BAND)]
    shots = []
    shots.append(render(asm, SH / "01_assembled_iso.png", (1.0, -1.25, 0.9), "Paddle-wheel speedboat - assembled (iso, band shown orange)"))
    shots.append(render(asm, SH / "02_assembled_iso_rear.png", (-1.1, 1.0, 0.9), "Assembled - rear 3/4"))
    shots.append(render(asm, SH / "03_top_U_path.png", (0, 0, 1), "Top: single-strand loop - axle hub hook -> front turning post -> back to axle", up=(1, 0, 0)))
    ax_c = np.array([lay["x_ax"], 0.0, lay["z_ax"]])
    bw = B.band_mesh(lay, wound=True)
    wasm = [(A["hull"], HULL), (A["axle"], AXLE), (A["wheel_L"], WHEEL), (A["wheel_R"], WHEEL), (bw, BAND, 0.55)]
    shots.append(render(wasm, SH / "06_wound_band_envelope.png", (1.0, -1.25, 0.9), "Fully wound band envelope (wrap-mode worst case, r = %.0f mm) and strand paths" % lay["wind_r"]))
    shots.append(render([(A["axle"], AXLE), (A["hull"], HULL, 0.25)], SH / "07_axle_slot_hook_closeup.png", (-0.9, -0.6, 0.75),
                        "Axle hub: through slot (axis fore-aft) + mushroom hook on top; sits between the slot cheeks", target=ax_c, mag=16))
    shots.append(render([(out["axle"], AXLE)], SH / "08_axle_hub_print_closeup.png", (0.55, -1.0, 0.7),
                        "Axle hub as printed (lying on its flat): slot with peaked roof, hook on top", target=out["axle"].bounds.mean(0), mag=16))
    shots.append(render([(A["hull"], HULL), (A["axle"], AXLE)], SH / "09_stern_hub_in_channel.png", (-1.2, -0.7, 0.9),
                        "Stern: axle hub in the band pit between the snap-slot cheeks", target=ax_c, mag=28))
    # floating pose + water
    T = trimesh.transformations.rotation_matrix(fl["_theta"], [0, 1, 0], point=fl["_CG"])
    fz = []
    for m, col in asm:
        c = m.copy(); c.apply_transform(T); fz.append((c, col))
    zw = fl["_zw"]
    water = trimesh.creation.box(extents=[220, 160, 30]); water.apply_translation((0, 0, zw - 15))
    wl_view = fz + [(water, WATER, 0.45)]
    shots.append(render(wl_view, SH / "04_waterline_side.png", (0, -1, 0.0001),
                        f"Floating in fresh water: draft {fl['draft_mean_mm']} mm mid, trim {abs(fl['trim_deg'])} deg {fl['trim_note']}, "
                        f"paddles {fl['paddle_tip_submersion_mm']} mm deep, GM roll {fl['GM_roll_mm']} mm",
                        target=(0, 0, zw + 8), mag=60))
    shots.append(render(wl_view, SH / "05_waterline_iso.png", (1.0, -1.3, 0.55), "Floating (iso)", target=(0, 0, zw + 5), mag=70))
    # parts as printed
    shots.append(render([(out["hull"], HULL)], SH / "10_hull_print.png", (1.0, -1.2, 1.0), "Hull - print as shown (flat bottom on bed, no supports)"))
    shots.append(render([(out["hull"], HULL)], SH / "11_hull_side.png", (0, -1, 0.0001), "Hull - port side (race number roundel, speed stripe, raked bow)"))
    shots.append(render([(out["axle"], AXLE)], SH / "12_axle_print.png", (0.6, -1.0, 0.8), "Axle - print lying on its flat"))
    shots.append(render([(out["wheel_8paddle"], WHEEL)], SH / "13_wheel_8paddle.png", (0.5, -0.8, 1.2), "Wheel, 8 paddles - print 2, flat on bed"))
    shots.append(render([(out["wheel_6paddle"], WHEEL)], SH / "14_wheel_6paddle.png", (0.5, -0.8, 1.2), "Wheel, 6 paddles - print 2, flat on bed"))
    board(shots[:4], SH / "00_overview.png", "Paddle-wheel speedboat v1 (CapelDesigns original)", cols=2)
    summary = dict(params=B.params_dict(q), report=rep, float={k: v for k, v in fl.items() if not k.startswith("_")},
                   verify=ver, band=band, files=list(files.values()), model_notes=dict(
                       G_rubber_MPa=B.G_RUBBER, lam_max=B.LAM_MAX, paddle_slip=B.SLIP,
                       wrap_mode="legs lay onto the hub in layers; wound radius grows every turn (conservative lower bound)",
                       twist_mode="grip makes the two legs twist into a rope (rubber-motor mode); optimistic: stop at first supercoil"))
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(dict(report=rep, float=summary["float"], band={k: v for k, v in band.items() if k != "table"}), default=float))
    for r in band["table"]:
        print(r)
    print(json.dumps({k: v for k, v in ver.items()}, default=float))
    print("\n".join(shots))


if __name__ == "__main__":
    main()
