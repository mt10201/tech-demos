"""Paddle-wheel speedboat: watertight single bodies, fits, small-parts sizes, float/stability, band model, v1/v2 drives."""
import numpy as np
import pytest
import trimesh

import paddle_boat as B

V1 = B.BoatParams(drive="v1", band_span=65.0)


@pytest.fixture(scope="module")
def default_build():
    q, out, lay = B.build(B.DEFAULT)
    return q, out, lay, B.verify(q, out, lay), B.float_check(q, out, lay)


def test_default_is_v2():
    assert B.DEFAULT.drive == "v2" and B.DEFAULT.band_span == 68.0


def test_parts_watertight_single_body(default_build):
    q, out, lay, ver, fl = default_build
    for k in ("hull", "axle", "wheel_6paddle", "wheel_8paddle"):
        assert ver[k]["ok"], (k, ver[k])
        assert ver[k]["bodies"] == 1 and ver[k]["watertight"]


def test_fits(default_build):
    q, out, lay, ver, fl = default_build
    f = ver["fit"]
    assert f["ok"], f
    assert f["wheel_to_hull_mm"] == pytest.approx(q.wheel_gap, abs=0.3)
    assert f["slot_mouth_mm"] < q.axle_d
    assert f["wound_band_envelope_gap_to_hull_mm"] >= 0.5
    assert f["post_head_to_front_wall_gap_mm"] >= 4.5 and f["cockpit_front_wall_x_mm"] == 39.5
    assert f["roundel_on_flat_side"] and f["roundel_back_fused"] and f["roundel_centre_x_mm"] == 10.0
    assert f["hub_to_channel_wall_each_side_mm"] >= 2.0


def test_float_and_stability(default_build):
    q, out, lay, ver, fl = default_build
    assert fl["roll_stable"] and fl["pitch_stable"]
    assert -4.0 <= fl["trim_deg"] <= 0.5            # level to slightly bow-up
    assert 8.0 <= fl["paddle_tip_submersion_mm"] <= 12.0
    assert fl["freeboard_mid_mm"] > 8.0


def test_axle_size_and_hub(default_build):
    q, out, lay, ver, fl = default_build
    assert lay["axle_len"] > 65.2 and q.axle_d >= 6.0
    assert q.hub_d <= 10.0
    assert ver["hull"]["size_mm"][0] == pytest.approx(130.0, abs=0.5)
    ext = out["axle"].extents
    assert ext[0] == pytest.approx(lay["axle_len"], abs=0.1) and ext[1] == pytest.approx(q.hub_d, abs=0.1)


def test_axle_slot_is_open_and_hook_present(default_build):
    """A ray along the fore-aft slot axis passes through the hub; a ray beside the slot is blocked."""
    q, out, lay, ver, fl = default_build
    ax = out["axle"]
    cx = ax.bounds.mean(0)[0]
    z_mid = 0.7 * lay["r"] + 0.2 + 0.5            # axis height + slot offset, in the print frame
    y_c = ax.bounds.mean(0)[1]
    ray = trimesh.ray.ray_triangle.RayMeshIntersector(ax)
    through = ray.intersects_any([[cx, y_c - 8, z_mid]], [[0, 1, 0]])
    side = ray.intersects_any([[cx + 3.4, y_c - 8, z_mid]], [[0, 1, 0]])        # 3.4 mm along the hub, past the 2.5 slot half-length
    assert not through[0] and side[0]
    top = ax.bounds[1, 2]
    assert top > 0.7 * lay["r"] + q.hub_d / 2 + 2.0   # the hook stands proud of the hub


def test_v2_band_model():
    r = B.band_recommendation(B.DEFAULT)
    assert r["recommended"] in ("#32", "#33")
    assert r["best"]["twist_turns"] >= 15.0
    assert r["best"]["twist_turns"] > r["v1_baseline"]["twist_turns"]
    assert r["best"]["wrap_turns"] >= r["v1_baseline"]["wrap_turns"]
    assert all(row["pull_N_at_4x"] > 0 for row in r["table"])


def test_middle_hook_H_removed(default_build):
    q, out, lay, ver, fl = default_build
    assert not ({'x_H', 'y_H', 'H_r'} & set(lay)) and 'hook_H_to_wound_envelope_mm' not in ver['fit']
    # nothing stands in the trench between the axle pit and the post: rays straight down the centre and 3 mm to port
    hull = out['hull']
    xs = np.linspace(lay['x_ax'] + lay['wind_r'] + 3.5, lay['pocket'][0] - 1.0, 25)
    for y in (0.0, -3.0, 3.0):
        z = hull.ray.intersects_location([[x, y, 60.0] for x in xs], [[0, 0, -1]] * len(xs), multiple_hits=False)[0][:, 2]
        assert np.all(z < lay['z_trench'] + 0.05), (y, z)


def test_band_path_clear_of_hull(default_build):
    q, out, lay, ver, fl = default_build
    pts = B._band_path_v2(lay, wound=False)
    assert pts[:, 0].max() > lay["x_post"] and pts[:, 0].min() >= lay["x_ax"] - 1


@pytest.mark.parametrize("bad", [B.BoatParams(race_number="ABC"), B.BoatParams(band_span=95.0), B.BoatParams(paddle_depth=22.0),
                                 B.BoatParams(hub_d=7.5), B.BoatParams(drive="v3")])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        B.validate(bad)


def test_v1_still_builds():
    q, out, lay = B.build(V1)
    ver = B.verify(q, out, lay)
    assert all(ver[k]["ok"] for k in ("hull", "axle", "wheel_6paddle", "wheel_8paddle")) and ver["fit"]["ok"]
    assert lay["drive"] == "v1"


def test_v2_variant_builds():
    q, out, lay = B.build(B.BoatParams(hull_length=115, wheel_d=44, band_span=60, race_number="10", bow_loop=False, paddles=6,
                                       hub_d=9.0, hub_len=8.0, wound_r=13.0))
    ver = B.verify(q, out, lay)
    assert all(ver[k]["ok"] for k in ("hull", "axle", "wheel_6paddle", "wheel_8paddle")) and ver["fit"]["ok"]
