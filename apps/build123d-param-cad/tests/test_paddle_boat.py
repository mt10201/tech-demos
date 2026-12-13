"""Paddle-wheel speedboat: watertight single bodies, fits, small-parts sizes, float/stability, band pick."""
import pytest

import paddle_boat as B


@pytest.fixture(scope="module")
def default_build():
    q, out, lay = B.build(B.DEFAULT)
    return q, out, lay, B.verify(q, out, lay), B.float_check(q, out, lay)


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


def test_float_and_stability(default_build):
    q, out, lay, ver, fl = default_build
    assert fl["roll_stable"] and fl["pitch_stable"]
    assert -4.0 <= fl["trim_deg"] <= 0.5            # level to slightly bow-up
    assert 8.0 <= fl["paddle_tip_submersion_mm"] <= 12.0
    assert fl["freeboard_mid_mm"] > 8.0


def test_axle_small_parts_and_size(default_build):
    q, out, lay, ver, fl = default_build
    assert lay["axle_len"] > 65.2 and q.axle_d >= 6.0
    assert ver["hull"]["size_mm"][0] == pytest.approx(130.0, abs=0.5)


def test_band_pick():
    assert B.band_recommendation(B.DEFAULT)["recommended"] == "#32"


@pytest.mark.parametrize("bad", [B.BoatParams(race_number="ABC"), B.BoatParams(band_span=95.0), B.BoatParams(paddle_depth=22.0)])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        B.validate(bad)


def test_variant_builds():
    q, out, lay = B.build(B.BoatParams(hull_length=115, wheel_d=44, band_span=58, race_number="10", bow_loop=False, paddles=6))
    ver = B.verify(q, out, lay)
    assert all(ver[k]["ok"] for k in ("hull", "axle", "wheel_6paddle", "wheel_8paddle")) and ver["fit"]["ok"]
