"""Fibonacci cone jig: cubit mapping, golden pitch, ridges, watertight single body, no steep overhangs, index ring."""
import math

import numpy as np
import pytest

import fib_cone_jig as F


def test_every_size_lands_on_a_halving_fraction_and_fits_bed():
    halving = [F.CUBIT / 2 ** k for k in range(1, 7)]
    for s in F.SIZES:
        p = F.size_params(s)
        dims = [p.base_od, p.top_od, (p.base_od + p.top_od) / 2, p.height]
        assert any(abs(d - f) < 1e-9 for d in dims for f in halving), s
        assert F.cubit_map(p)
        assert p.base_od + 2 * p.ring_w <= 225 and p.height <= 245


def test_only_halving_fractions_used():
    assert set(F.FRACTIONS) == {"1/2", "1/4", "1/8", "1/16", "1/32", "1/64"}
    assert F.FRACTIONS["1/8"] == pytest.approx(65.45) and F.FRACTIONS["1/64"] == pytest.approx(8.18125)


@pytest.mark.parametrize("w", F.WIRES)
def test_golden_pitch_and_ridges(w):
    p = F.size_params("L", w)
    h = F.solve(p)
    full = h.pitches[:int(h.turns)]
    assert full[0] == pytest.approx(max(1.6 * w, w + 0.3 + 0.9))
    for a, b in zip(full, full[1:]):
        assert b / a == pytest.approx(F.PHI, rel=1e-9)
    assert sum(h.pitches) == pytest.approx(h.z_end - h.z_start, rel=1e-9)
    r = F.report(p, h)
    assert r["min_ridge_mm"] >= F.MIN_RIDGE
    assert r["groove_seat_dia_mm"] == pytest.approx(w + 0.3)
    assert r["groove_depth_mm"] == pytest.approx(0.6 * w)


def test_helix_starts_at_notch_9_and_hand():
    for hand in F.HANDS:
        p = F.size_params("M", 2.0, hand)
        h = F.solve(p)
        a0, z0 = F.helix_point(p, h, 0.0)
        lab = dict((l, a) for l, a in F.index_layout(p))
        assert float(a0) == pytest.approx(lab[9])
        assert float(z0) == pytest.approx(h.z_start)
        a1, _ = F.helix_point(p, h, 0.1)
        # CW: angle decreases while climbing; label 1 lies in the winding direction
        sgn = -1 if hand == "CW" else 1
        assert np.sign(float(a1) - float(a0)) == sgn
        assert np.sign(lab[1] - lab[9]) == sgn


def test_groove_flank_45():
    p = F.size_params("S", 3.2)
    pr = F.groove_profile(p)
    up, P = pr[-1], pr[0]
    assert math.degrees(math.atan2(up[1] - P[1], up[0] - P[0])) == pytest.approx(45.0)


@pytest.mark.parametrize("size,w,hand", [("S", 2.0, "CW"), ("M", 3.2, "CCW"), ("XL", 2.5, "CW")])
def test_build_watertight_single_body_printable(size, w, hand):
    p = F.size_params(size, w, hand)
    tm, h = F.build(p)
    v = F.verify(p, tm)
    assert v["ok"] and v["bodies"] == 1 and v["watertight"]
    assert F.overhang_report(tm)["steep_overhang_area_mm2"] == 0.0
    # hex socket, top exit and seat are hollow; core is solid
    assert not tm.contains([[0, 0, 5.0]])[0] if p.hex_socket else True
    assert not tm.contains([[0, 0, p.height - 2.0]])[0]
    assert tm.contains([[0, 0, p.height / 2]])[0]
    pts = F.wire_path(p, h)
    assert not tm.contains(pts[len(pts) // 3:len(pts) // 3 + 1])[0]       # the wire centre sits in the groove


def test_ccw_is_mirror_but_numerals_are_not():
    a = F.size_params("S", 2.0, "CW"); b = F.size_params("S", 2.0, "CCW")
    ta, _ = F.build(a); tb, _ = F.build(b)
    assert ta.volume == pytest.approx(tb.volume, rel=2e-3)
    ga = F.glyph_poly(2, 5.0, 1.0)
    assert ga.area > 0 and ga.bounds[2] - ga.bounds[0] < 5.0   # digits are narrower than tall


def test_numerals_legible_for_04_nozzle():
    for s in F.SIZES:
        p = F.size_params(s)
        assert p.stroke >= 0.85 and p.numeral_h >= 4.5 and p.numeral_raise >= 0.6
        n = F.numerals_2d(p)
        r = np.concatenate([np.hypot(*np.asarray(g.exterior.coords).T) for g in getattr(n, "geoms", [n])])
        lo, hi = F.numeral_band(p)
        assert lo - 1e-6 <= r.min() and r.max() <= hi + 1e-6               # clear of the cone base and the notches
        assert n.buffer(0).geom_type in ("MultiPolygon", "Polygon") and len(getattr(n, "geoms", [n])) >= 9
