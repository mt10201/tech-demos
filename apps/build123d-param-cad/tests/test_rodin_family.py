"""Rodin coil family: cubit mapping, continuous lattice, printable walls, single watertight shells, fits, mold rules."""
import math

import pytest

import rodin_family as F
from moai_mold import CLR, FRAME_WALL, GR_DEPTH, LIP_CHANNEL, LIP_WIDTH

C = F.PRESETS


def test_halving_fractions_only():
    assert F.HALVING["1/2"] == pytest.approx(261.8) and F.HALVING["1/64"] == pytest.approx(8.18125)
    assert set(F.HALVING) == {"1/2", "1/4", "1/8", "1/16", "1/32", "1/64"}


@pytest.mark.parametrize("name", list(C))
def test_one_real_diameter_on_a_halving_fraction(name):
    d = F.coil_dims(C[name])
    hits = {k: v for k, v in d["cubit"].items() if k in ("od", "id", "centerline") and v}
    assert hits, d["cubit"]


def test_chosen_sizes():
    p, m, l = C["pendant"], C["mini"], C["large"]
    assert (p.od, p.id, p.turns) == (40.0, pytest.approx(523.6 / 32), 13) and p.bail
    assert (m.od, m.id, m.turns) == (55.0, pytest.approx(523.6 / 32), 25)
    assert l.centerline == pytest.approx(130.9) and 150 <= l.od <= 180 and l.turns == 12


@pytest.mark.parametrize("n,expect", [(13, 180 * 11 / 13), (25, 180 * 21 / 25), (12, 165.0)])
def test_closing_sweep_is_one_loop_per_direction(n, expect):
    assert F.closing_sweep(n) == pytest.approx(expect)


@pytest.mark.parametrize("name", list(C))
def test_each_direction_is_one_continuous_groove(name):
    assert F.loops(C[name]) == 2


@pytest.mark.parametrize("name", list(C))
def test_walls_and_grooves_printable_on_0p4_nozzle(name):
    c = C[name]
    w, _ = F.wall_mm(c)
    assert w >= 0.85 and c.groove_w >= 0.8 and c.groove_d >= c.groove_w / 2


@pytest.mark.parametrize("name", list(C))
def test_coil_whole_and_halves_single_watertight_on_bed(name):
    c = C[name]
    parts = {"whole": F.on_bed(F.coil_mm(c))} | F.halves_mm(c)
    for k, m in parts.items():
        r = F.check(F.to_trimesh(m))
        assert r["watertight"] and r["bodies"] == 1 and r["min_z"] == 0 and r["fits_bed"], (k, r)
    hz = F.to_trimesh(parts["half_top"]).extents[2]
    assert hz == pytest.approx(c.r, abs=0.05)


def test_pendant_bail_clears_grooves_and_has_a_hole():
    c = C["pendant"]
    assert F.bail_groove_interference(c) == pytest.approx(0.0, abs=1e-6)
    tm = F.to_trimesh(F.coil_mm(c))
    assert tm.euler_number == 2 - 2 * 2  # torus hole + bail hole = genus 2
    assert tm.bounds[1, 1] == pytest.approx(c.od / 2 + F.BAIL_GAP + 2 * F.BAIL_OUTER_R, abs=0.05)


def test_large_halves_keyed_glueable_and_fit():
    c = C["large"]
    h = F.halves_mm(c)
    for m in h.values():
        ext = F.to_trimesh(m).extents
        assert max(ext[:2]) <= 225 and ext[2] <= 245
    pin = F.to_trimesh(F.key_pin_mm(c))
    assert pin.is_watertight and pin.extents[2] == pytest.approx(2 * F.socket_depth(c) - 0.6)
    angs = F.key_angles(c)
    gaps = sorted((b - a) % 360 for a, b in zip(angs, angs[1:] + angs[:1]))
    assert len(set(round(g) for g in gaps)) == 3  # asymmetric: halves mate one way only
    # sockets removed the same volume from both halves
    assert h["half_top"].volume() == pytest.approx(h["half_bottom"].volume(), rel=1e-3)


@pytest.mark.parametrize("name", ["pendant", "large"])
def test_sockets_line_up_across_the_seam(name):
    """Socket centres on both mating faces sit at the same physical angles (assembly coords)."""
    c = C[name]
    h = F.halves_mm(c)
    for k in ("half_top", "half_bottom"):
        tm = F.to_trimesh(h[k])
        for a in F.key_angles(c):
            x, y = c.R * math.cos(math.radians(a)), c.R * math.sin(math.radians(a))
            if k == "half_bottom":
                y = -y  # printed face-down via (x, y, z) -> (x, -y, -z)
            assert not tm.contains([[x, y, 0.5]])[0], (k, a)  # inside a socket = empty


@pytest.mark.parametrize("name", list(C))
def test_stand_index_ring_and_cubit(name):
    c = C[name]
    d = F.stand_dims(c)
    body, marks = F.stand_parts(c)
    tm = F.to_trimesh(body + marks)
    assert tm.is_watertight and len(tm.split()) == 1 and tm.bounds[0, 2] == pytest.approx(0)
    assert len(F.to_trimesh(marks).split()) == 18  # 9 ticks + 9 numerals
    assert d.num_h >= 5.0 and d.emboss >= 0.6  # legible on a 0.4 nozzle
    assert F.halving_match(d.cubit_value) is not None
    assert max(tm.extents[:2]) <= 225


@pytest.mark.parametrize("names", [("pendant", "mini"), ("large",)])
def test_winding_stand_fits_hole_and_clears_table(names):
    cs = tuple(C[n] for n in names)
    parts, asm = F.spindle_parts(cs)
    d = asm["dims"]
    assert math.hypot(d.axle_h, d.plate_t) < min(c.id for c in cs) - 2
    assert d.coil_clear_below >= 10
    for m in parts.values():
        tm = F.to_trimesh(m)
        assert tm.is_watertight and len(tm.split()) == 1 and tm.extents[2] == pytest.approx(d.plate_t)
        assert max(tm.extents[:2]) <= 225


@pytest.mark.parametrize("name", ["pendant", "mini"])
def test_mold_masters_solid_tower_v3_seating(name):
    c = C[name]
    d = F.mold_dims(c)
    assert d.clearance_per_side == CLR == 0.25
    assert d.frame_gr_out - d.frame_gr_in == pytest.approx(FRAME_WALL + 2 * CLR)
    assert d.lip_d_in / 2 - d.frame_gr_out == pytest.approx(LIP_CHANNEL)
    assert (d.lip_d_out - d.lip_d_in) / 2 == pytest.approx(LIP_WIDTH)
    parts = F.mold_parts(c)
    for k, m in parts.items():
        tm = F.to_trimesh(m)
        assert tm.is_watertight and len(tm.split()) == 1 and tm.bounds[0, 2] == pytest.approx(0), k
        assert max(tm.extents[:2]) <= 225
    for k in ("master_A", "master_B"):
        assert F.to_trimesh(parts[k]).euler_number == 2, k  # genus 0: no holes, tunnels or open bail
    fr = F.to_trimesh(parts["pour_frame"])
    assert fr.extents[2] == pytest.approx(c.r + F.MOLD_COVER + GR_DEPTH, abs=0.01)
