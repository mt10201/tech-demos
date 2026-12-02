"""Nine Gate puzzle box: cubit sizes, design checks, watertight single-body print-ready parts, and the mechanism
(every solution move interference-free; wrong moves collide)."""
import numpy as np
import pytest

import puzzle_box as P


def test_halving_fractions_only_and_sizes():
    assert set(P.FRACTIONS) == {"1/2", "1/4", "1/8", "1/16", "1/32", "1/64"}
    m, n = P.SIZES["main"], P.SIZES["mini"]
    assert m.S == pytest.approx(P.CUBIT / 4) and m.dial_od == pytest.approx(P.CUBIT / 8)
    assert n.S == pytest.approx(P.CUBIT / 8) and n.dial_od == pytest.approx(P.CUBIT / 16)
    assert P.stack(m).drawer_inner_h == pytest.approx(P.CUBIT / 8)
    assert "outer cube" in P.cubit_map(m) and "dial OD" in P.cubit_map(n)


@pytest.mark.parametrize("size", list(P.SIZES))
def test_design_checks_and_clearances(size):
    p = P.SIZES[size]
    r = P.design_checks(p)
    assert r["ok"], r["failures"]
    assert p.slide_clr >= 0.25 and p.dial_clr >= 0.25
    if size == "main":
        assert (p.slide_clr, p.dial_clr) == (0.30, 0.35)


def test_cam_profile():
    p = P.SIZES["main"]
    assert P.cam_r(p, 0) == pytest.approx(p.r_lock)
    assert P.cam_r(p, P.reading_to_psi(5)) == pytest.approx(p.r_lock)
    assert P.cam_r(p, P.reading_to_psi(6)) == pytest.approx(p.r_unl)
    assert P.bar_offset(p, P.reading_to_psi(9)) == pytest.approx(p.r_lock - p.r_unl)
    assert p.r_lock - p.r_unl >= p.pocket_depth + 0.6


def test_maze_layout():
    segs = P.maze_segments(P.SIZES["main"])
    kinds = [s[0] for s in segs]
    assert kinds.count("decoy") == 4 and kinds.count("exit") == 2 and kinds.count("through") == 2


@pytest.fixture(scope="module")
def main_meshes():
    p = P.SIZES["main"]
    parts = P.build_parts(p)
    return p, {k: P.to_trimesh(v, 0.03, 0.12) for k, v in parts.items()}


def test_parts_watertight_single_body_on_bed(main_meshes):
    p, meshes = main_meshes
    for k, m in meshes.items():
        pm = P.print_mesh(p, k, m)
        c = P.mesh_checks(pm)
        assert c["ok"], (k, c)
        assert P.overhang_report(pm)["widest_bridge_mm"] <= 8.0, k


def test_mechanism_main(main_meshes):
    p, meshes = main_meshes
    r = P.mechanism_check(p, meshes, fine=False)
    bad = [a["move"] for a in r["allowed"] if not a["free"]] + [a["move"] for a in r["blocked"] if not a["blocked"]]
    assert r["ok"], bad
    hits = {a["move"]: a["first_hit"]["hit"] for a in r["blocked"]}
    assert any("left_panel~dial" in k for k in hits["turn dial forward before step 1"])
    assert any("front_panel~bar" in k for k in hits["slide front panel (bar locked)"])
    assert any("front_panel~drawer" in k for k in hits["pull drawer (front panel on)"])
