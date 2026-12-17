"""Chestahedron drill-rod piece: Chester geometry checks, watertight single shell, bore / nut pocket / apex flat."""
from dataclasses import replace

import pytest
import trimesh

import chestahedron as C


def test_unit_geometry_matches_chester_numbers():
    g = C.geometry_check(1.0)
    assert g["ok"], g
    assert g["faces"] == 7 and g["triangles"] == 4 and g["kites"] == 3 and g["vertices"] == 7
    assert all(abs(x - 1.0) < 1e-6 for x in g["triangle_edges_mm"])
    assert all(abs(a - 0.4330127) < 1e-6 for a in g["triangle_areas_mm2"] + g["kite_areas_mm2"])
    assert g["max_planarity_error_mm"] < 1e-6
    assert g["total_area_over_edge2"] == pytest.approx(3.0310889, abs=1e-6)
    assert all(abs(x - 1.3827125) < 1e-6 for x in g["kite_long_diagonal_over_edge"])
    assert all(abs(x - 0.6263236) < 1e-6 for x in g["kite_short_diagonal_over_edge"])
    assert all(abs(x - 0.5343878) < 1e-6 for x in g["kite_upper_edges_PT_QT_RT_over_edge"])
    assert g["height_over_edge"] == pytest.approx(1.256407783)


@pytest.mark.parametrize("version", C.VERSIONS)
def test_default_piece_valid_with_bore_and_pocket(version):
    p = C.ChestaParams(version=version)
    tm, info = C.build(p)
    v = C.verify(p, tm, info)
    assert v["ok"], v
    assert v["watertight"] and v["shells"] == 1 and v["volume_mm3"] > 0
    assert v["bore_d_mm"] == pytest.approx(6.5, abs=0.02)
    assert v["nut_pocket_across_flats_mm"] == pytest.approx(10.3, abs=0.03)
    assert v["nut_pocket_depth_mm"] == pytest.approx(5.5, abs=0.06)
    assert v["height_mm"] == pytest.approx(51.4, abs=0.1)          # apex flat ~11.4 mm below the 62.8 mm apex
    assert v["apex_flat_area_mm2"] > 50 and v["base_flat_area_mm2"] > 800
    assert v["euler_number"] == 0                                  # one through bore
    assert max(v["bbox_mm"]) < 150


def test_rounded_contains_flat_and_is_bigger():
    pf = C.ChestaParams(version="flat")
    pr = C.ChestaParams(version="rounded")
    assert C.contains_flat(pr)["ok"]
    mf, _ = C.build(pf)
    mr, _ = C.build(pr)
    assert mr.volume > mf.volume
    assert mr.extents[0] > mf.extents[0]                           # domes bulge outward
    undrilled = C.rounded_mesh(replace(pr, dome_frac=0.0))
    assert undrilled.volume == pytest.approx(C.flat_reference(pr).volume, rel=1e-6)


def test_bore_option_for_quarter_inch_rod_and_step_matches_mesh():
    p = C.ChestaParams(bore_d=6.6)
    tm, info = C.build(p)
    assert C.verify(p, tm, info)["bore_d_mm"] == pytest.approx(6.6, abs=0.02)
    s = C.b3d_solid(C.ChestaParams())
    m, _ = C.build(C.ChestaParams())
    assert len(s.solids()) == 1 and s.is_valid
    assert s.volume == pytest.approx(m.volume, rel=2e-3)
    assert C.step_bytes(C.ChestaParams()).startswith(b"ISO-10303-21")
    with pytest.raises(ValueError):
        C.b3d_solid(C.ChestaParams(version="rounded"))


@pytest.mark.parametrize("edge", [25.0, 90.0])
def test_size_range_fits_ender2(edge):
    for version in C.VERSIONS:
        p = C.ChestaParams(edge=edge, version=version)
        tm, info = C.build(p)
        v = C.verify(p, tm, info)
        assert v["ok"], v
