"""Chestahedron with integral round shank: Chester geometry checks, solid watertight single shell, shank size/axis."""
from dataclasses import replace

import pytest

import chestahedron as C


def test_unit_geometry_matches_chester_numbers():
    g = C.geometry_check(1.0)
    assert g["ok"], g
    assert g["faces"] == 7 and g["triangles"] == 4 and g["kites"] == 3 and g["vertices"] == 7
    assert all(abs(x - 1.0) < 1e-6 for x in g["triangle_edges_mm"])
    assert all(abs(a - 0.4330127) < 1e-6 for a in g["triangle_areas_mm2"] + g["kite_areas_mm2"])
    assert g["total_area_over_edge2"] == pytest.approx(3.0310889, abs=1e-6)
    assert all(abs(x - 1.3827125) < 1e-6 for x in g["kite_long_diagonal_over_edge"])
    assert all(abs(x - 0.6263236) < 1e-6 for x in g["kite_short_diagonal_over_edge"])
    assert all(abs(x - 0.5343878) < 1e-6 for x in g["kite_upper_edges_PT_QT_RT_over_edge"])
    assert g["height_over_edge"] == pytest.approx(1.256407783)


@pytest.mark.parametrize("version", C.VERSIONS)
def test_default_piece_solid_shank_and_apex(version):
    p = C.ChestaParams(version=version)
    tm, info = C.build(p)
    v = C.verify(p, tm, info)
    assert v["ok"], v
    assert v["watertight"] and v["shells"] == 1 and v["genus"] == 0 and v["volume_mm3"] > 0
    assert v["min_z"] == 0.0
    assert v["total_height_mm"] == pytest.approx(1.256407783 * 50 + 90, abs=0.01)
    assert v["apex_height_restored"]
    assert v["shank_d_mm"] == pytest.approx(10.0, abs=0.03)
    assert v["shank_axis_offset_mm"] < 0.02
    assert v["base_flat_area_mm2"] == pytest.approx(1082.5, abs=1.0)      # solid base triangle, no pocket
    if version == "flat":
        assert v["body_below_root_matches_ideal"]
        assert v["fillet_r_applied_mm"] == 1.0


def test_no_bore_or_nut_options_remain():
    fields = set(C.ChestaParams.__dataclass_fields__)
    assert not fields & {"bore_d", "nut_af", "nut_depth", "base_pocket", "apex_flat", "apex_flat_drop"}


def test_rounded_contains_flat():
    pr = C.ChestaParams(version="rounded")
    assert C.contains_flat(pr)["ok"]
    mf, _ = C.build(C.ChestaParams(version="flat"))
    mr, _ = C.build(pr)
    assert mr.volume > mf.volume


def test_shank_length_caps_total_height_and_step_matches():
    p = C.ChestaParams(edge=90.0, shank_len=150.0)
    tm, info = C.build(p)
    assert info["shank_len_capped"]
    assert tm.extents[2] == pytest.approx(195.0, abs=0.01)
    assert C.verify(p, tm, info)["ok"]
    s = C.b3d_solid(C.ChestaParams())
    m, _ = C.build(C.ChestaParams())
    assert len(s.solids()) == 1 and s.is_valid
    assert s.volume == pytest.approx(m.volume, rel=2e-3)
    assert C.step_bytes(C.ChestaParams()).startswith(b"ISO-10303-21")
    with pytest.raises(ValueError):
        C.b3d_solid(C.ChestaParams(version="rounded"))


@pytest.mark.parametrize("sd", [6.0, 13.0])
def test_shank_diameter_range(sd):
    for version in C.VERSIONS:
        p = C.ChestaParams(version=version, shank_d=sd)
        tm, info = C.build(p)
        v = C.verify(p, tm, info)
        assert v["ok"], v
        assert v["shank_d_mm"] == pytest.approx(sd, abs=0.03)


def test_small_edge_no_shank_poking_out_bottom():
    p = C.ChestaParams(edge=25.0, shank_d=13.0, version="rounded")
    tm, info = C.build(p)
    assert C.verify(p, tm, info)["ok"]
    assert tm.bounds[0][2] == pytest.approx(0.0)
