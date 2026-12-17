"""Chestahedron with integral round shank: Frank Chester's 7-faced solid (4 equilateral triangles + 3 kites, all
equal area), fully solid, with a cylindrical shank growing out of the pointed apex to chuck straight in a drill
(mm, Z up, base triangle on the bed, shank up).

Vertices: unit base edge, from frankchester.com/chestahedron-calculations (Dr. Karl Maret) / Chester's booklet,
re-expressed with Y up -> Z up here and the base triangle ABC centred on the origin. The 3-fold axis is X = Y = 0.
"""
from __future__ import annotations

import io
import math
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Tuple

import numpy as np
import trimesh

BED_ENDER2 = (150.0, 150.0, 200.0)
VERSIONS = ("flat", "rounded")

# unit edge, Z up (x, y, z) = (x_src, z_src, y_src)
UNIT_VERTICES: Dict[str, Tuple[float, float, float]] = {
    "A": (0.577350269, 0.0, 0.0),
    "B": (-0.288675135, -0.5, 0.0),
    "C": (-0.288675135, 0.5, 0.0),
    "P": (-0.361608072, 0.0, 0.86294889),
    "Q": (0.180804036, -0.313161776, 0.86294889),
    "R": (0.180804036, 0.313161776, 0.86294889),
    "T": (0.0, 0.0, 1.256407783),
}
# faces, CCW seen from outside: base, petals ABQ / BCP / ACR, kites AQRT / BPQT / CPRT
FACES: List[Tuple[str, ...]] = [
    ("A", "C", "B"),
    ("A", "B", "Q"),
    ("B", "C", "P"),
    ("A", "R", "C"),
    ("A", "Q", "T", "R"),
    ("B", "P", "T", "Q"),
    ("C", "R", "T", "P"),
]
UNIT_HEIGHT = UNIT_VERTICES["T"][2]


MAX_TOTAL_HEIGHT = 195.0               # shank length slider caps the total height here (Ender 2 Z = 200)
SHANK_EMBED = 20.0                     # how far below the apex the shank cylinder starts (buried inside the body)


@dataclass(frozen=True)
class ChestaParams:
    edge: float = 50.0                 # triangle edge length (mm)
    version: str = "flat"              # "flat" | "rounded"
    dome_frac: float = 0.08            # rounded: dome height at face centre as a fraction of the edge
    shank: bool = True                 # integral round shank growing out of the apex
    shank_d: float = 10.0              # shank diameter (mm), 6-13
    shank_len: float = 90.0            # free shank length beyond the apex (mm)
    fillet_r: float = 1.0              # flat version: small fillet where the shank meets the faces (0 = none)


DEFAULT = ChestaParams()


def params_dict(p: ChestaParams) -> dict:
    return asdict(p)


def vertices(p: ChestaParams) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v, float) * p.edge for k, v in UNIT_VERTICES.items()}


def face_polygons(p: ChestaParams) -> List[np.ndarray]:
    V = vertices(p)
    return [np.array([V[n] for n in f]) for f in FACES]


def _planes(polys):
    """Outward unit normals and offsets n.x = d for each face polygon."""
    out = []
    for poly in polys:
        n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        n /= np.linalg.norm(n)
        n = -n                                   # FACES are wound clockwise from outside -> flip to outward
        out.append((n, float(n @ poly[0])))
    return out


# ------------------------------------------------------------------------------------------ geometry checks
def _area(poly: np.ndarray) -> float:
    c = poly.mean(0)
    return float(sum(0.5 * np.linalg.norm(np.cross(poly[i] - c, poly[(i + 1) % len(poly)] - c)) for i in range(len(poly))))


def geometry_check(edge: float = 1.0) -> dict:
    """Face planarity, edge lengths, areas and diagonals of the ideal (un-drilled) solid."""
    p = ChestaParams(edge=edge)
    V = vertices(p)
    polys = face_polygons(p)
    e = edge
    tri_edges, kite_edges, planar = [], [], []
    areas = []
    for f, poly in zip(FACES, polys):
        n = np.cross(poly[1] - poly[0], poly[2] - poly[0]); n /= np.linalg.norm(n)
        planar.append(float(np.abs((poly - poly[0]) @ n).max()))
        L = [float(np.linalg.norm(poly[i] - poly[(i + 1) % len(poly)])) for i in range(len(poly))]
        (tri_edges if len(f) == 3 else kite_edges).append(L)
        areas.append(_area(poly))
    d = lambda a, b: float(np.linalg.norm(V[a] - V[b]))
    hull = trimesh.convex.convex_hull(np.array(list(V.values())))
    kite_long = [d("A", "T"), d("B", "T"), d("C", "T")]
    kite_short = [d("Q", "R"), d("P", "Q"), d("P", "R")]
    upper = [d("P", "T"), d("Q", "T"), d("R", "T")]
    kite_lower = [d(a, b) for a, b in (("A", "Q"), ("A", "R"), ("B", "P"), ("B", "Q"), ("C", "P"), ("C", "R"))]
    r = dict(
        edge_mm=e,
        faces=len(FACES), triangles=sum(len(f) == 3 for f in FACES), kites=sum(len(f) == 4 for f in FACES),
        vertices=len(V), hull_faces=int(len(hull.faces)),
        triangle_edges_mm=[round(x, 7) for L in tri_edges for x in L],
        triangle_areas_mm2=[round(a / e ** 2, 7) for a, f in zip(areas, FACES) if len(f) == 3],
        kite_areas_mm2=[round(a / e ** 2, 7) for a, f in zip(areas, FACES) if len(f) == 4],
        kite_edges_mm=[round(x / e, 7) for L in kite_edges for x in L],
        max_planarity_error_mm=float(max(planar)),
        total_area_over_edge2=round(float(sum(areas)) / e ** 2, 7),
        kite_long_diagonal_over_edge=[round(x / e, 7) for x in kite_long],
        kite_short_diagonal_over_edge=[round(x / e, 7) for x in kite_short],
        kite_upper_edges_PT_QT_RT_over_edge=[round(x / e, 7) for x in upper],
        kite_lower_edges_over_edge=[round(x / e, 7) for x in kite_lower],
        height_over_edge=round(UNIT_HEIGHT, 9),
        volume_over_edge3=round(float(hull.volume) / e ** 3, 9),
    )
    tri_ok = all(abs(x - e) < 1e-6 * e for L in tri_edges for x in L)
    area_ok = all(abs(a / e ** 2 - 0.4330127) < 1e-6 for a in areas)
    r["ok"] = bool(tri_ok and area_ok and max(planar) < 1e-6 * e and abs(r["total_area_over_edge2"] - 3.0310889) < 1e-6
                   and all(abs(x / e - 1.3827125) < 1e-6 for x in kite_long)
                   and all(abs(x / e - 0.6263236) < 1e-6 for x in kite_short)
                   and all(abs(x / e - 0.5343878) < 1e-6 for x in upper)
                   and r["triangles"] == 4 and r["kites"] == 3)
    return r


# ------------------------------------------------------------------------------------------ manifold helpers
def _mf():
    import manifold3d as mf
    return mf


def _man(V, F):
    mf = _mf()
    m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))
    if m.status() != mf.Error.NoError:
        raise RuntimeError(f"manifold error {m.status()}")
    if m.volume() < 0:
        raise RuntimeError("inverted mesh")
    return m


def _tm(man) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts), process=False)
    tm.merge_vertices()
    tm.update_faces(tm.nondegenerate_faces())
    tm.remove_unreferenced_vertices()
    if tm.volume < 0:
        tm.invert()
    return tm


def flat_solid(p: ChestaParams):
    return _man(*_arrays(trimesh.convex.convex_hull(np.array(list(vertices(p).values())))))


def _arrays(tm):
    return np.asarray(tm.vertices), np.asarray(tm.faces)


# ------------------------------------------------------------------------------------------ rounded version
def _grid_tris(n: int) -> np.ndarray:
    """Triangles of an (n+1)x(n+1) barycentric grid indexed i*(n+1)+j (i along v1, j along v2)."""
    idx = lambda i, j: i * (n + 1) + j
    t = []
    for i in range(n):
        for j in range(n - i):
            t.append((idx(i, j), idx(i + 1, j), idx(i, j + 1)))
            if j < n - i - 1:
                t.append((idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)))
    return np.array(t)


def _fan_quad(quad: np.ndarray) -> List[np.ndarray]:
    """Split a convex quad into 4 triangles around its centroid (so the dome peaks at the face centre)."""
    c = quad.mean(0)
    return [np.array([quad[k], quad[(k + 1) % 4], c]) for k in range(4)]


def dome_bump(b: np.ndarray) -> np.ndarray:
    """0 on the triangle boundary, 1 at the centroid; b = barycentric coords (N,3)."""
    x = np.clip(27.0 * b[:, 0] * b[:, 1] * b[:, 2], 0.0, 1.0)
    return x ** 0.8


def rounded_mesh(p: ChestaParams, n: int = 36) -> trimesh.Trimesh:
    """Flat solid with every face domed outward by up to dome_frac*edge (0 on all original edges)."""
    h = p.dome_frac * p.edge
    polys = face_polygons(p)
    planes = _planes(polys)
    g = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1)])
    B = np.c_[1 - g[:, 0] - g[:, 1], g[:, 0], g[:, 1]]
    F = _grid_tris(n)
    verts, faces, off = [], [], 0
    for poly, (nrm, _) in zip(polys, planes):
        tris = [poly] if len(poly) == 3 else _fan_quad(poly)
        for t in tris:
            pts = B @ t + h * dome_bump(B)[:, None] * nrm
            verts.append(pts); faces.append(F + off); off += len(pts)
    tm = trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)
    tm.merge_vertices(digits_vertex=5)   # shared edge points computed from different faces differ by ~1e-15
    if tm.volume < 0:
        tm.invert()
    return tm


# ------------------------------------------------------------------------------------------ build
def apex_height(p: ChestaParams) -> float:
    return UNIT_HEIGHT * p.edge


def max_shank_len(p: ChestaParams) -> float:
    return MAX_TOTAL_HEIGHT - apex_height(p)


def effective_shank_len(p: ChestaParams) -> float:
    return float(min(p.shank_len, max_shank_len(p)))


def shank_span(p: ChestaParams):
    H = apex_height(p)
    return H - SHANK_EMBED, H + effective_shank_len(p)


def build_manifold(p: ChestaParams):
    mf = _mf()
    if p.version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}")
    if p.version == "flat":
        body = flat_solid(p)
    else:
        body = _man(*_arrays(rounded_mesh(p)))
        # domed base -> cut everything below the original base plane so it sits flat on the bed
        body = body ^ mf.Manifold.cube((1000, 1000, 1000)).translate((-500, -500, 0))
    info = dict(apex_z=apex_height(p), shank_len=effective_shank_len(p), shank_len_capped=effective_shank_len(p) < p.shank_len)
    if p.shank:
        z0, z1 = shank_span(p)
        cyl = mf.Manifold.cylinder(z1 - z0, p.shank_d / 2, circular_segments=128).translate((0, 0, z0))
        body = body + cyl
        info["shank_z0"] = z0
    return body, info


def build(p: ChestaParams = DEFAULT) -> Tuple[trimesh.Trimesh, dict]:
    if p.version == "flat" and p.shank and p.fillet_r > 0:
        # tessellate the filleted B-rep so STL and STEP agree
        solid, finfo = b3d_solid(p, return_info=True)
        tm = _solid_to_trimesh(solid)
        man, info = build_manifold(p)
        info.update(finfo)
    else:
        man, info = build_manifold(p)
        tm = _tm(man)
    tm.apply_translation((0, 0, -tm.bounds[0][2]))
    return tm, info


def _solid_to_trimesh(solid, tol=0.01) -> trimesh.Trimesh:
    import os, tempfile
    from build123d import export_stl
    fd, path = tempfile.mkstemp(suffix=".stl"); os.close(fd)
    export_stl(solid, path, tolerance=tol, angular_tolerance=0.1)
    tm = trimesh.load(path, force="mesh"); os.remove(path)
    tm.merge_vertices()
    return tm


def flat_reference(p: ChestaParams) -> trimesh.Trimesh:
    """Ideal undrilled flat solid (for the 'rounded contains flat' check)."""
    return trimesh.convex.convex_hull(np.array(list(vertices(p).values())))


def rounded_reference(p: ChestaParams):
    """Undrilled rounded solid with the domed base cut flat at z = 0."""
    mf = _mf()
    body = _man(*_arrays(rounded_mesh(p)))
    return _tm(body ^ mf.Manifold.cube((1000, 1000, 1000)).translate((-500, -500, 0)))


# ------------------------------------------------------------------------------------------ build123d STEP
def _b3d_body(p: ChestaParams):
    import build123d as bd
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    V = vertices(p)
    P = {k: bd.Vector(*np.asarray(v, float)) for k, v in V.items()}
    faces = [bd.Face(bd.Wire.make_polygon([P[n] for n in f], close=True)) for f in FACES]
    solid = bd.Solid(BRepBuilderAPI_MakeSolid(bd.Shell(faces).wrapped).Solid())
    if solid.volume < 0:
        solid = bd.Solid(solid.wrapped.Reversed())
    return solid


def b3d_solid(p: ChestaParams, return_info: bool = False):
    """Exact B-rep of the flat version: solid chestahedron + integral round shank (+ small junction fillet)."""
    import build123d as bd
    if p.version != "flat":
        raise ValueError("STEP is only made for the flat version (the rounded version is a mesh)")
    solid = _b3d_body(p)
    info = dict(fillet_r_applied=0.0)
    if p.shank:
        H = apex_height(p)
        z0, z1 = shank_span(p)
        solid = solid + bd.Pos(0, 0, z0) * bd.Cylinder(p.shank_d / 2, z1 - z0,
                                                      align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        if p.fillet_r > 0:
            cand = [e for e in solid.edges() if "ELLIPSE" in str(e.geom_type) and e.bounding_box().min.Z > z0 + 0.01]
            for r in (p.fillet_r, p.fillet_r * 0.5):
                try:
                    f = bd.fillet(cand, r)
                    if len(f.solids()) == 1 and f.is_valid:
                        solid, info["fillet_r_applied"] = f, r
                        break
                except Exception:  # noqa: BLE001
                    continue
    solid = solid.clean()
    return (solid, info) if return_info else solid


def step_bytes(p: ChestaParams) -> bytes:
    import os
    import tempfile
    from build123d import export_step
    fd, path = tempfile.mkstemp(suffix=".step"); os.close(fd)
    export_step(b3d_solid(p), path)
    data = open(path, "rb").read(); os.remove(path)
    return data


# ------------------------------------------------------------------------------------------ checks / report
def _section_loops(tm: trimesh.Trimesh, z: float):
    s = tm.section([0, 0, 1], [0, 0, z])
    return [] if s is None else list(s.discrete)


def shank_measure(p: ChestaParams, tm: trimesh.Trimesh) -> dict:
    """Diameter and axis offset of the free shank at several heights above the apex."""
    H = apex_height(p)
    L = effective_shank_len(p)
    ds, offs = [], []
    for fr in (0.15, 0.5, 0.9):
        loops = _section_loops(tm, H + fr * L)
        if len(loops) != 1:
            return dict(ok=False, loops=len(loops))
        pts = loops[0][:, :2]
        c = (pts.min(0) + pts.max(0)) / 2
        r = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
        ds.append(2 * float(r.mean()))
        offs.append(float(np.hypot(*c)))
    return dict(shank_d_mm=round(float(np.mean(ds)), 3), shank_roundness_mm=round(float(np.ptp(ds)), 4),
                shank_axis_offset_mm=round(max(offs), 4), ok=True)


def apex_profile(p: ChestaParams, tm: trimesh.Trimesh) -> dict:
    """The pointed apex is restored: the apex tip itself is enclosed by the shank, so check that
    (1) total height = apex height + free shank length, and
    (2) below the shank root (apex - SHANK_EMBED) the cross-section matches the ideal un-truncated solid."""
    H = apex_height(p)
    ref = flat_reference(C_ref_params(p))
    out = {}
    ok = True
    for dz in (SHANK_EMBED + 2.0, SHANK_EMBED + 8.0):
        z = H - dz
        def rr(m):
            loops = _section_loops(m, z)
            l = max(loops, key=lambda l: np.hypot(l[:, 0], l[:, 1]).max())[:, :2]
            rmax = float(np.hypot(l[:, 0], l[:, 1]).max())
            a2, b2 = l[:-1], l[1:]
            d = b2 - a2
            t = np.clip(-np.einsum("ij,ij->i", a2, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
            foot = a2 + t[:, None] * d
            return float(np.hypot(foot[:, 0], foot[:, 1]).min()), rmax
        a_, b_ = rr(tm)
        out[f"section_{dz:g}mm_below_apex_rmin_rmax"] = [round(a_, 3), round(b_, 3)]
        if p.version == "flat":
            ai, bi = rr(ref)
            out[f"ideal_{dz:g}mm_below_apex_rmin_rmax"] = [round(ai, 3), round(bi, 3)]
            ok = ok and abs(a_ - ai) < 0.02 and abs(b_ - bi) < 0.02
    # where the free shank begins: highest z at which the section still extends beyond the shank radius
    emerge = None
    for z in np.arange(H + 1.0, H - SHANK_EMBED - 2, -0.05):
        loops = _section_loops(tm, z)
        if loops:
            l = max(loops, key=lambda l: np.hypot(l[:, 0], l[:, 1]).max())
            if np.hypot(l[:, 0], l[:, 1]).max() > p.shank_d / 2 + 0.03:
                emerge = z + 0.05
                break
    out["free_shank_starts_z_mm"] = None if emerge is None else round(float(emerge), 2)
    out["free_shank_starts_below_apex_mm"] = None if emerge is None else round(float(H - emerge), 2)
    L = effective_shank_len(p)
    out["apex_height_restored"] = bool(abs(tm.bounds[1][2] - (H + L)) < 0.01)
    out["body_below_root_matches_ideal"] = bool(ok) if p.version == "flat" else None
    return out


def C_ref_params(p: ChestaParams) -> ChestaParams:
    return p


def contains_flat(p: ChestaParams, tol_mm3: float = 1.0) -> dict:
    """Rounded undrilled solid must contain the flat undrilled solid (outside the base plane)."""
    flat = flat_solid(p)
    r = _man(*_arrays(rounded_reference(p)))
    outside = (flat - r).volume()
    return dict(flat_volume_outside_rounded_mm3=round(float(outside), 4), ok=bool(outside < tol_mm3))


def verify(p: ChestaParams, tm: trimesh.Trimesh, info: dict | None = None) -> dict:
    info = info or {}
    parts = tm.split(only_watertight=False)
    b = tm.bounds
    ext = b[1] - b[0]
    H = apex_height(p)
    L = effective_shank_len(p) if p.shank else 0.0
    total = H + L
    base = (np.abs(tm.triangles[:, :, 2]) < 1e-3).all(axis=1)
    base_area = float(tm.area_faces[base].sum())
    genus = int((2 - tm.euler_number) // 2)
    r = dict(
        version=p.version, edge_mm=p.edge,
        watertight=bool(tm.is_watertight), winding_consistent=bool(tm.is_winding_consistent),
        shells=len(parts), genus=genus, no_internal_voids=bool(len(parts) == 1),
        volume_mm3=round(float(tm.volume), 1), volume_ml=round(float(tm.volume) / 1000, 2),
        pla_mass_g_solid=round(float(tm.volume) / 1000 * 1.24, 1),
        bbox_mm=[round(float(x), 2) for x in ext],
        total_height_mm=round(float(ext[2]), 2),
        apex_height_mm=round(H, 3),
        shank_d_nominal_mm=p.shank_d if p.shank else None,
        shank_free_length_mm=round(L, 2) if p.shank else 0.0,
        shank_len_capped=bool(info.get("shank_len_capped", False)),
        fillet_r_applied_mm=info.get("fillet_r_applied", 0.0 if p.version == "flat" else None),
        base_flat_area_mm2=round(base_area, 1), min_z=round(float(b[0][2]), 4),
    )
    if p.shank:
        r.update(shank_measure(p, tm))
        r.update(apex_profile(p, tm))
    fits = bool(ext[0] <= BED_ENDER2[0] and ext[1] <= BED_ENDER2[1] and ext[2] <= BED_ENDER2[2] + 1e-6)
    r["fits_ender2_bed"] = fits
    ok = (r["watertight"] and r["shells"] == 1 and genus == 0 and tm.volume > 0 and abs(b[0][2]) < 1e-6 and fits
          and abs(ext[2] - total) < 0.01 and ext[2] <= MAX_TOTAL_HEIGHT + 1e-6)
    if p.shank:
        ok = ok and r.get("ok", False) and abs(r["shank_d_mm"] - p.shank_d) < 0.03 and r["shank_axis_offset_mm"] < 0.02
    r["ok"] = bool(ok)
    return r


def report(p: ChestaParams) -> dict:
    g = geometry_check(p.edge)
    return dict(edge_mm=p.edge, apex_height_mm=round(UNIT_HEIGHT * p.edge, 3),
                ideal_volume_ml=round(g["volume_over_edge3"] * p.edge ** 3 / 1000, 2),
                ideal_surface_area_mm2=round(g["total_area_over_edge2"] * p.edge ** 2, 1),
                dome_height_mm=round(p.dome_frac * p.edge, 2) if p.version == "rounded" else 0.0,
                max_shank_len_mm=round(max_shank_len(p), 2),
                geometry_check_ok=g["ok"])


def stl_bytes(tm: trimesh.Trimesh) -> bytes:
    return tm.export(file_type="stl")
