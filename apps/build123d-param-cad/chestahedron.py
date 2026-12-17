"""Chestahedron drill-rod test piece: Frank Chester's 7-faced solid (4 equilateral triangles + 3 kites, all equal
area) on an M6 threaded rod, to spin in water with a drill (mm, Z up, base triangle on the bed, apex up).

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


@dataclass(frozen=True)
class ChestaParams:
    edge: float = 50.0                 # triangle edge length (mm)
    version: str = "flat"              # "flat" | "rounded"
    dome_frac: float = 0.08            # rounded: dome height at face centre as a fraction of the edge
    bore_d: float = 6.5                # through bore on the 3-fold axis (M6 rod; ~6.6 for 1/4 in rod)
    nut_af: float = 10.3               # base hex pocket across flats (M6 nut 10.0)
    nut_depth: float = 5.5             # base hex pocket depth
    base_pocket: bool = True
    apex_flat: bool = True             # small horizontal flat at the apex for the top washer
    apex_flat_drop: float = 0.0        # 0 = auto: cut where the wall around the bore is >= 2 mm (~11.5 mm below apex at 50 mm)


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
def _hex_prism(af: float, z0: float, z1: float, rot_deg: float = 0.0):
    """Hexagonal prism, af = across flats, flats facing +-X when rot 0."""
    mf = _mf()
    R = af / math.sqrt(3.0)            # corner radius
    pts = [(R * math.cos(math.radians(60 * k + 30 + rot_deg)), R * math.sin(math.radians(60 * k + 30 + rot_deg)))
           for k in range(6)]
    cs = mf.CrossSection([pts])
    return mf.Manifold.extrude(cs, z1 - z0).translate((0, 0, z0))


KITE_RADIAL_SLOPE = 0.45952   # unit edge: horizontal distance axis -> nearest kite face per mm below the apex


def apex_flat_z(p: ChestaParams, min_wall: float = 2.0) -> float:
    """Height of the apex flat: the 6.5 mm bore breaks out through the three kite faces near the pointed apex and
    would leave three thin prongs, so the top is cut flat where the wall around the bore is >= min_wall."""
    H = UNIT_HEIGHT * p.edge
    return H - (p.bore_d / 2 + min_wall) / KITE_RADIAL_SLOPE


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
    H = UNIT_HEIGHT * p.edge
    bore = mf.Manifold.cylinder(H + 20.0, p.bore_d / 2, circular_segments=128).translate((0, 0, -10.0))
    body = body - bore
    if p.base_pocket:
        # corner toward +X (base vertex A): flats face the base-edge directions +-Y
        body = body - _hex_prism(p.nut_af, -1.0, p.nut_depth, rot_deg=0.0)
    apex_z = None
    if p.apex_flat:
        apex_z = apex_flat_z(p) if p.apex_flat_drop <= 0 else H - p.apex_flat_drop
        body = body.trim_by_plane((0, 0, -1), -apex_z)      # keep z <= apex_z
    return body, dict(apex_flat_z=apex_z, ideal_apex_z=H)


def build(p: ChestaParams = DEFAULT) -> Tuple[trimesh.Trimesh, dict]:
    man, info = build_manifold(p)
    tm = _tm(man)
    tm.apply_translation((0, 0, -tm.bounds[0][2]))
    return tm, info


def flat_reference(p: ChestaParams) -> trimesh.Trimesh:
    """Ideal undrilled flat solid (for the 'rounded contains flat' check)."""
    return trimesh.convex.convex_hull(np.array(list(vertices(p).values())))


def rounded_reference(p: ChestaParams):
    """Undrilled rounded solid with the domed base cut flat at z = 0."""
    mf = _mf()
    body = _man(*_arrays(rounded_mesh(p)))
    return _tm(body ^ mf.Manifold.cube((1000, 1000, 1000)).translate((-500, -500, 0)))


# ------------------------------------------------------------------------------------------ build123d STEP
def b3d_solid(p: ChestaParams):
    """Exact B-rep of the flat version (build123d): hull solid, axial bore, base hex nut pocket, apex flat."""
    import build123d as bd
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid

    if p.version != "flat":
        raise ValueError("STEP is only made for the flat version (the rounded version is a mesh)")
    V = vertices(p)
    P = {k: bd.Vector(*np.asarray(v, float)) for k, v in V.items()}
    faces = [bd.Face(bd.Wire.make_polygon([P[n] for n in f], close=True)) for f in FACES]
    shell = bd.Shell(faces)
    solid = bd.Solid(BRepBuilderAPI_MakeSolid(shell.wrapped).Solid())
    if solid.volume < 0:
        solid = bd.Solid(solid.wrapped.Reversed())
    H = UNIT_HEIGHT * p.edge
    solid = solid - bd.Pos(0, 0, -10) * bd.Cylinder(p.bore_d / 2, H + 20, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    if p.base_pocket:
        hexf = bd.RegularPolygon(p.nut_af / math.sqrt(3.0), 6, major_radius=True, rotation=30)
        solid = solid - bd.Pos(0, 0, -1) * bd.extrude(hexf, p.nut_depth + 1)
    if p.apex_flat:
        z = apex_flat_z(p) if p.apex_flat_drop <= 0 else H - p.apex_flat_drop
        solid = solid - bd.Pos(0, 0, z) * bd.Box(1000, 1000, 1000, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    return solid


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


def _bore_d_at(tm, z):
    loops = _section_loops(tm, z)
    if len(loops) < 2:
        return None
    inner = min(loops, key=lambda l: np.hypot(l[:, 0], l[:, 1]).max())
    r = np.hypot(inner[:, 0], inner[:, 1])
    return float(2 * r.mean())


def _hex_af_at(tm, z):
    loops = _section_loops(tm, z)
    if len(loops) < 2:
        return None
    inner = min(loops, key=lambda l: np.hypot(l[:, 0], l[:, 1]).max())
    pts = inner[:, :2]
    # across flats: support width in the flat-normal directions; min width over angles = across flats
    ang = np.linspace(0, np.pi, 721)
    widths = [np.ptp(pts @ np.array([np.cos(a), np.sin(a)])) for a in ang]
    return float(min(widths)), float(max(widths))


def contains_flat(p: ChestaParams, tol_mm3: float = 1.0) -> dict:
    """Rounded undrilled solid must contain the flat undrilled solid (outside the base plane)."""
    mf = _mf()
    flat = flat_solid(p)
    r = _man(*_arrays(rounded_reference(p)))
    outside = (flat - r).volume()
    return dict(flat_volume_outside_rounded_mm3=round(float(outside), 4), ok=bool(outside < tol_mm3))


def verify(p: ChestaParams, tm: trimesh.Trimesh, info: dict | None = None) -> dict:
    info = info or {}
    parts = tm.split(only_watertight=False)
    b = tm.bounds
    ext = b[1] - b[0]
    H = float(ext[2])
    mid = (p.nut_depth + H) / 2 if p.base_pocket else H / 2
    bore = _bore_d_at(tm, mid)
    hexm = _hex_af_at(tm, p.nut_depth / 2) if p.base_pocket else None
    # pocket depth: highest z where the hex is still present (inner loop wider than the bore)
    depth = None
    if p.base_pocket:
        zs = np.arange(0.1, p.nut_depth + 2.0, 0.05)
        last = 0.0
        for z in zs:
            d = _bore_d_at(tm, z)
            if d is not None and d > p.bore_d + 1.0:
                last = z
            else:
                break
        depth = round(float(last) + 0.025, 2)
    # top flat: area of faces at z = H facing up
    top = (np.abs(tm.triangles[:, :, 2] - H) < 1e-3).all(axis=1)
    top_area = float(tm.area_faces[top].sum())
    base = (np.abs(tm.triangles[:, :, 2]) < 1e-3).all(axis=1)
    base_area = float(tm.area_faces[base].sum())
    apex_wall = None
    loops = _section_loops(tm, H - 0.05)
    if len(loops) >= 2:
        outer = max(loops, key=lambda l: np.hypot(l[:, 0], l[:, 1]).max())
        apex_wall = round(float(np.hypot(outer[:, 0], outer[:, 1]).min() - p.bore_d / 2), 2)
    fits = bool(ext[0] <= BED_ENDER2[0] and ext[1] <= BED_ENDER2[1] and ext[2] <= BED_ENDER2[2])
    r = dict(
        version=p.version, edge_mm=p.edge,
        watertight=bool(tm.is_watertight), winding_consistent=bool(tm.is_winding_consistent),
        shells=len(parts), volume_mm3=round(float(tm.volume), 1), volume_ml=round(float(tm.volume) / 1000, 2),
        pla_mass_g_solid=round(float(tm.volume) / 1000 * 1.24, 1),
        bbox_mm=[round(float(x), 2) for x in ext], height_mm=round(H, 2),
        ideal_height_mm=round(UNIT_HEIGHT * p.edge, 2),
        apex_flat_z_mm=None if info.get("apex_flat_z") is None else round(float(info["apex_flat_z"]), 2),
        apex_flat_area_mm2=round(top_area, 1), apex_min_wall_mm=apex_wall,
        base_flat_area_mm2=round(base_area, 1), min_z=round(float(b[0][2]), 4),
        bore_d_mm=None if bore is None else round(bore, 3),
        nut_pocket_across_flats_mm=None if hexm is None else round(hexm[0], 3),
        nut_pocket_across_corners_mm=None if hexm is None else round(hexm[1], 3),
        nut_pocket_depth_mm=depth,
        euler_number=int(tm.euler_number), fits_ender2_bed=fits,
    )
    r["ok"] = bool(r["watertight"] and r["shells"] == 1 and tm.volume > 0 and abs(b[0][2]) < 1e-6 and fits
                   and bore is not None and abs(bore - p.bore_d) < 0.02
                   and (not p.base_pocket or (hexm is not None and abs(hexm[0] - p.nut_af) < 0.03
                                              and abs(depth - p.nut_depth) < 0.06)))
    return r


def report(p: ChestaParams) -> dict:
    g = geometry_check(p.edge)
    return dict(edge_mm=p.edge, ideal_height_mm=round(UNIT_HEIGHT * p.edge, 3),
                ideal_volume_ml=round(g["volume_over_edge3"] * p.edge ** 3 / 1000, 2),
                ideal_surface_area_mm2=round(g["total_area_over_edge2"] * p.edge ** 2, 1),
                dome_height_mm=round(p.dome_frac * p.edge, 2) if p.version == "rounded" else 0.0,
                geometry_check_ok=g["ok"])


def stl_bytes(tm: trimesh.Trimesh) -> bytes:
    return tm.export(file_type="stl")
