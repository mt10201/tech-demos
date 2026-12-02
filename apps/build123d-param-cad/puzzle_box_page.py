"""Streamlit 'Puzzle box' page: the Nine Gate mechanical puzzle box (main 130.9 / mini 65.45 mm), posed in any state."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import puzzle_box as P

COL = dict(shell="#33383f", left_panel="#5a6068", front_panel="#5a6068", dial="#c99a48", bar="#c23a2e", drawer="#a8784c")


def sidebar():
    sb = st.sidebar
    sb.header("Nine Gate puzzle box (mm)")
    size = sb.radio("Size", list(P.SIZES), horizontal=True,
                    format_func=lambda s: f"{s} ({P.SIZES[s].S:g} mm)",
                    help="main: 130.9 mm cube = 1/4 royal cubit, dial 65.45 = 1/8. mini: 65.45 cube = 1/8, dial 32.725 = 1/16.")
    p = P.SIZES[size]
    sb.caption("Pose the box (the solution order is 1 -> 4):")
    lift = sb.slider("1. Left panel up (mm)", 0.0, float(p.lift), 0.0, 0.5)
    reading = sb.slider("2. Dial reading", 1.0, 9.0, 1.0, 0.25, help="3 = press point, 6 = bar retracted, 9 = lift-off")
    down = sb.slider("2. Dial pressed (mm)", 0.0, float(p.travel), 0.0, 0.25)
    fdx = sb.slider("3. Front panel slid right (mm)", 0.0, float(p.S + 5), 0.0, 1.0)
    ddy = sb.slider("4. Drawer pulled (mm)", 0.0, float(p.S), 0.0, 1.0)
    dl = sb.slider("Dial lifted off (mm)", 0.0, float(p.S * 0.5), 0.0, 0.5)
    hide = sb.multiselect("Hide parts", list(P.PART_ORDER), default=[])
    s = P.State(left_lift=lift, psi=P.reading_to_psi(1) + (reading - 1) * P.STEP_DEG, down=down, front_dx=fdx, drawer_dy=ddy, dial_lift=dl)
    return size, s, hide


@st.cache_resource(show_spinner="Building the six parts (build123d)…", max_entries=2)
def _parts(size: str):
    p = P.SIZES[size]
    parts = P.build_parts(p)
    meshes = {k: P.to_trimesh(v, 0.03, 0.12) for k, v in parts.items()}
    return parts, meshes, P.Sim(p, meshes)


@st.cache_data(show_spinner="Exporting STLs…", max_entries=2)
def _stl_zip(size: str) -> bytes:
    p = P.SIZES[size]
    _, meshes, _ = _parts(size)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k in P.PART_ORDER:
            z.writestr(f"nine_gate_{size}_{k}.stl", P.print_mesh(p, k, meshes[k]).export(file_type="stl"))
    return buf.getvalue()


@st.cache_data(show_spinner="Running the mechanism check (every step + wrong moves)…", max_entries=2)
def _mech(size: str):
    _, meshes, _ = _parts(size)
    return P.mechanism_check(P.SIZES[size], meshes, fine=False)


def render(args) -> None:
    size, s, hide = args
    p = P.SIZES[size]
    st.title("Nine Gate — 4-step mechanical puzzle box")
    st.caption("A plain cube with a raised 1–9 dial on top. **Solution:** 1) slide the left panel up until it stops; "
               "2) turn the dial to 3, press it down, turn on to 6; 3) slide the front panel right and off; 4) pull out the drawer. "
               "At 9 the dial lifts out (secret pocket on the main box). No hardware; every part prints flat with no supports. **STL in mm. Not sliced.**")
    rep = P.report(p)
    c = st.columns(4)
    c[0].metric("Cube", f"{p.S:g} mm")
    c[1].metric("Dial OD", f"{p.dial_od:g} mm")
    c[2].metric("Drawer inside", " x ".join(f"{v:.4g}" for v in rep["drawer_inner_mm"]))
    c[3].metric("Clearance", f"{p.slide_clr:g} / {p.dial_clr:g} mm", help="sliders / dial, per side")
    st.write("Cubit: " + ", ".join(f"**{k}** = {v}" for k, v in rep["cubit"].items()))
    if not rep["checks"]["ok"]:
        st.error("Design check failed: " + "; ".join(rep["checks"]["failures"]))
    parts, meshes, sim = _parts(size)
    hits = sim.overlaps(s)
    if hits:
        st.warning("This pose is not reachable — parts interfere: " + ", ".join(f"{a}/{b} {v:.1f} mm³" for (a, b), v in hits.items()))
    else:
        st.success("Pose is interference-free.")
    data = []
    for k in P.PART_ORDER:
        if k in hide:
            continue
        m = meshes[k].copy(); m.apply_transform(P.pose(p, k, s))
        v, f = m.vertices, m.faces
        data.append(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=COL[k], flatshading=True,
                              name=P.PART_LABEL[k], showlegend=True))
    ax = dict(visible=False)
    fig = go.Figure(data)
    fig.update_layout(height=680, margin=dict(l=0, r=0, t=0, b=0), scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data",
                      camera=dict(eye=dict(x=-1.5, y=-1.9, z=1.1))))
    st.plotly_chart(fig, width="stretch", key="pbox")
    st.download_button("Download all 6 STLs (print orientation, zip)", _stl_zip(size), f"nine_gate_{size}_stl.zip", "application/zip", key="dl_pbox")
    if st.button("Run mechanism check", key="mech"):
        r = _mech(size)
        (st.success if r["ok"] else st.error)("Mechanism check " + ("passed" if r["ok"] else "FAILED"))
        st.table([{"move": a["move"], "free": a["free"]} for a in r["allowed"]])
        st.table([{"wrong move": a["move"], "blocked": a["blocked"], "first hit": str(a["first_hit"])} for a in r["blocked"]])
    st.subheader("Dimensions"); st.json(rep)
    st.subheader("Parts and print orientation")
    st.table([{"part": P.PART_LABEL[k], "print": P.PRINT_NOTE[k]} for k in P.PART_ORDER])
