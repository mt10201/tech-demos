"""Streamlit 'Fibonacci cone jig' page: golden-pitch cone coil-winding jig with a 9-point index ring (mm)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import fib_cone_jig as F


def sidebar() -> F.ConeParams:
    sb = st.sidebar
    sb.header("Fibonacci cone jig (mm)")
    size = sb.radio("Size", list(F.SIZES), index=1, horizontal=True,
                    format_func=lambda s: f"{s} ({F.SIZES[s].base_od:.4g}x{F.SIZES[s].height:g})",
                    help="Royal cubit 523.6 mm, halving fractions only: " + "; ".join(f"{k}: {v.note}" for k, v in F.SIZES.items()))
    wire = sb.radio("Wire", list(F.WIRES), horizontal=True, format_func=lambda w: f"{w} mm")
    hand = sb.radio("Hand", list(F.HANDS), horizontal=True,
                    help="CW: the wire climbs clockwise seen from above; numbers 1-8 run clockwise from 9 (Rodin diagram). CCW = mirror.")
    with sb.expander("Groove and features"):
        fpr = st.slider("First (top) pitch / wire", 1.3, 2.5, 1.6, 0.05, help="Axial rise of the top turn; each turn below is x1.618.")
        clr = st.slider("Seat clearance (seat dia = wire + this)", 0.1, 0.6, 0.3, 0.05)
        dr = st.slider("Groove depth / wire", 0.4, 0.8, 0.6, 0.05)
        kerf = st.checkbox("Lift kerf (1.2 mm)", True)
        hexs = st.checkbox("1/4 in hex socket in the base", True)
    return F.size_params(size, float(wire), hand, first_pitch_ratio=float(fpr), seat_clear=float(clr),
                         depth_ratio=float(dr), kerf=bool(kerf), hex_socket=bool(hexs))


@st.cache_data(show_spinner="Building cone jig…", max_entries=12)
def _build(p: F.ConeParams):
    tm, h = F.build(p)
    ver = F.verify(p, tm); ver.update(F.overhang_report(tm))
    w = F.wire_path(p, h)
    return np.asarray(tm.vertices), np.asarray(tm.faces), F.stl_bytes(tm), ver, w


def render(p: F.ConeParams) -> None:
    st.title("Fibonacci cone coil-winding jig — golden pitch, 9-point index ring")
    try:
        rep = F.report(p)
    except ValueError as e:
        st.error(str(e)); return
    st.caption("Bend the wire end 90° into the start hole at notch 9, wind up the golden groove (each turn's rise is ×1.618 "
               "the one above it), tuck the tail into the top hole. To release: thread a twist-tie down the lift kerf under "
               "every turn, tie it, then lift each turn out from the top. Print base-down, no supports. **STL in mm. Not sliced.**")
    c = st.columns(4)
    c[0].metric("Turns", f"{rep['turns']:.2f}")
    c[1].metric("Top pitch → bottom", f"{rep['pitches_axial_mm_top_to_base'][0]:.1f} → {max(rep['pitches_axial_mm_top_to_base']):.1f} mm")
    c[2].metric("Wire length", f"{rep['wire_length_mm']:.0f} mm")
    c[3].metric("Min ridge", f"{rep['min_ridge_mm']:.2f} mm")
    st.write("Cubit: " + (", ".join(f"**{k}** = {v}" for k, v in rep["cubit"].items()) or "off-cubit"))
    v, f, stl, ver, w = _build(p)
    if not ver["ok"] or ver["steep_overhang_area_mm2"] > 0:
        st.error("Check failed: " + str(ver))
    fig = go.Figure([go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color="#2a6b73", flatshading=True, name="jig"),
                     go.Scatter3d(x=w[:, 0], y=w[:, 1], z=w[:, 2], mode="lines", line=dict(color="#c8743a", width=6), name="wire")])
    ax = dict(visible=False)
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data"))
    st.plotly_chart(fig, width="stretch", key="cone")
    st.download_button("Download STL", stl, f"fibcone_{p.size}_{p.wire:.1f}mm_{p.hand}.stl", "model/stl", key="dl_cone")
    st.subheader("Dimensions"); st.json(rep)
    st.subheader("Mesh checks"); st.json(ver)
