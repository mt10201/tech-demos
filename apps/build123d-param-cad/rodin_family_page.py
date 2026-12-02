"""Streamlit 'Rodin coil family' page: pendant / mini / large split coil, stand, winding stand, mold masters (mm)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import rodin_family as F

PIECES = ["Coil (whole)", "Coil halves (split)", "Stand", "Winding stand", "Mold masters"]


def sidebar():
    sb = st.sidebar
    sb.header("Rodin coil family (mm)")
    name = sb.radio("Size", list(F.PRESETS), horizontal=True,
                    format_func=lambda k: {"pendant": "Pendant 40", "mini": "Mini 55", "large": "Large 170.9"}[k])
    pieces = PIECES if name != "large" else PIECES[:4]
    piece = sb.selectbox("Piece", pieces)
    hires = sb.checkbox("Full-resolution mesh (slow; what the downloads use)", False)
    return name, piece, hires


def _pack(man):
    tm = F.to_trimesh(man)
    return np.asarray(tm.vertices), np.asarray(tm.faces), tm.export(file_type="stl"), F.check(tm)


@st.cache_data(show_spinner="Building…", max_entries=16)
def _build(name: str, piece: str, hires: bool):
    c = F.PRESETS[name]
    if piece == "Coil (whole)":
        return {"coil": _pack(F.on_bed(F.coil_mm(c, hires)))}
    if piece == "Coil halves (split)":
        out = {k: _pack(m) for k, m in F.halves_mm(c, hires).items()}
        if c.split_keys == "pegs":
            out["key_pin_x3"] = _pack(F.key_pin_mm(c))
        return out
    if piece == "Stand":
        return {"stand": _pack(F.stand_mm(c))}
    if piece == "Winding stand":
        cs = (F.LARGE,) if name == "large" else (F.PENDANT, F.MINI)
        parts, _ = F.spindle_parts(cs)
        return {k: _pack(m) for k, m in parts.items()}
    return {k: _pack(m) for k, m in F.mold_parts(c, hires).items()}


def _fig(v, f, col="#c8843f", h=520):
    fig = go.Figure(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=col,
                              flatshading=True))
    ax = dict(visible=False)
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=0, b=0), scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data"))
    return fig


def render(args) -> None:
    name, piece, hires = args
    c = F.PRESETS[name]
    st.title("Rodin coil family — pendant · mini · large split")
    st.caption("Royal cubit 523.6 mm, halving fractions only. Photo-replica crisscross lattice with the sweep tuned so "
               "each rotational direction is ONE continuous groove of N turns. No logo or maker's mark. "
               "**STL in millimetres, print pose (z = 0). Not sliced.**")
    d = F.coil_dims(c)
    m = st.columns(5)
    m[0].metric("OD", f"{c.od:g} mm", d["cubit"]["od"] or None)
    m[1].metric("ID", f"{c.id:g} mm", d["cubit"]["id"] or None)
    m[2].metric("Centre-line Ø", f"{c.centerline:g} mm", d["cubit"]["centerline"] or None)
    m[3].metric("Turns", f"{c.turns} + {c.turns}", f"sweep {c.sweep_deg:.2f}°")
    m[4].metric("Groove / min wall", f"{c.groove_w:g} × {c.groove_d:g}", f"wall {d['min_wall_mm']:.2f} mm")
    st.caption(f"Wire: {c.wire}.")
    out = _build(name, piece, hires)
    tabs = st.tabs(list(out))
    for tab, (k, (v, f, stl, ver)) in zip(tabs, out.items()):
        with tab:
            st.plotly_chart(_fig(v, f), width="stretch", key=f"fig_{name}_{piece}_{k}")
            st.download_button(f"Download {k}.stl", stl, f"rodin_{name}_{k}.stl", "model/stl", key=f"dl_{name}_{piece}_{k}")
            st.json(ver)
    with st.expander("All dimensions"):
        st.json({"coil": d, "stand": F.asdict(F.stand_dims(c)),
                 "mold": F.asdict(F.mold_dims(c)) if name != "large" else None})
