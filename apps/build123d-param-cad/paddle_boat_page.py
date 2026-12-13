"""Streamlit 'Paddle-wheel boat' page: rubber-band paddle-wheel bath-toy speedboat (mm)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import trimesh

import paddle_boat as B


def sidebar() -> B.BoatParams:
    sb = st.sidebar
    sb.header("Paddle-wheel speedboat (mm)")
    L = sb.slider("Hull length (scales the hull)", 110.0, 145.0, 130.0, 1.0,
                  help="Beam = 0.5 L, deck 0.2 L, windshield top 0.346 L. 130 mm -> 130 x 65 x 45.")
    wd = sb.slider("Wheel diameter", 40.0, 56.0, 48.0, 1.0)
    n = sb.radio("Paddles per wheel", [8, 6], horizontal=True)
    pdp = sb.slider("Paddle depth (radial blade length)", 9.0, 18.0, 14.0, 0.5)
    pw = sb.slider("Paddle width (axial)", 8.0, 16.0, 12.0, 0.5)
    span = sb.slider("Band anchor-to-axle length", 50.0, 80.0, 65.0, 1.0,
                     help="Steering-post centre to axle centre. 65 mm suits a #32 band (3 in x 1/8 in).")
    num = sb.text_input("Race number (1-2 digits)", "7", max_chars=2)
    loop = sb.checkbox("Bow loop for a pull string", True)
    with sb.expander("Fits and float"):
        fit = st.number_input("Wheel bore clearance per side (push fit)", 0.05, 0.40, 0.20, 0.05)
        run = st.number_input("Axle slot running clearance per side", 0.20, 0.60, 0.35, 0.05)
        lip = st.number_input("Slot retaining lip per side", 0.0, 0.8, 0.55, 0.05,
                              help="Slot mouth = axle + 2x(running clearance - lip). 0.55 -> 6.6 mm mouth on a 7 mm axle.")
        sub = st.number_input("Paddle-tip depth target below waterline", 6.0, 14.0, 10.0, 0.5,
                              help="The axle height is solved from the floating waterline to hit this.")
        walls = st.number_input("Walls (float model)", 2, 6, 3, 1)
        infill = st.number_input("Sparse infill (float model)", 0.05, 0.40, 0.15, 0.05)
    return B.BoatParams(hull_length=float(L), wheel_d=float(wd), paddles=int(n), paddle_depth=float(pdp),
                        paddle_width=float(pw), band_span=float(span), race_number=num.strip() or "7", bow_loop=bool(loop),
                        fit_clear=float(fit), run_clear=float(run), snap_lip=float(lip), submersion=float(sub),
                        walls=int(walls), infill=float(infill))


@st.cache_data(show_spinner="Building boat, solving the waterline…", max_entries=6)
def _build(p: B.BoatParams):
    q, out, lay = B.build(p)
    fl = B.float_check(q, out, lay)
    ver = B.verify(q, out, lay)
    A = B.assembled(out, lay)
    A["band"] = B.band_mesh(lay)
    T = trimesh.transformations.rotation_matrix(fl["_theta"], [0, 1, 0], point=fl["_CG"])
    pack = lambda tm: (np.asarray(tm.vertices), np.asarray(tm.faces))
    flo = {}
    for k, m in A.items():
        c = m.copy(); c.apply_transform(T); flo[k] = pack(c)
    parts = {k: (*pack(out[k]), B.stl_bytes(out[k]), ver[k]) for k in ("hull", "axle", "wheel_8paddle", "wheel_6paddle")}
    return (B.params_dict(q), lay, {k: v for k, v in fl.items() if not k.startswith("_")}, fl["_zw"], ver["fit"],
            parts, {k: pack(m) for k, m in A.items()}, flo, B.band_recommendation(q, lay), B.report(q, lay))


COL = {"hull": "#d9302a", "axle": "#404048", "wheel_L": "#f7cc1a", "wheel_R": "#f7cc1a", "band": "#f08c26"}


def _fig(parts, h=520, water=None):
    fig = go.Figure()
    for (v, f), col, name in parts:
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color=col,
                                name=name, flatshading=True))
    if water is not None:
        x = [-90, 90, 90, -90]; y = [-70, -70, 70, 70]
        fig.add_trace(go.Mesh3d(x=x, y=y, z=[water] * 4, i=[0, 0], j=[1, 2], k=[2, 3], color="#4d9ef2", opacity=0.35, name="water"))
    ax = dict(visible=False)
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=0, b=0), scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data"))
    return fig


def render(p: B.BoatParams) -> None:
    st.title("Paddle-wheel speedboat — rubber-band bath toy")
    try:
        B.validate(p)
    except ValueError as e:
        st.error(str(e)); return
    st.caption("Original CapelDesigns design. Hook a rubber band over the steering post in the cockpit, run it back "
               "along the channel and loop it over the middle of the axle. Click the axle into the stern slot, push a "
               "wheel onto each D-shaped end until the axle is flush, roll the wheels **backward** to wind, set it in "
               "the water and let go. Four printed parts, no glue, no hardware. **STL in millimetres. Not sliced.**")
    q, lay, fl, zw, fit, parts, A, flo, band, rep = _build(p)
    c = st.columns(5)
    c[0].metric("Total mass", f"{fl['total_mass_g']} g")
    c[1].metric("Draft (mid)", f"{fl['draft_mean_mm']} mm", help=f"stern {fl['draft_stern_mm']} / bow {fl['draft_bow_mm']} mm")
    c[2].metric("Trim", f"{abs(fl['trim_deg'])}° {fl['trim_note']}")
    c[3].metric("Paddle depth in water", f"{fl['paddle_tip_submersion_mm']} mm")
    c[4].metric("Roll GM", f"{fl['GM_roll_mm']} mm", help="Metacentric height; positive = self-righting in roll")
    bad = [k for k, v in parts.items() if not v[3]["ok"]] + ([] if fit["ok"] else ["fit"])
    if bad:
        st.error("Check failed: " + ", ".join(bad))
    if not (fl["roll_stable"] and fl["pitch_stable"]):
        st.error("Not statically stable with these settings.")
    if fl["trim_deg"] < -4.0:
        st.warning("Floats noticeably bow-up (more than 4°). A longer hull or smaller wheels levels it.")
    if fl["freeboard_mid_mm"] < 8.0:
        st.warning("Low freeboard (< 8 mm): splashes may fill the cockpit.")
    t0, t1 = st.columns(2)
    with t0:
        st.markdown("**Assembled**")
        st.plotly_chart(_fig([(A[k], COL[k], k) for k in A]), width="stretch", key="asm")
    with t1:
        st.markdown("**Floating (waterline solved)**")
        st.plotly_chart(_fig([(flo[k], COL[k], k) for k in flo], water=zw), width="stretch", key="float")
    names = {"hull": "paddle_boat_hull", "axle": "paddle_boat_axle", "wheel_8paddle": "paddle_boat_wheel_8paddle",
             "wheel_6paddle": "paddle_boat_wheel_6paddle"}
    tabs = st.tabs(["Hull", "Axle", "Wheel (8 paddles) x2", "Wheel (6 paddles) x2"])
    for tab, (k, (v, f, stl, ver)) in zip(tabs, parts.items()):
        with tab:
            col = "#f7cc1a" if k.startswith("wheel") else COL.get(k, "#888")
            st.plotly_chart(_fig([((v, f), col, k)], 420), width="stretch", key=f"fig_{k}")
            st.download_button(f"Download {names[k]}.stl", stl, f"{names[k]}.stl", "model/stl", key=f"dl_{k}")
            st.json(ver)
    st.subheader("Rubber band")
    st.markdown(f"Use a **{band['recommended']}** household rubber band for a {band['span_mm']:g} mm anchor-to-axle length: "
                f"about {band['est_turns']} winding turns, roughly {band['est_run_m']} m of run (estimate, ~50 % paddle slip). "
                "The band's flat length should be about 1.05–1.35× the span: slack enough to wind easily, short enough "
                "to stay tight. A wide #64 is stronger but tends to spin the paddles.")
    st.dataframe(band["table"], hide_index=True)
    st.subheader("Float & stability"); st.json(fl)
    st.subheader("Fit checks"); st.json(fit)
    st.subheader("Layout"); st.json(rep)
