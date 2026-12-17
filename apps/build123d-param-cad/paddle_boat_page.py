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
    drive = sb.radio("Drive", ["v2", "v1"], horizontal=True,
                     format_func=lambda d: "v2: grip axle + single-strand U-path" if d == "v2" else "v1: band draped over smooth axle",
                     help="v2 (default): axle hub with a slot and hook that grips the band, and a single-strand loop (axle hub hook -> "
                          "front turning post -> back to the axle). v1: the first version.")
    L = sb.slider("Hull length (scales the hull)", 110.0, 145.0, 130.0, 1.0,
                  help="Beam = 0.5 L, deck 0.2 L, windshield top 0.346 L. 130 mm -> 130 x 65 x 45.")
    wd = sb.slider("Wheel diameter", 40.0, 56.0, 48.0, 1.0)
    n = sb.radio("Paddles per wheel", [8, 6], horizontal=True)
    pdp = sb.slider("Paddle depth (radial blade length)", 9.0, 18.0, 14.0, 0.5)
    pw = sb.slider("Paddle width (axial)", 8.0, 16.0, 12.0, 0.5)
    span = sb.slider("Band anchor-to-axle length", 50.0, 80.0, 68.0 if drive == "v2" else 65.0, 1.0, key=f"span_{drive}",
                     help="Turning/steering post centre to axle centre. v2: 68 mm with a #33 band (v2.1; was 72); v1: 65 mm with a #32.")
    num = sb.text_input("Race number (1-2 digits)", "7", max_chars=2)
    loop = sb.checkbox("Bow loop for a pull string", True)
    hub_d, hub_len, wound_r = 9.5, 9.0, 14.0
    if drive == "v2":
        with sb.expander("v2 grip hub and band pit"):
            hub_d = st.number_input("Hub diameter (grip)", 8.5, 11.0, 9.5, 0.5, help="Bigger hub = stronger, but each turn takes more band.")
            hub_len = st.number_input("Hub length", 6.0, 12.0, 9.0, 0.5)
            wound_r = st.number_input("Wound-band pit radius", 9.0, 17.0, 14.0, 0.5,
                                      help="Room reserved under the axle for the band. The wrap-mode limit is when the bundle reaches this radius.")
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
                        walls=int(walls), infill=float(infill), drive=drive, hub_d=float(hub_d), hub_len=float(hub_len),
                        wound_r=float(wound_r))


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
    st.title("Paddle-wheel speedboat — rubber-band bath toy" + (" (v2)" if p.drive == "v2" else " (v1)"))
    try:
        B.validate(p)
    except ValueError as e:
        st.error(str(e)); return
    if p.drive == "v2":
        st.caption("Original CapelDesigns design, **v2 drive**. Push one end of the band through the slot in the axle hub and slip "
                   "it over the hook on top: it cannot slip. Stretch the band forward, round the front of the smooth turning "
                   "post near the front of the cockpit and bring it back to the axle hook, then click the axle into the stern slot, push a wheel "
                   "onto each D-shaped end and roll the wheels **backward** to wind. Four printed parts, no glue, no hardware. "
                   "**STL in millimetres. Not sliced.**")
    else:
        st.caption("Original CapelDesigns design, v1 drive: the band is draped over a smooth axle and the steering post. "
                   "Roll the wheels **backward** to wind. **STL in millimetres. Not sliced.**")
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
    b, v1 = band["best"], band["v1_baseline"]
    st.markdown(f"Use a **{band['recommended']}** household band ({b['flat_len_mm']:g} mm flat, {b['width_mm']:g} mm wide) for a "
                f"{band['span_mm']:g} mm anchor-to-axle span. Tension is the same in every part of the loop (about "
                f"{b['pull_N_at_4x']} N at 4× stretch for a 3.2 mm band); the gain over v1 comes from the longer band and the grip. "
                f"**Twist mode** (the grip lets the two legs twist into a rope): about **{b['twist_turns']} turns** to 4× "
                f"stretch, **{b['twist_usable']} usable** turns, roughly **{b['run_m_twist']} m** of run. **Wrap mode** "
                f"(legs laid onto the hub, growing radius): only {b['wrap_turns']} turns / {b['run_m_wrap']} m, a floor. "
                f"v1 with its {v1['band']} band, same model: twist {v1['twist_turns']} turns (if it didn't slip), wrap {v1['wrap_turns']}. "
                "Estimates (neo-Hookean band, 50 % paddle slip); stop winding at the first kink or coil in the rope.")
    st.dataframe(band["table"], hide_index=True)
    st.subheader("Float & stability"); st.json(fl)
    st.subheader("Fit checks"); st.json(fit)
    st.subheader("Layout"); st.json(rep)
