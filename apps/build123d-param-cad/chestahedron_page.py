"""Streamlit 'Chestahedron' page: Frank Chester's chestahedron on an M6 rod for drill-spun water tests (mm)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import chestahedron as C

NOTES = """
**Use.** Put a 250–300 mm M6 threaded rod through the bore, with a nut and washer on each end. The bottom nut sits in
the recessed hex pocket in the base; the top nut and washer bear on the small flat at the apex end. Chuck the plain rod
end in the drill. For 1/4 in (6.35 mm) steel rod set the bore to about 6.6 mm.

**Test.** Spin slowly at first, straight down, then tilted about 36° from vertical. Add a drop of food colouring or a
pinch of ground pepper to show the flow, and film in slow motion.

**Apex flat.** The pointed apex sits on the spin axis, so the 6.5 mm bore breaks out through the three kite faces near
the top and would leave three thin prongs. The top is therefore cut flat about 11.5 mm below the ideal apex, where the
wall around the bore is at least 2 mm. That flat is the seat for the top washer.

**Rounded version.** Each face is domed outward (soap-bubble style) while the original edges stay crisp. The domed base
is cut flat at the base plane so the part sits flat on the bed. STL only (mesh surface).

Reference: [frankchester.com/chestahedron-calculations](https://frankchester.com/chestahedron-calculations).
STL and STEP are in millimetres. Not sliced.
"""


def sidebar() -> C.ChestaParams:
    sb = st.sidebar
    sb.header("Chestahedron drill rod (mm)")
    ver = sb.radio("Version", list(C.VERSIONS), horizontal=True,
                   format_func=lambda v: "Flat (exact facets)" if v == "flat" else "Rounded (soap-bubble)")
    edge = sb.slider("Triangle edge length", 25.0, 90.0, 50.0, 1.0,
                     help="50 mm -> ideal height 62.8 mm. Fits the Ender 2 (150 x 150 x 200) and the P1S.")
    dome = 0.08
    if ver == "rounded":
        dome = sb.slider("Dome height (% of edge)", 2.0, 15.0, 8.0, 0.5) / 100.0
    bore = sb.number_input("Bore diameter", 4.0, 10.0, 6.5, 0.05,
                           help="6.5 mm for M6 threaded rod; about 6.6 mm for 1/4 in steel rod.")
    with sb.expander("Nut pocket and apex flat"):
        pocket = st.checkbox("Base hex pocket for M6 nut", True)
        af = st.number_input("Pocket across flats", 9.5, 12.0, 10.3, 0.05)
        dep = st.number_input("Pocket depth", 3.0, 8.0, 5.5, 0.1)
        flat = st.checkbox("Flat at apex end for top washer", True)
        drop = st.number_input("Apex flat drop below ideal apex (0 = auto, wall >= 2 mm)", 0.0, 25.0, 0.0, 0.5)
    return C.ChestaParams(edge=float(edge), version=ver, dome_frac=float(dome), bore_d=float(bore), nut_af=float(af),
                          nut_depth=float(dep), base_pocket=bool(pocket), apex_flat=bool(flat), apex_flat_drop=float(drop))


@st.cache_data(show_spinner="Building chestahedron…", max_entries=8)
def _build(p: C.ChestaParams):
    tm, info = C.build(p)
    ver = C.verify(p, tm, info)
    step = C.step_bytes(p) if p.version == "flat" else None
    return np.asarray(tm.vertices), np.asarray(tm.faces), C.stl_bytes(tm), step, ver


def _fig(v, f, edges: bool, h=560):
    fig = go.Figure(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                              color="#4f86c6", flatshading=True, lighting=dict(ambient=0.55, diffuse=0.8)))
    if edges:  # ideal edges of the flat solid for reference
        pass
    ax = dict(visible=False)
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=0, b=0),
                      scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data",
                                 camera=dict(eye=dict(x=1.5, y=-1.5, z=0.8))))
    return fig


def render(p: C.ChestaParams) -> None:
    st.title("Chestahedron — drill-rod water test piece")
    st.caption("Frank Chester's 7-faced solid (4 equilateral triangles + 3 equal-area kites), mounted on a rod along "
               "its 3-fold axis so it can be spun in water with a drill.")
    try:
        v, f, stl, step, ver = _build(p)
    except Exception as e:  # noqa: BLE001
        st.error(f"Build failed: {e}")
        return
    rep = C.report(p)
    c = st.columns(4)
    c[0].metric("Edge", f"{p.edge:.0f} mm")
    c[1].metric("Height (with apex flat)", f"{ver['height_mm']:.1f} mm", help=f"ideal apex height {rep['ideal_height_mm']} mm")
    c[2].metric("Size X x Y", f"{ver['bbox_mm'][0]:.1f} x {ver['bbox_mm'][1]:.1f} mm")
    c[3].metric("Volume", f"{ver['volume_ml']:.1f} ml")
    if not ver["ok"]:
        st.error("Check failed, see verification below.")
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(_fig(v, f, False), width="stretch", key="chesta_fig")
    with right:
        tag = f"{int(round(p.edge))}mm"
        st.download_button(f"Download chestahedron_{p.version}_{tag}.stl", stl,
                           f"chestahedron_{p.version}_{tag}.stl", "model/stl", key="chesta_stl")
        if step is not None:
            st.download_button(f"Download chestahedron_flat_{tag}.step", step,
                               f"chestahedron_flat_{tag}.step", "application/step", key="chesta_step")
        st.subheader("Verification")
        st.json(ver)
    st.markdown(NOTES)
    with st.expander("Geometry check of the ideal chestahedron (unit edge)"):
        st.json(C.geometry_check(1.0))
