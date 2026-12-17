"""Streamlit 'Chestahedron' page: Frank Chester's chestahedron with an integral round shank for drill-spun water tests (mm)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import chestahedron as C

NOTES = """
**Use.** Chuck the round shank directly in the drill. No rod or nuts. The piece is fully solid, with no holes.

**Printing.** Print base down, shank up (no supports needed). In Orca, use a height-range modifier (or a modifier
mesh) with **100 % infill on the shank** and the shank-to-body junction so the shank does not snap in the chuck.
Use low to medium drill speed.

**Test.** Run straight down first, then tilt the drill about 36° from vertical, as Chester did. Add dye or pepper to
show the flow and film in slow motion.

**Shank.** Round (cylindrical, not hex, so it disturbs the water less), coaxial with the 3-fold axis, growing straight
out of the pointed apex. It is buried 20 mm into the body, where the faces have narrowed to its diameter, and the flat
version gets a small 1 mm fillet where it meets the faces. The pointed apex is kept; its tip ends up inside the shank.
The shank length is capped so the total height stays at or below 195 mm.

**Rounded version.** Each face is domed outward (soap-bubble style) while the original edges stay crisp. The domed base
is cut flat at the base plane so the part sits flat on the bed. The shank is unioned as a mesh. STL only.

Reference: [frankchester.com/chestahedron-calculations](https://frankchester.com/chestahedron-calculations).
STL and STEP are in millimetres. Not sliced.
"""


def sidebar() -> C.ChestaParams:
    sb = st.sidebar
    sb.header("Chestahedron with shank (mm)")
    ver = sb.radio("Version", list(C.VERSIONS), horizontal=True,
                   format_func=lambda v: "Flat (exact facets)" if v == "flat" else "Rounded (soap-bubble)")
    edge = sb.slider("Triangle edge length", 25.0, 90.0, 50.0, 1.0,
                     help="50 mm -> apex height 62.8 mm.")
    dome = 0.08
    if ver == "rounded":
        dome = sb.slider("Dome height (% of edge)", 2.0, 15.0, 8.0, 0.5) / 100.0
    sd = sb.slider("Shank diameter", 6.0, 13.0, 10.0, 0.5)
    max_len = C.MAX_TOTAL_HEIGHT - C.UNIT_HEIGHT * float(edge)
    top = float(min(150.0, np.floor(max_len)))
    sl = sb.slider("Shank free length beyond the apex", 40.0, top, float(min(90.0, top)), 1.0,
                   key=f"shank_len_{edge:.0f}",
                   help=f"Total height = apex ({C.UNIT_HEIGHT * edge:.1f} mm) + this. Capped at {top:.0f} mm so the "
                        f"total stays <= {C.MAX_TOTAL_HEIGHT:.0f} mm.")
    fil = 1.0
    if ver == "flat":
        fil = sb.slider("Junction fillet radius (flat version)", 0.0, 2.0, 1.0, 0.25)
    return C.ChestaParams(edge=float(edge), version=ver, dome_frac=float(dome), shank_d=float(sd),
                          shank_len=float(sl), fillet_r=float(fil))


@st.cache_data(show_spinner="Building chestahedron…", max_entries=8)
def _build(p: C.ChestaParams):
    tm, info = C.build(p)
    ver = C.verify(p, tm, info)
    step = C.step_bytes(p) if p.version == "flat" else None
    return np.asarray(tm.vertices), np.asarray(tm.faces), C.stl_bytes(tm), step, ver


def _fig(v, f, h=640):
    fig = go.Figure(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                              color="#7fb3ee", flatshading=True,
                              lighting=dict(ambient=0.85, diffuse=0.7, specular=0.25, roughness=0.6),
                              lightposition=dict(x=100, y=-200, z=300)))
    ax = dict(visible=False)
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white",
                      scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data", bgcolor="white",
                                 camera=dict(eye=dict(x=1.4, y=-1.4, z=0.5))))
    return fig


def render(p: C.ChestaParams) -> None:
    st.title("Chestahedron — integral round shank for drill tests")
    st.caption("Frank Chester's 7-faced solid (4 equilateral triangles + 3 equal-area kites), fully solid, with a round "
               "shank growing out of the pointed apex so it can be chucked straight in a drill and spun in water.")
    try:
        v, f, stl, step, ver = _build(p)
    except Exception as e:  # noqa: BLE001
        st.error(f"Build failed: {e}")
        return
    c = st.columns(4)
    c[0].metric("Edge", f"{p.edge:.0f} mm")
    c[1].metric("Total height", f"{ver['total_height_mm']:.1f} mm",
                help=f"apex {ver['apex_height_mm']:.2f} mm + shank {ver['shank_free_length_mm']:.1f} mm")
    c[2].metric("Size X x Y", f"{ver['bbox_mm'][0]:.1f} x {ver['bbox_mm'][1]:.1f} mm")
    c[3].metric("Volume", f"{ver['volume_ml']:.1f} ml", help=f"~{ver['pla_mass_g_solid']} g solid PLA")
    if ver["shank_len_capped"]:
        st.warning("Shank length capped so the total height stays at or below 195 mm.")
    if not ver["ok"]:
        st.error("Check failed, see verification below.")
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(_fig(v, f), width="stretch", key="chesta_fig")
    with right:
        tag = f"{int(round(p.edge))}mm_shank{p.shank_d:g}"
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
