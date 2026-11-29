"""Inside the Dengue Forecast: the Streamlit edition.

A port of the 99.512 group-project simulation lab. Five acts, one per presenter,
each a piece of Maths for AI applied to real Singapore dengue data.
Run with:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dengue_core as dc

st.set_page_config(page_title="Inside the Dengue Forecast", page_icon="🦟", layout="wide")

# ---------------------------------------------------------------- look and feel
INK, MUTED, LINE = "#1E2A38", "#7D8590", "#D9D3C7"
HOT, WARM, ACC, ACC_SOFT = "#E4572E", "#F5C6B4", "#1F7A8C", "#BFDCE2"
CARD, LAND, BG = "#FFFFFF", "#E6E1D6", "#F7F4EE"
FONT = "IBM Plex Sans, Helvetica, Arial, sans-serif"
MONO = "IBM Plex Mono, Menlo, monospace"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.01em; color: #1E2A38; }
h1 { font-size: 2.6rem !important; line-height: 1.1 !important; }
.block-container { padding-top: 3.6rem; max-width: 1180px; }
.eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; letter-spacing: 0.14em; text-transform: uppercase; color: #1F7A8C; margin-bottom: 0.2rem; }
.lede { font-size: 1.12rem; color: #3A4654; max-width: 68ch; }
.formula { font-family: 'IBM Plex Mono', monospace; background: #FFFFFF; border: 1px solid #D9D3C7; border-left: 4px solid #1F7A8C; border-radius: 6px; padding: 0.7rem 0.9rem; margin: 0.6rem 0 0.9rem; font-size: 0.92rem; }
.analogy { font-style: italic; color: #3A4654; border-left: 3px solid #E4572E; padding-left: 0.8rem; margin: 0.6rem 0; }
.found { background: #1E2A38; color: #F3F1EC; border-radius: 10px; padding: 1rem 1.2rem; margin: 0.8rem 0 0.4rem; }
.found b { color: #FFB59E; }
.found .lbl { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: #9FC9D1; margin-bottom: 0.3rem; }
.bridge { font-family: 'Fraunces', Georgia, serif; font-size: 1.15rem; color: #1E2A38; border-top: 1px solid #D9D3C7; padding-top: 0.8rem; margin-top: 1.2rem; }
.note { font-size: 0.86rem; color: #5B6572; }
.legend span { display: inline-block; margin-right: 1rem; font-size: 0.85rem; color: #3A4654; }
.legend i { display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 2px; margin-right: 0.35rem; vertical-align: -1px; }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; font-size: 1.45rem; }
[data-testid="stSidebar"] { background: #1E2A38; }
[data-testid="stSidebar"] * { color: #E9E5DC !important; }
[data-testid="stSidebar"] .eyebrow { color: #9FC9D1 !important; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training the model on 3,879 area-weeks…")
def get_lab():
    return dc.load()


@st.cache_data(show_spinner="Resampling 1,000 alternative histories…")
def get_boot():
    return dc.bootstrap(get_lab(), 1000, 42)


lab = get_lab()
n = len(lab.areas)
T = len(lab.weeks)
AB = [dc.abbr(a) for a in lab.areas]
TITLE = [dc.title(a) for a in lab.areas]
DATA_IDX = {a: i for i, a in enumerate(lab.areas)}


def wk_label(t: int) -> str:
    return lab.weeks[t].strftime("%-d %b %Y")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def found(html: str):
    st.markdown(f'<div class="found"><div class="lbl">What we found</div>{html}</div>', unsafe_allow_html=True)


def fig_layout(fig, h=420, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=INK, size=12), **kw)
    return fig


# ---------------------------------------------------------------- the map
# Polygons are drawn as filled shapes on plain axes (no tile or topojson download), so the map
# works offline and on any host.
def _rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    xs, ys = [], []
    for poly in polys:
        ring = poly[0]
        xs += [p[0] for p in ring] + [None]
        ys += [p[1] for p in ring] + [None]
    return xs, ys


SHAPES = {f["id"]: _rings(f["geometry"]) for f in lab.geojson["features"]}
OTHER = [f["id"] for f in lab.geojson["features"] if not f["properties"]["data"]]
FILL = {"": CARD, "warm": WARM, "hot": HOT, "acc": ACC}


def base_map(fills, hovers, outline=None):
    fig = go.Figure()
    for nm in OTHER:
        x, y = SHAPES[nm]
        fig.add_scatter(x=x, y=y, fill="toself", fillcolor=LAND, mode="lines", line=dict(color=BG, width=0.8),
                        hoveron="fills", text=f"{dc.title(nm)}: no dengue data", hoverinfo="text")
    for i, a in enumerate(lab.areas):
        x, y = SHAPES[a]
        sel = outline == i
        fig.add_scatter(x=x, y=y, fill="toself", fillcolor=fills[i], mode="lines",
                        line=dict(color=ACC if sel else "#8F959C", width=3 if sel else 0.7),
                        hoveron="fills", text=hovers[i], hoverinfo="text")
    return fig


def finish_map(fig, h):
    fig_layout(fig, h, showlegend=False, dragmode=False, hoverlabel=dict(font_family=FONT),
               xaxis=dict(visible=False, fixedrange=True), yaxis=dict(visible=False, scaleanchor="x", fixedrange=True))
    return fig


def make_map(state, labels=None, edges=None, outline=None, h=470):
    """state: 35 strings in {'', 'warm', 'hot', 'acc'}; labels: 35 strings drawn under the abbreviations."""
    hovers = [f"<b>{TITLE[i]}</b><br>{lab.deg[i]} borders" for i in range(n)]
    fig = base_map([FILL[s] for s in state], hovers, outline)
    if outline is not None:  # draw the selected outline again on top so neighbours do not hide it
        x, y = SHAPES[lab.areas[outline]]
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=ACC, width=3), hoverinfo="skip")
    if edges:
        ex, ey = [], []
        for i, j in edges:
            a, b = lab.label_xy[lab.areas[i]], lab.label_xy[lab.areas[j]]
            ex += [a[0], b[0], None]
            ey += [a[1], b[1], None]
        fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color=ACC, width=2.2), hoverinfo="skip")
    xs = [lab.label_xy[a][0] for a in lab.areas]
    ys = [lab.label_xy[a][1] for a in lab.areas]
    fig.add_scatter(x=xs, y=ys, mode="text", text=AB, hoverinfo="skip",
                    textfont=dict(family=MONO, size=9, color=["#FFFFFF" if s in ("hot", "acc") else INK for s in state]))
    if labels is not None:
        fig.add_scatter(x=xs, y=[y - 0.0075 for y in ys], mode="text", text=labels, hoverinfo="skip",
                        textfont=dict(family=MONO, size=12, color=ACC))
    return finish_map(fig, h)


def legend(items):
    st.markdown('<div class="legend">' + "".join(f'<span><i style="background:{c};border:1px solid #8F959C"></i>{t}</span>'
                                                  for c, t in items) + "</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- navigation
ACTS = ["The question", "Act 1 · The map", "Act 2 · The long run", "Act 3 · Learning",
        "Act 4 · The alarm", "Act 5 · Skill or luck", "The thread"]
with st.sidebar:
    st.markdown('<div class="eyebrow">99.512 Maths for AI · group project</div>', unsafe_allow_html=True)
    st.markdown("### Inside the Dengue Forecast")
    page = st.radio("Go to", ACTS, label_visibility="collapsed")
    st.markdown("---")
    st.markdown(
        "<div class='note'>Real SGCharts weeks, 2013–2020 · 35 planning areas · URA Master Plan 2019 boundaries. "
        "Every figure is computed live from the data.</div>",
        unsafe_allow_html=True,
    )

# ================================================================= THE QUESTION
if page == ACTS[0]:
    st.markdown('<div class="eyebrow">Five acts · one question</div>', unsafe_allow_html=True)
    st.title("The maths hiding inside a dengue forecast")
    st.markdown(
        '<p class="lede">Every week, inspection teams can only check a handful of Singapore’s 35 planning areas. '
        "Which ones? This lab follows that one question through five acts, each a piece of Maths for AI, using real "
        "data from our DengueWatch project.</p>",
        unsafe_allow_html=True,
    )
    # animated replay of every real week: frames only change the 35 fill colours
    t0 = next(t for t, d in enumerate(lab.weeks) if d.year == 2019)
    order = list(range(t0, T)) + list(range(0, t0))

    def fills_at(t):
        return [HOT if v >= 3 else WARM if v > 0 else CARD for v in lab.N[:, t]]

    fig = base_map(fills_at(t0), [f"<b>{TITLE[i]}</b>" for i in range(n)])
    xs = [lab.label_xy[a][0] for a in lab.areas]
    ys = [lab.label_xy[a][1] for a in lab.areas]
    fig.add_scatter(x=xs, y=ys, mode="text", text=AB, hoverinfo="skip", textfont=dict(family=MONO, size=9, color=INK))
    idx = list(range(len(OTHER), len(OTHER) + n))
    frames, steps = [], []
    for t in order:
        k = int((lab.N[:, t] >= 3).sum())
        name = f"{wk_label(t)} · {k} hotspot area{'s' if k != 1 else ''}"
        frames.append(go.Frame(name=name, data=[go.Scatter(fillcolor=c) for c in fills_at(t)], traces=idx))
        steps.append(dict(method="animate", label=lab.weeks[t].strftime("%b %Y"),
                          args=[[name], dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))]))
    fig.frames = frames
    finish_map(fig, 540)
    fig.update_layout(
        margin=dict(l=10, r=10, t=50, b=70),
        updatemenus=[dict(type="buttons", x=0.0, y=1.08, xanchor="left", direction="left", showactive=False,
                          bgcolor=CARD, bordercolor=LINE, font=dict(family=MONO, size=12),
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=380, redraw=False), fromcurrent=True,
                                                         transition=dict(duration=0))]),
                                   dict(label="❚❚ Pause", method="animate",
                                        args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(active=0, steps=steps, x=0.0, len=1.0, y=0.0, pad=dict(t=10),
                      currentvalue=dict(prefix="Week of ", font=dict(family=MONO, size=13, color=INK)),
                      font=dict(size=9, color=MUTED), tickcolor=LINE, bordercolor=LINE)])
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    legend([(HOT, "Hotspot (3+ case locations)"), (WARM, "1–2 case locations"), (CARD, "None"), (LAND, "No dengue data")])

    st.markdown("#### The five acts")
    cols = st.columns(5)
    acts = [("Act 1 · Weeks 1–2", "Where is dengue now?", "Adjacency matrix, A·h"),
            ("Act 2 · Weeks 3–5", "Can the map predict it?", "Eigenvectors, Markov chains"),
            ("Act 3 · Weeks 4, 8–10", "How does a model learn?", "Chain rule, convexity, step size"),
            ("Act 4 · Week 11", "Is the alarm real?", "Bayes and base rates"),
            ("Act 5 · Week 12", "Skill or luck?", "Bootstrap confidence intervals")]
    for c, (e, q, m) in zip(cols, acts):
        with c:
            with st.container(border=True):
                st.markdown(f'<div class="eyebrow">{e}</div>', unsafe_allow_html=True)
                st.markdown(f"**{q}**")
                st.caption(m)
    st.markdown('<div class="bridge">Use the menu on the left to step through the acts in order.</div>', unsafe_allow_html=True)

# ================================================================= ACT 1
elif page == ACTS[1]:
    st.markdown('<div class="eyebrow">Act 1 · Presenter 1 · Weeks 1–2 · matrices and vectors</div>', unsafe_allow_html=True)
    st.title("Where is dengue now, and who is next to it?")
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown("### The map is a matrix")
        st.markdown(
            "Picture the inspection team’s problem: 35 planning areas, a handful of teams, one week. Where dengue is now "
            "is the obvious first clue. Who sits next to it is the second.\n\n"
            "Write the map as a 35×35 **adjacency matrix A** (Aᵢⱼ = 1 if areas i and j share a border) and this week’s "
            "hotspots as a 0/1 vector **h**. One matrix–vector product counts every area’s hot neighbours at once."
        )
        st.markdown('<div class="analogy">Like an MRT map: stations are areas, lines are shared borders. A·h asks every '
                    'station, “how many of your next stops are on fire?”</div>', unsafe_allow_html=True)
        st.markdown('<div class="formula">(A·h)ᵢ = Σⱼ Aᵢⱼ hⱼ = number of hot neighbours of area i</div>', unsafe_allow_html=True)
        st.markdown(f"<p class='note'>This is the <code>hot_neighbours</code> feature in our DengueWatch model. The "
                    f"{int(lab.A.sum() // 2)} borders come from the official URA Master Plan 2019 planning-area boundaries "
                    "(data.gov.sg); two areas count as neighbours if they lie within 50 m, the same rule as the DengueWatch "
                    "pipeline.</p>", unsafe_allow_html=True)
    with right:
        t_default = next(t for t, d in enumerate(lab.weeks) if d.year == 2019 and d.month == 7)
        t = st.select_slider("Load a real week", options=list(range(T)), value=t_default, format_func=wk_label)
        week_hot = [lab.areas[i] for i in range(n) if lab.H[i, t]]
        c1, c2 = st.columns([3, 2])
        with c1:
            hot_sel = st.multiselect("Hot areas in h (edit to switch areas hot or calm)", lab.areas, default=week_hot,
                                     format_func=dc.title, key=f"hot_{t}")
        with c2:
            sel_name = st.selectbox("Read the row of", lab.areas, index=DATA_IDX["KALLANG"], format_func=dc.title)
        h = np.array([1 if a in hot_sel else 0 for a in lab.areas])
        Ah = lab.A @ h
        sel = DATA_IDX[sel_name]
        state = ["hot" if h[i] else "" for i in range(n)]
        edges = [(sel, j) for j in np.flatnonzero(lab.A[sel])]
        fig = make_map(state, labels=[str(v) if v else "" for v in Ah], edges=edges, outline=sel)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        legend([(HOT, "Hot in h"), (CARD, "Calm"), (LAND, "No dengue data")])
        st.caption("Blue numbers under each area are A·h. Blue lines and outline: the selected area’s row of A.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected area", TITLE[sel])
    m2.metric("Degree (row sum of A)", int(lab.deg[sel]))
    m3.metric("(A·h) for this area", int(Ah[sel]))
    m4.metric("Hot areas in h", int(h.sum()))
    nb = np.flatnonzero(lab.A[sel])
    st.markdown(f"**Row {sel + 1} of A, {TITLE[sel]}:** " + ", ".join(
        f"{'🔴 ' if h[j] else ''}{TITLE[j]}" for j in nb) + f" → A·h = {int(Ah[sel])}")
    with st.expander("See the whole 35×35 matrix, with h and A·h"):
        Z = np.c_[lab.A, np.full(n, np.nan), h * 2, np.full(n, np.nan), Ah / max(Ah.max(), 1) * 3]
        xl = AB + [" ", "h", "  ", "A·h"]
        fig = go.Figure(go.Heatmap(z=Z, x=xl, y=AB, colorscale=[[0, CARD], [0.33, INK], [0.34, INK], [0.66, HOT], [0.67, ACC_SOFT], [1, ACC]],
                                   showscale=False, xgap=1, ygap=1, zmin=0, zmax=3, hoverinfo="skip"))
        fig.add_hrect(y0=sel - 0.5, y1=sel + 0.5, line=dict(color=ACC, width=2))
        fig_layout(fig, 640, yaxis=dict(autorange="reversed", tickfont=dict(family=MONO, size=9)),
                   xaxis=dict(tickfont=dict(family=MONO, size=9), side="top"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    found("A calm area surrounded by hot ones looks like an obvious suspect, and A·h finds all of them in one "
          "multiplication. That suggests a bigger idea: if dengue spreads along borders, maybe the map’s shape alone tells "
          "us which areas are always at risk.")
    st.markdown('<div class="bridge">If borders carry the virus, the best-connected areas should be hit most often. '
                'Act 2 tests that with an eigenvector.</div>', unsafe_allow_html=True)

# ================================================================= ACT 2
elif page == ACTS[2]:
    E = int(lab.A.sum() // 2)
    P = lab.A / lab.deg[:, None]
    mu_abs = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    mu2 = mu_abs[1]
    hops = np.log(0.01) / np.log(mu2)
    pi_star = lab.deg / lab.deg.sum()
    freq = lab.H.mean(1)
    r = np.corrcoef(pi_star, freq)[0, 1]
    st.markdown('<div class="eyebrow">Act 2 · Presenter 2 · Weeks 3–5 · eigenvectors and Markov chains</div>', unsafe_allow_html=True)
    st.title("Can the map alone tell us where dengue will live?")
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown("### Where does a wandering virus settle?")
        st.markdown(
            "Turn the map into a random walk: from any area, hop to a random neighbour. Dividing each row of A by its "
            "degree gives the transition matrix **P = D⁻¹A**, and the distribution after k hops is πₖ₊₁ = πₖP.\n\n"
            "Whatever the start, it settles at the **stationary vector π\\***, the left eigenvector of P with eigenvalue 1, "
            f"the same idea behind PageRank. For this chain the answer is neat: π\\*ᵢ = degreeᵢ / {2 * E}."
        )
        st.markdown('<div class="analogy">Pour water on uneven ground. Wherever you pour, it ends up pooled in the same '
                    'low spots.</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="formula">π*P = π* · π*ᵢ = dᵢ / Σⱼ dⱼ<br>second eigenvalue |μ₂| = {mu2:.2f}, so about '
                    f'{int(round(hops, -1))} hops to settle within 1%</div>', unsafe_allow_html=True)
    with right:
        c1, c2 = st.columns(2)
        start = c1.selectbox("Start the walk at", lab.areas, index=DATA_IDX["CHANGI"], format_func=dc.title)
        k = c2.slider("Hops", 0, 150, 40)
        pi0 = np.zeros(n)
        pi0[DATA_IDX[start]] = 1
        pik = pi0 @ np.linalg.matrix_power(P, k)
        order = sorted(range(n), key=lambda i: (-lab.deg[i], i))
        tv = 0.5 * np.abs(pik - pi_star).sum()
        fig = go.Figure()
        fig.add_bar(x=[AB[i] for i in order], y=[pik[i] for i in order], marker_color=ACC, name=f"π after {k} hops",
                    hovertext=[TITLE[i] for i in order])
        fig.add_scatter(x=[AB[i] for i in order], y=[pi_star[i] for i in order], mode="markers", name="π* (stationary)",
                        marker=dict(symbol="line-ew", size=16, line=dict(width=3, color=HOT)))
        fig_layout(fig, 330, legend=dict(orientation="h", y=1.08, x=0), yaxis=dict(title="share of the walk", gridcolor=LINE),
                   xaxis=dict(tickfont=dict(family=MONO, size=9)), bargap=0.25)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(f"Areas sorted by degree. Distance to π* (total variation) after {k} hops: **{tv:.3f}**. "
                   "Try: start at Changi and run 40 hops. The bars creep toward the red ticks but are not there yet.")
    st.markdown("### Reality check: 315 real weeks")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = go.Figure(go.Scatter(x=pi_star, y=freq, mode="markers+text", text=AB, textposition="top center",
                                   textfont=dict(family=MONO, size=9, color=MUTED),
                                   marker=dict(size=10, color=ACC, line=dict(color=CARD, width=1)),
                                   hovertext=[f"{TITLE[i]}: {lab.deg[i]} borders, hotspot {pct(freq[i], 0)} of weeks" for i in range(n)],
                                   hoverinfo="text"))
        fig_layout(fig, 360, xaxis=dict(title="long-run share π* (from borders)", gridcolor=LINE),
                   yaxis=dict(title="share of weeks it was a hotspot", gridcolor=LINE, tickformat=".0%"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(f"Each dot is an area. Correlation r = **{r:+.2f}**.")
    with c2:
        R = lab.rows
        groups = []
        for g in [0, 1, 2, 3, 4, "5+"]:
            m = R[:, 3] >= 5 if g == "5+" else R[:, 3] == g
            groups.append((str(g), int(m.sum()), R[m, 4].mean()))
        fig = go.Figure(go.Bar(x=[f"{g} hot<br>(n={nn:,})" for g, nn, _ in groups], y=[v for *_, v in groups],
                               marker_color=[HOT if g != "5+" else WARM for g, *_ in groups],
                               text=[pct(v, 0) for *_, v in groups], textposition="outside"))
        fig_layout(fig, 360, yaxis=dict(title="share hot next week", tickformat=".0%", gridcolor=LINE, range=[0, 0.42]),
                   xaxis=dict(title="hot neighbours this week"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Calm areas this week: share that became hotspots next week, by how many neighbours were hot.")
    bed = DATA_IDX["BEDOK"]
    found(f"<p>The long-run ranking almost completely fails: across 315 real weeks, π* and how often an area was really a "
          f"hotspot correlate at <b>r = {r:+.2f}</b>. Bedok was a hotspot in {pct(freq[bed], 0)} of weeks with only "
          f"{lab.deg[bed]} borders.</p><p>But <i>this week’s</i> neighbours matter a lot. A calm area with no hot neighbours "
          f"turned hot {pct(groups[0][2], 0)} of the time; with four, {pct(groups[4][2], 0)}. Borders predict next week, "
          "not the long run, and how much to trust them has to be learned.</p>")
    st.markdown('<div class="bridge">So stop guessing the weights from geometry. Give a model two clues, case activity and '
                'hot neighbours, and let the data set how much each one counts.</div>', unsafe_allow_html=True)

# ================================================================= ACT 3
elif page == ACTS[3]:
    W = lab.W
    pc = dc.pca(lab)
    hs = dc.hessian(lab, W[0], W[1], W[2])
    st.markdown('<div class="eyebrow">Act 3 · Presenter 3 · Weeks 4, 8–10 · gradients and optimisation</div>', unsafe_allow_html=True)
    st.title("How does a model learn how much to trust each clue?")
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown("### Learning is rolling downhill")
        st.markdown(
            "The model scores each calm area-week with a dot product, **z = w₁x₁ + w₂x₂ + b**, where x₁ is this week’s "
            "case activity and x₂ the hot neighbours from Act 1 (both standardised). A sigmoid squashes z into a "
            "probability, p = 1/(1 + e⁻ᶻ).\n\nIts mistakes are measured by the cross-entropy loss. The chain rule "
            "collapses to “prediction minus truth”, the same line that sits in our models.py: dw = Xᵀ(p − y)/n."
        )
        st.markdown('<div class="analogy">Hotter, colder. Blindfolded on a hillside, feel which way is steepest and take '
                    'a step down. The learning rate η is your stride.</div>', unsafe_allow_html=True)
        st.markdown('<div class="formula">∂L/∂z = p − y · ∇L = (1/n) Xᵀ(p − y) + λw · w ← w − η∇L</div>', unsafe_allow_html=True)
        st.markdown(f"The Hessian XᵀSX/n is positive semi-definite, so there is only one valley. The only danger is the "
                    f"stride: on this slice, descent is stable only for **η < 2/λmax ≈ {2 / hs['vals'][0]:.1f}**.")
    with right:
        c1, c2, c3 = st.columns(3)
        eta = c1.select_slider("η (learning rate)", options=[0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2, 3, 4, 6, 8, 10, 12],
                               value=1.5)
        l2 = c2.slider("λ (L2 penalty)", 0.0, 0.2, 0.0, 0.01)
        steps = c3.slider("Steps taken", 0, 200, 25)
        c4, c5, c6 = st.columns(3)
        w1s = c4.number_input("Start w₁", -2.0, 3.2, -1.5, 0.1)
        w2s = c5.number_input("Start w₂", -2.0, 3.2, 2.6, 0.1)
        show_axes = c6.checkbox("Show PCA and Hessian axes", value=False)
        path, hist = dc.descend(lab, (w1s, w2s), eta, l2, steps)
        G = np.linspace(-2, 3.2, 90)
        L = dc.loss_at(lab, G[None, :], G[:, None], W[2], l2)
        fig = go.Figure(go.Contour(x=G, y=G, z=np.log(L - L.min() + 1e-3), showscale=False, ncontours=16,
                                   colorscale=[[0, ACC], [0.5, ACC_SOFT], [1, CARD]], line=dict(width=0.5, color="rgba(30,42,56,0.25)"),
                                   hoverinfo="skip"))
        fig.add_scatter(x=path[:, 0], y=path[:, 1], mode="lines", line=dict(color=HOT, width=2.5), hoverinfo="skip")
        fig.add_scatter(x=[path[-1, 0]], y=[path[-1, 1]], mode="markers", marker=dict(size=14, color=HOT, line=dict(color=CARD, width=2)),
                        hovertemplate="w = (%{x:.2f}, %{y:.2f})<extra></extra>")
        fig.add_scatter(x=[W[0]], y=[W[1]], mode="markers", marker=dict(symbol="x", size=10, color=INK), hovertemplate="minimum<extra></extra>")
        if show_axes:
            for vals, vecs, dash, col, tag in ((pc["vals"], pc["vecs"], "dash", MUTED, "PCA"),
                                               (hs["vals"], hs["vecs"], "solid", INK, "Hessian")):
                for i in range(2):
                    hl = 1.6 * np.sqrt(vals[1] / vals[i])
                    v = vecs[:, i]
                    fig.add_scatter(x=[W[0] - v[0] * hl, W[0] + v[0] * hl], y=[W[1] - v[1] * hl, W[1] + v[1] * hl], mode="lines+text",
                                    line=dict(color=col, width=2, dash=dash), text=["", f"{tag} {'steep' if i == 0 else 'flat'}"],
                                    textposition="top right", textfont=dict(family=MONO, size=10, color=col), hoverinfo="skip")
        fig_layout(fig, 400, showlegend=False, xaxis=dict(title="w₁ (cases)", range=[-2, 3.2], zeroline=True, zerolinecolor=MUTED),
                   yaxis=dict(title="w₂ (hot neighbours)", range=[-2, 3.2], zeroline=True, zerolinecolor=MUTED, scaleanchor="x"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("b is held at its learned value so the landscape fits on a flat screen. ✕ marks the minimum.")
    w = path[-1]
    g = dc.grad_at(lab, w[0], w[1], W[2], l2)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"w after {steps} steps", f"({w[0]:.2f}, {w[1]:.2f})")
    m2.metric("Loss", f"{hist[-1]:.4f}")
    m3.metric("∇L", f"({g[0]:.3f}, {g[1]:.3f})")
    m4.metric("Step size ‖η∇L‖", f"{eta * np.hypot(g[0], g[1]):.3f}")
    c1, c2 = st.columns([5, 7], gap="large")
    with c1:
        fig = go.Figure(go.Scatter(y=hist, mode="lines", line=dict(color=ACC, width=2.5)))
        fig_layout(fig, 220, xaxis=dict(title="step", gridcolor=LINE), yaxis=dict(title="loss", gridcolor=LINE))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        verdict = ("inside the data-only safe bound" if eta < pc["safe_eta"] else
                   "above the data-only bound but below the local limit" if eta < 2 / hs["vals"][0] else
                   "above the local limit: it will not settle")
        st.markdown(
            f"<p class='note'><b>Where λmax comes from (Weeks 4–5).</b> PCA of the two standardised clues: r = {pc['r']:.2f}, "
            f"eigenvalues of XᵀX/n = {pc['vals'][0]:.2f} and {pc['vals'][1]:.2f} (σ = {pc['sigma'][0]:.1f}, {pc['sigma'][1]:.1f}; "
            f"n = {dc.ntr(lab):,}) → λmax ≤ σmax²/4n = {pc['bound']:.3f} → safe from any start for η < {pc['safe_eta']:.1f}.<br>"
            f"<b>Hessian at the minimum:</b> λ = {hs['vals'][0]:.3f} and {hs['vals'][1]:.3f} → stable for η < {2 / hs['vals'][0]:.1f}; "
            f"zig-zag above {1 / hs['vals'][0]:.1f}. Average p(1−p) = {hs['mean_s']:.3f}, far below ¼.<br>"
            f"<b>Your η = {eta}</b> is {verdict}.</p>", unsafe_allow_html=True)
    with c2:
        Pm = np.zeros((3, 7))
        txt = []
        for c in range(3):
            row = []
            for kk in range(7):
                q = lab.cells[c * 7 + kk]
                p = dc.sig(w[0] * q["z"][0] + w[1] * q["z"][1] + W[2])
                Pm[c, kk] = p
                real = pct(q["pos"] / q["n"], 0) if q["n"] else "–"
                row.append(f"<b>{pct(p, 0)}</b><br><span style='font-size:9px'>{real} ({q['n']})</span>")
            txt.append(row)
        fig = go.Figure(go.Heatmap(z=Pm, x=[f"{kk} hot nb" for kk in range(7)], y=["0 cases", "1 case", "2 cases"],
                                   text=txt, texttemplate="%{text}", colorscale=[[0, CARD], [1, HOT]], zmin=0, zmax=0.5,
                                   showscale=False, xgap=3, ygap=3, hoverinfo="skip", textfont=dict(family=MONO, size=12)))
        fig_layout(fig, 270, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Every calm training area-week falls in one of 21 boxes. Big number: the model’s p at the current w. "
                   "Small: the real next-week rate (and how many area-weeks). As steps grow, big numbers move toward small ones.")
        cc1, cc2 = st.columns(2)
        bc = cc1.selectbox("Chain rule for the box with case locations", [0, 1, 2], index=1)
        bk = cc2.selectbox("and hot neighbours", list(range(7)), index=2)
        q = lab.cells[bc * 7 + bk]
        z = w[0] * q["z"][0] + w[1] * q["z"][1] + W[2]
        p = dc.sig(z)
        st.markdown(f"<div class='formula'>For one area-week in this box that <u>did</u> turn hot (y = 1):<br>"
                    f"x = ({q['z'][0]:.2f}, {q['z'][1]:.2f}) → z = {z:.3f} → p = σ(z) = {p:.3f} → ∂L/∂z = p − y = {p - 1:.3f}"
                    f"<br>→ ∂L/∂w = (p − y)·x = ({(p - 1) * q['z'][0]:.3f}, {(p - 1) * q['z'][1]:.3f})</div>", unsafe_allow_html=True)
    odds = np.exp(W[:2])
    found(f"Trained on {dc.ntr(lab):,} calm area-weeks from 2014–2017, the ball settles at <b>w = ({W[0]:.2f}, {W[1]:.2f})</b>. "
          f"One standard deviation more case activity multiplies the odds of a hotspot by {odds[0]:.2f}; one standard deviation "
          f"more hot neighbours by {odds[1]:.2f}. Both clues count, and now the model can rank every calm area every week.")
    st.markdown('<div class="bridge">The model now raises an alarm for its top-ranked areas. Before trusting it, ask the '
                'question every smoke alarm owner knows.</div>', unsafe_allow_html=True)

# ================================================================= ACT 4
elif page == ACTS[4]:
    st.markdown('<div class="eyebrow">Act 4 · Presenter 4 · Week 11 · conditional probability and Bayes</div>', unsafe_allow_html=True)
    st.title("When the alarm rings, how often is it real?")
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown("### The base rate decides")
        st.markdown("A detector’s recall says how often it catches the real thing. What the inspection team wants is the "
                    "reverse: given an alert, how likely is a real hotspot? Bayes’ rule flips one into the other, and the base "
                    "rate sits right in the middle.")
        st.markdown('<div class="analogy">A smoke alarm in a kitchen. It catches every fire, but most of its beeps are toast.</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="formula">P(hot | alert) = P(alert | hot)·P(hot) / P(alert)<br>= rπ / (rπ + f(1 − π))</div>',
                    unsafe_allow_html=True)
        st.markdown("**Try:** keep recall and false alarms fixed and switch the base rate from 5.26% (DengueWatch’s 2018–19 "
                    "validation) to 10.66% (its 2020 test).")
    with right:
        preset = st.radio("Base rate", ["5.26% (2018–19 validation)", "10.66% (2020 test)", "Custom"], horizontal=True)
        c1, c2, c3 = st.columns(3)
        if preset.startswith("5.26"):
            pi_ = 0.0526
            c1.metric("Base rate P(hot)", "5.26%")
        elif preset.startswith("10.66"):
            pi_ = 0.1066
            c1.metric("Base rate P(hot)", "10.66%")
        else:
            pi_ = c1.slider("Base rate P(hot)", 0.01, 0.20, 0.0526, 0.0001, format="%.4f")
        rec = c2.slider("Recall P(alert | hot)", 0.10, 1.0, 0.63, 0.01)
        fa = c3.slider("False-alarm rate P(alert | calm)", 0.01, 0.40, 0.19, 0.005)
        prec = rec * pi_ / (rec * pi_ + fa * (1 - pi_))
        hot = round(1000 * pi_)
        caught = round(hot * rec)
        false = round((1000 - hot) * fa)
        cats = ["caught"] * caught + ["missed"] * (hot - caught) + ["false"] * false + ["quiet"] * (1000 - hot - false)
        colmap = {"caught": HOT, "missed": WARM, "false": ACC, "quiet": "#D9D3C7"}
        xs = [i % 50 for i in range(1000)]
        ys = [i // 50 for i in range(1000)]
        fig = go.Figure(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=8, color=[colmap[c] for c in cats]), hoverinfo="skip"))
        fig_layout(fig, 250, xaxis=dict(visible=False), yaxis=dict(visible=False, autorange="reversed", scaleanchor="x"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        legend([(HOT, "Caught hotspot"), (WARM, "Missed hotspot"), (ACC, "False alarm"), ("#D9D3C7", "Quiet and calm")])
        m1, m2, m3 = st.columns(3)
        m1.metric("P(hot | alert)", pct(prec))
        m2.metric("Alerts per 1,000", f"{caught + false}")
        m3.metric("Hotspots caught", f"{caught} of {hot}")
    st.markdown("### Within one period, a fair comparison")
    fa5 = dc.five_alerts(lab)
    R = lab.rows
    yv = R[lab.va, 4]
    apM, cM = dc.ap(yv, dc.score_model(lab, R[lab.va]))
    apB, cB = dc.ap(yv, R[lab.va, 2])
    c1, c2 = st.columns([5, 7], gap="large")
    with c1:
        df = pd.DataFrame({
            "Five alerts a week, 2018–19": ["Our model (Act 3)", "Rule: most cases this week"],
            "Hotspots caught": [f"{fa5['model'][0]} of {fa5['positives']}", f"{fa5['rule'][0]} of {fa5['positives']}"],
            "Precision": [pct(fa5["model"][0] / fa5["model"][1]), pct(fa5["rule"][0] / fa5["rule"][1])],
            "PR-AUC": [f"{apM:.3f}", f"{apB:.3f}"],
        })
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.caption(f"{fa5['model'][1]} alerts each; ties broken alphabetically.")
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=cM[:, 0], y=cM[:, 1], mode="lines", line=dict(color=ACC, width=2.5, shape="hv"), name=f"Model (AP {apM:.3f})")
        fig.add_scatter(x=cB[:, 0], y=cB[:, 1], mode="lines", line=dict(color=MUTED, width=2, dash="dash", shape="hv"), name=f"Rule (AP {apB:.3f})")
        fig_layout(fig, 260, xaxis=dict(title="recall", range=[0, 1], gridcolor=LINE), yaxis=dict(title="precision", range=[0, 1], gridcolor=LINE),
                   legend=dict(x=0.6, y=0.95))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    found(f"<p>The same alarm is right <b>15.5%</b> of the time in a quiet period and <b>28.3%</b> in a bad one, without the model "
          f"changing at all. So results from different years can’t be compared head-to-head.</p><p>Comparing within one period is fair. "
          f"Given five alerts a week on 2018–19, our model caught <b>{fa5['model'][0]} of {fa5['positives']}</b> new hotspots; the "
          f"simple rule “most cases this week” caught <b>{fa5['rule'][0]}</b>. Across the whole ranking, PR-AUC {apM:.3f} against {apB:.3f}.</p>")
    st.markdown(f'<div class="bridge">The model wins, but by only {fa5["model"][0] - fa5["rule"][0]} hotspots at the five-alert '
                'budget. With one history to judge from, was that skill or luck?</div>', unsafe_allow_html=True)

# ================================================================= ACT 5
elif page == ACTS[5]:
    st.markdown('<div class="eyebrow">Act 5 · Presenter 5 · Week 12 · sampling and confidence intervals</div>', unsafe_allow_html=True)
    st.title("Skill or luck?")
    R = lab.rows
    yv = R[lab.va, 4]
    obs = dc.ap(yv, dc.score_model(lab, R[lab.va]))[0] - dc.ap(yv, R[lab.va, 2])[0]
    left, right = st.columns([5, 7], gap="large")
    with left:
        st.markdown("### Would the win survive a different year?")
        st.markdown("We only have one history. The **paired bootstrap** invents many alternative ones by resampling whole "
                    "weeks with replacement, scores both forecasts on the same resampled weeks, and records the gap in PR-AUC "
                    "each time.")
        st.markdown('<div class="analogy">Flip a coin 21 times and get 14 heads. Is the coin biased? Re-run the experiment many '
                    'times and see how often 14 turns up anyway.</div>', unsafe_allow_html=True)
        st.markdown('<div class="formula">Δ* = AP(model) − AP(rule) on resampled weeks<br>95% CI = [2.5th, 97.5th percentile of Δ*]</div>',
                    unsafe_allow_html=True)
        st.markdown("Whole weeks, not single rows, because areas in the same week share weather and outbreaks. If the interval "
                    "stays above zero, the win is convincing; if it straddles zero, it could be luck.")
    with right:
        if "boot_on" not in st.session_state:
            st.session_state.boot_on = False
        b1, b2, _ = st.columns([2, 1, 3])
        if b1.button("Run 1,000 resamples", type="primary"):
            st.session_state.boot_on = True
        if b2.button("Clear"):
            st.session_state.boot_on = False
        if st.session_state.boot_on:
            D = get_boot()
            shown = st.slider("Resamples shown (watch the interval settle)", 50, 1000, 1000, 50)
            d = D[:shown]
            lo, hi = dc.quantile(d, 0.025), dc.quantile(d, 0.975)
            edges = np.linspace(-0.1, 0.3, 49)
            cnt, _ = np.histogram(d, edges)
            mids = (edges[:-1] + edges[1:]) / 2
            fig = go.Figure(go.Bar(x=mids, y=cnt, width=(edges[1] - edges[0]) * 0.92,
                                   marker_color=[ACC if lo <= m <= hi else ACC_SOFT for m in mids], hoverinfo="skip"))
            fig.add_vline(x=0, line=dict(color=HOT, width=2), annotation_text="zero: no difference", annotation_font_color=HOT)
            for v in (lo, hi):
                fig.add_vline(x=v, line=dict(color=INK, width=1.5, dash="dash"))
            fig_layout(fig, 300, xaxis=dict(title="Δ* = AP(model) − AP(rule)", range=[-0.1, 0.3], tickformat="+.1f"),
                       yaxis=dict(title="resamples", gridcolor=LINE), bargap=0)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            m1, m2, m3 = st.columns([1, 1.5, 1])
            m1.metric("Observed gap Δ", f"{obs:+.3f}")
            m2.metric("95% interval", f"[{lo:+.3f}, {hi:+.3f}]")
            m3.metric("Model lost in", pct((d < 0).mean()))
            if shown == 1000:
                (st.success if lo > 0 else st.warning)("Interval above zero" if lo > 0 else "Interval includes zero")
        else:
            st.info("Press **Run 1,000 resamples** to start. The resampling uses seed 42, so it matches the web lab exactly.")
            st.metric("Observed gap Δ (validation)", f"{obs:+.3f}")
    with st.container(border=True):
        st.markdown('<div class="eyebrow">The group’s real 2020 result, for the finale</div>', unsafe_allow_html=True)
        st.markdown("On the untouched 2020 test, the tuned random forest caught **17 of 21** new hotspots with 103 alerts. "
                    "“Any case last week” caught **14** with the same budget. PR-AUC 0.272 vs 0.217.\n\n"
                    "Paired bootstrap gap: **+0.056**, 95% CI **[−0.006, +0.203]**: includes zero. The model probably helps, "
                    "but 21 hotspots is too few to prove it.")
        st.caption("Source: the group’s MODELLING_REPORT_DRAFT.md, section 16.")
    D = get_boot()
    lo, hi = dc.quantile(D, 0.025), dc.quantile(D, 0.975)
    ratio = (0.203 + 0.006) / (hi - lo)
    found(f"<p>With {dc.five_alerts(lab)['positives']} validation hotspots, our model’s interval stays above zero. "
          "The DengueWatch random forest’s 2020 test caught <b>17 of 21</b> against 14, but with only 21 events its interval "
          f"crosses zero. The widths differ by about {ratio:.1f}×, matching the √(164/21) ≈ {np.sqrt(164 / 21):.1f} that 1/√n predicts.</p>"
          "<p><b>Verdict:</b> the model is a useful ranking aid, not yet a proven one. Keep measuring.</p>")

# ================================================================= THE THREAD
else:
    fa5 = dc.five_alerts(lab)
    pi_star = lab.deg / lab.deg.sum()
    r = np.corrcoef(pi_star, lab.H.mean(1))[0, 1]
    odds = np.exp(lab.W[:2])
    st.markdown('<div class="eyebrow">Closing · all presenters</div>', unsafe_allow_html=True)
    st.title("The thread, in five lines")
    for a, line in [
        ("Act 1", "A matrix product, A·h, turns the map into a feature: hot neighbours."),
        ("Act 2", f"An eigenvector predicts long-run risk from borders alone, and real data says no (r = {r:+.2f}). Neighbours matter week to week."),
        ("Act 3", f"Gradient descent learns how much each clue counts: odds ×{odds[0]:.2f} for cases, ×{odds[1]:.2f} for neighbours."),
        ("Act 4", f"Bayes shows an alert’s value depends on the base rate, so compare models within one period: {fa5['model'][0]} vs {fa5['rule'][0]} hotspots caught."),
        ("Act 5", "The bootstrap tests the win: convincing on 164 events, not yet on 21."),
    ]:
        st.markdown(f"**{a}.** {line}")
    st.markdown("### Run of show")
    st.dataframe(pd.DataFrame({
        "Presenter": ["1 · The map", "2 · The long run", "3 · Learning", "4 · The alarm", "5 · Skill or luck"],
        "Simulations": ["Replay, Act 1", "Act 2", "Act 3", "Act 4", "Act 5 + the thread"],
        "Course maths": ["Adjacency matrix, A·h", "Eigenvectors, Markov chain, reality check", "Sigmoid, chain rule, convexity, step size",
                         "Bayes, base rates, five-alert result", "Bootstrap, 2020 verdict"],
        "Minutes": [4, 4, 5, 4, 5],
    }), hide_index=True, use_container_width=True)
    st.markdown(
        "<p class='note'><b>About the numbers.</b> Weekly counts come from the group's SGCharts area-week table (35 planning "
        "areas, 315 observed weeks, May 2013 – Nov 2020); a hotspot is 3+ case locations. Acts 3–5 use this app's own "
        "two-feature logistic regression, trained on 2014–2017 and scored on 2018–2019, so its figures differ from the group's "
        "11-feature random forest. Planning-area boundaries are URA Master Plan 2019 (data.gov.sg); areas within 50 m count as "
        "neighbours. The group's 2020 figures are quoted from its modelling report.</p>", unsafe_allow_html=True)
