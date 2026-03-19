import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="Probability & Decision Theory Lab",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
css_path = os.path.join(os.path.dirname(__file__), "styles", "theme.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

from labs import lab_bayesian, lab_kelly, lab_gamblers_ruin, lab_simpsons, lab_secretary, lab_prisoners_dilemma

# ── Colour constants (dark deep-space palette) ────────────────────────────────
BG          = "#090d1a"
CARD        = "#141e35"
CARD_HI     = "#1a2645"
BORDER      = "#1e2d50"
BORDER_HI   = "#2e4270"
INK         = "#dce8f5"
INK_MUTED   = "#7b95be"
INK_DIM     = "#445577"

LAB_ACCENTS = {
    "🏠 Overview":            None,
    "🔵 Bayesian Inference":  "#60a5fa",
    "📈 Kelly Criterion":     "#34d399",
    "🎰 Gambler's Ruin":      "#f87171",
    "🔀 Simpson's Paradox":   "#a78bfa",
    "💼 Secretary Problem":   "#fbbf24",
    "🤝 Prisoner's Dilemma":  "#22d3ee",
}

# Glow colours per lab (for card box-shadow)
LAB_GLOW = {
    "🔵 Bayesian Inference":  "rgba(96,165,250,0.18)",
    "📈 Kelly Criterion":     "rgba(52,211,153,0.18)",
    "🎰 Gambler's Ruin":      "rgba(248,113,113,0.18)",
    "🔀 Simpson's Paradox":   "rgba(167,139,250,0.18)",
    "💼 Secretary Problem":   "rgba(251,191,36,0.18)",
    "🤝 Prisoner's Dilemma":  "rgba(34,211,238,0.18)",
}


def overview_page():
    # Hero
    st.markdown(f"""
    <div style="text-align:center; padding:2.5rem 0 1.5rem;">
        <h1 style="font-family:'Crimson Pro',Georgia,serif; font-size:3rem;
                   font-weight:600; color:{INK}; margin:0; letter-spacing:-0.01em;">
            Probability &amp; Decision Theory
        </h1>
        <p style="font-family:'Inter',system-ui; font-size:1.05rem; color:{INK_MUTED};
                  max-width:660px; margin:0.9rem auto 0; line-height:1.65;">
            Six self-contained laboratories. Six profound results that demolish the gap between
            probability <em>formulas</em> and probability <em>intuition</em>.<br>
            Tune a slider · watch the simulation · feel the theorem become obvious.
        </p>
    </div>
    """, unsafe_allow_html=True)

    labs = [
        ("🔵 Bayesian Inference",
         "#60a5fa", "rgba(96,165,250,0.12)",
         "Your prior washes out. With enough data, everyone converges.",
         "Beta-Binomial updates · Posterior animation · 4-prior convergence race"),
        ("📈 Kelly Criterion",
         "#34d399", "rgba(52,211,153,0.12)",
         "Bet the fraction that maximises expected log wealth. Overbetting destroys you.",
         "Growth curve · Bankroll fan chart · Ruin probability table"),
        ("🎰 Gambler's Ruin",
         "#f87171", "rgba(248,113,113,0.12)",
         "Capital adequacy matters more than edge. A 1% edge + 10% capital ≈ 90% ruin.",
         "Exact closed-form formulas · Monte Carlo paths · Capital heatmap"),
        ("🔀 Simpson's Paradox",
         "#a78bfa", "rgba(167,139,250,0.12)",
         "An aggregate trend can be the opposite of every subgroup's trend.",
         "UC Berkeley real data · Custom generator · Lurking variable analysis"),
        ("💼 Secretary Problem",
         "#fbbf24", "rgba(251,191,36,0.12)",
         "Reject exactly 37%, then take the next best. Provably optimal.",
         "Success probability curves · Single-run walkthrough · 1/e convergence"),
        ("🤝 Prisoner's Dilemma",
         "#22d3ee", "rgba(34,211,238,0.12)",
         "Cooperation is not altruism — it's the optimal strategy in a repeated game.",
         "Round-robin tournament · Match replay · Evolutionary dynamics"),
    ]

    for i in range(0, len(labs), 2):
        c1, c2 = st.columns(2, gap="medium")
        for col, lab in zip([c1, c2], labs[i:i + 2]):
            title, accent, glow, insight, desc = lab
            emoji = title.split()[0]
            name  = " ".join(title.split()[1:])
            with col:
                st.markdown(f"""
                <div style="
                    background: {CARD};
                    border: 1px solid {BORDER};
                    border-top: 3px solid {accent};
                    border-radius: 10px;
                    padding: 1.4rem 1.5rem 1.3rem;
                    margin-bottom: 1rem;
                    box-shadow: 0 4px 24px {glow}, 0 1px 6px rgba(0,0,0,0.3);
                    transition: transform 0.15s, box-shadow 0.15s;
                ">
                    <div style="font-size:1.6rem; margin-bottom:0.5rem; line-height:1;">{emoji}</div>
                    <div style="font-family:'Crimson Pro',Georgia,serif; font-size:1.25rem;
                                font-weight:600; color:{INK}; margin-bottom:0.5rem;">
                        {name}
                    </div>
                    <div style="font-family:'Crimson Pro',Georgia,serif; font-style:italic;
                                color:{accent}; font-size:0.97rem; margin-bottom:0.7rem;
                                line-height:1.5;">
                        "{insight}"
                    </div>
                    <div style="font-family:'Inter',system-ui; font-size:0.78rem;
                                color:{INK_MUTED}; line-height:1.6; letter-spacing:0.01em;">
                        {desc}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <p style="text-align:center; color:{INK_DIM}; font-size:0.78rem; font-family:'Inter',system-ui; letter-spacing:0.03em;">
        Streamlit · Plotly · NumPy · SciPy · Pure math, no black boxes
        &nbsp;·&nbsp; Crimson Pro · Fira Code · Inter
    </p>
    """, unsafe_allow_html=True)


PAGES = {
    "🏠 Overview":            overview_page,
    "🔵 Bayesian Inference":  lab_bayesian.render,
    "📈 Kelly Criterion":     lab_kelly.render,
    "🎰 Gambler's Ruin":      lab_gamblers_ruin.render,
    "🔀 Simpson's Paradox":   lab_simpsons.render,
    "💼 Secretary Problem":   lab_secretary.render,
    "🤝 Prisoner's Dilemma":  lab_prisoners_dilemma.render,
}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding:0.9rem 0 0.3rem;">
        <div style="font-family:'Crimson Pro',Georgia,serif; font-size:1.4rem;
                    font-weight:600; color:{INK}; letter-spacing:0.01em;">
            🎲 Prob Labs
        </div>
        <div style="font-family:'Inter',system-ui; font-size:0.7rem; color:{INK_DIM};
                    text-transform:uppercase; letter-spacing:0.1em; margin-top:3px;">
            Decision Theory Simulator
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    page = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()

    # Active lab info strip
    accent = LAB_ACCENTS.get(page)
    if accent:
        st.markdown(f"""
        <div style="font-family:'Inter',system-ui; font-size:0.72rem; color:{INK_DIM};
                    line-height:1.9; padding:0.2rem 0;">
            <div style="color:{accent}; font-weight:600; font-size:0.82rem;
                        margin-bottom:6px; letter-spacing:0.02em;">
                {page}
            </div>
            <span style="color:{INK_MUTED};">Active lab</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="font-family:'Inter',system-ui; font-size:0.72rem; color:{INK_DIM};
                    line-height:2.0; padding:0.2rem 0;">
            <div style="color:{INK_MUTED}; font-weight:600; font-size:0.75rem;
                        text-transform:uppercase; letter-spacing:0.08em; margin-bottom:6px;">
                Labs
            </div>
            <span style="color:#60a5fa;">🔵</span> Bayesian Inference<br>
            <span style="color:#34d399;">📈</span> Kelly Criterion<br>
            <span style="color:#f87171;">🎰</span> Gambler's Ruin<br>
            <span style="color:#a78bfa;">🔀</span> Simpson's Paradox<br>
            <span style="color:#fbbf24;">💼</span> Secretary Problem<br>
            <span style="color:#22d3ee;">🤝</span> Prisoner's Dilemma
        </div>
        """, unsafe_allow_html=True)


# ── Render page ───────────────────────────────────────────────────────────────
PAGES[page]()
