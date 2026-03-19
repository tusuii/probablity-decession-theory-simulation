import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from core.kelly import (
    kelly_fraction, expected_log_growth, bankroll_trajectory,
    growth_curve_over_fractions, ruin_probability, median_doubling_time
)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert #rrggbb to rgba(r,g,b,alpha)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

ACCENT = "#34d399"


def render():
    st.markdown(f"""
    <div class="theorem-card" style="--lab-accent:{ACCENT}">
        <strong>Core Insight:</strong> Bet the fraction that maximizes expected log wealth.
        Overbetting destroys you just as surely as not betting at all — and faster.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Parameters")
        preset = st.selectbox("Preset", [
            "Custom", "Fair coin (no edge)", "Biased coin +10%",
            "Sports bet (55%/1.9x)", "Stock market (55%/2x)"
        ])
        defaults = {
            "Fair coin (no edge)": (0.50, 1.0),
            "Biased coin +10%": (0.55, 1.0),
            "Sports bet (55%/1.9x)": (0.55, 1.9),
            "Stock market (55%/2x)": (0.55, 2.0),
        }
        p_def, b_def = defaults.get(preset, (0.55, 1.0))
        p = st.slider("Win probability (p)", 0.01, 0.99, p_def, 0.01)
        b = st.slider("Net odds (b)", 0.1, 10.0, b_def, 0.1,
                      help="Win b units per 1 unit wagered")
        n_rounds = st.slider("Rounds", 100, 2000, 500, 100)
        n_sims = st.slider("Simulation paths", 100, 1000, 400, 100)

        f_star = kelly_fraction(p, b)
        edge = p * b - (1 - p)

        st.divider()
        if f_star > 0:
            st.success(f"**Kelly f\\* = {f_star*100:.2f}%**")
            st.markdown(f"""
```
f* = (b·p − q) / b
   = ({b:.2f}·{p:.2f} − {1-p:.2f}) / {b:.2f}
   = {f_star:.4f}
```
""")
        else:
            st.error(f"Negative edge ({edge:+.3f}). f* = {f_star:.4f}. Don't bet.")
        st.metric("Edge per bet", f"{edge:+.3f} ({edge*100:+.1f}%)")

    with col2:
        # Growth curve
        max_f = min(0.99, max(f_star * 2.2, 0.2) if f_star > 0 else 0.5)
        fractions = np.linspace(0.001, max_f, 400)
        growth = growth_curve_over_fractions(p, b, fractions)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fractions * 100, y=growth,
            line=dict(color=ACCENT, width=2.5), name="E[log growth]",
            fill="tozeroy", fillcolor="rgba(16,185,129,0.08)"
        ))
        fig.add_hline(y=0, line_dash="dash", line_color="#6b7280", line_width=1)

        if f_star > 0:
            g_star = expected_log_growth(f_star, p, b)
            fig.add_vline(x=f_star * 100, line_color=ACCENT, line_width=1.5,
                          annotation_text=f"f*={f_star*100:.1f}%")
            fig.add_vline(x=f_star * 50, line_color="#6b7280", line_dash="dot",
                          annotation_text="½f*")
            if f_star * 2 <= 0.99:
                fig.add_vline(x=f_star * 200, line_color="#ef4444", line_dash="dot",
                              annotation_text="2f* (zero growth)")

        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=260,
            title="Expected Log Growth vs Bet Fraction",
            xaxis_title="Bet fraction (% of bankroll)",
            yaxis_title="E[log growth] per round",
            margin=dict(l=10, r=10, t=40, b=30),
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig, width="stretch")

    # Simulation fan chart
    st.subheader("Bankroll Simulation")

    if f_star > 0:
        fracs = [
            (f_star, f"Kelly {f_star*100:.1f}%", ACCENT),
            (f_star * 0.5, f"Half-Kelly {f_star*50:.1f}%", "#6366f1"),
            (f_star * 0.25, f"Quarter-Kelly {f_star*25:.1f}%", "#9ca3af"),
            (min(f_star * 2, 0.99), f"2×Kelly {min(f_star*200,99):.1f}%", "#ef4444"),
        ]
    else:
        fracs = [
            (0.05, "5%", "#9ca3af"), (0.10, "10%", ACCENT),
            (0.20, "20%", "#6366f1"), (0.30, "30%", "#ef4444"),
        ]

    fig2 = go.Figure()
    for frac, label, color in fracs:
        if 0 < frac < 1:
            paths = bankroll_trajectory(frac, p, b, n_rounds, n_sims, seed=42)
            log_p = np.log10(np.maximum(paths, 1e-10))
            med = np.median(log_p, axis=0)
            p10 = np.percentile(log_p, 10, axis=0)
            p90 = np.percentile(log_p, 90, axis=0)
            x = list(range(n_rounds + 1))
            fig2.add_trace(go.Scatter(x=x, y=10**med, name=label,
                                       line=dict(color=color, width=2.5)))
            fig2.add_trace(go.Scatter(
                x=x + x[::-1],
                y=list(10**p90) + list(10**p10)[::-1],
                fill="toself",
                fillcolor=_hex_to_rgba(color, 0.12) if color.startswith("#") else "rgba(0,0,0,0.05)",
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=False
            ))

    fig2.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
        title=f"Median Bankroll (log scale) — {n_sims} paths, shaded = 10th–90th pct",
        xaxis_title="Round", yaxis_title="Bankroll (log scale)",
        yaxis_type="log",
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=10, r=10, t=50, b=30),
    )
    st.plotly_chart(fig2, width="stretch")

    # Comparison table
    if f_star > 0:
        st.subheader("Strategy Comparison Table")
        rows = []
        for mult, name in [(0.25, "¼ Kelly"), (0.5, "½ Kelly"), (0.75, "¾ Kelly"),
                           (1.0, "Kelly (f*)"), (1.5, "1.5× Kelly"), (2.0, "2× Kelly")]:
            f = f_star * mult
            if 0 < f < 1:
                g = expected_log_growth(f, p, b)
                ruin = ruin_probability(f, p, b, n_rounds)
                dbl = median_doubling_time(f, p, b)
                rows.append({
                    "Strategy": name,
                    "Fraction": f"{f*100:.2f}%",
                    "E[log growth]": f"{g:.5f}",
                    "Ruin rate": f"{ruin:.1%}",
                    "Doubling time": f"{dbl:.0f} rounds" if dbl < 1e6 else "∞"
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Ruin = bankroll < 1% of initial after the specified rounds.")
