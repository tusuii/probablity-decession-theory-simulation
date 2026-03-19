import streamlit as st
import plotly.graph_objects as go
import numpy as np
import math
import pandas as pd
from core.secretary import (
    optimal_stopping_threshold, success_probability_exact,
    success_probability_vs_threshold, simulate_secretary,
    animate_single_run, explore_all_n
)

ACCENT = "#fbbf24"


def render():
    st.markdown(f"""
    <div class="theorem-card" style="--lab-accent:{ACCENT}">
        <strong>Core Insight:</strong> Reject exactly 37% of candidates — no matter the pool size.
        Then take the next one better than all you've seen. This is <em>provably</em> optimal,
        with success probability converging to 1/e ≈ 36.8%.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Pool Parameters")
        n = st.slider("Pool size (n)", 5, 300, 100, 5)
        r_star = optimal_stopping_threshold(n)
        p_star = success_probability_exact(n, r_star)

        st.metric("Optimal threshold r*", r_star)
        st.metric("Skip fraction", f"{r_star/n:.3f}  ({r_star/n*100:.1f}%)")
        st.metric("P(success | r*)", f"{p_star:.4f}")
        st.metric("1/e (limiting value)", f"{1/math.e:.6f}…")

        st.divider()
        st.markdown(f"""
**Strategy:**
1. **Observe** (and reject) the first **{r_star}** candidates
2. **Select** the next candidate who beats all previous

This uses no lookahead — only past information.
""")

    with col2:
        probs = success_probability_vs_threshold(n)
        r_vals = list(range(1, n + 1))
        colors = [ACCENT if r == r_star else "#e5e7eb" for r in r_vals]

        fig = go.Figure()
        fig.add_trace(go.Bar(x=r_vals, y=probs, marker_color=colors,
                              name="P(success)"))
        fig.add_hline(y=1 / math.e, line_dash="dash", line_color="#6b7280",
                      annotation_text=f"1/e ≈ {1/math.e:.4f}")
        fig.add_vline(x=r_star, line_color=ACCENT, line_width=1.5,
                      annotation_text=f"r* = {r_star}")
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280,
            title="P(select best candidate) vs Rejection Threshold",
            xaxis_title="Threshold r (# to reject)",
            yaxis_title="P(success)",
            margin=dict(l=10, r=10, t=40, b=30),
        )
        st.plotly_chart(fig, width="stretch")

    # Single run animation
    st.subheader("Single Run Walkthrough")
    col_a, col_b = st.columns([1, 3])
    with col_a:
        custom_r = st.slider("Threshold r", 1, n, r_star, key="sr_thresh")
        run_seed = st.number_input("Run seed", 0, 9999, 42, key="sr_seed")
        if st.button("New run", type="primary", use_container_width=True):
            st.session_state["sr_run_seed"] = int(run_seed) + 1

    seed_use = st.session_state.get("sr_run_seed", int(run_seed))
    frames = animate_single_run(n, custom_r, seed=seed_use)

    with col_b:
        if frames:
            last = frames[-1]
            selected_frame = next((f for f in reversed(frames) if f["action"] == "select"), last)
            is_win = selected_frame.get("is_global_best", False)

            pos = [f["position"] for f in frames]
            rank = [f["candidate_rank"] for f in frames]
            bar_colors = []
            for f in frames:
                if f["action"] == "select":
                    bar_colors.append("#10b981" if f["is_global_best"] else "#ef4444")
                elif f["phase"] == "explore":
                    bar_colors.append("#d1d5db")
                else:
                    bar_colors.append("#fbbf24")

            title_str = f"{'✅ SUCCESS — selected the best candidate!' if is_win else '❌ Missed — not the best'}"
            fig_anim = go.Figure()
            fig_anim.add_trace(go.Bar(
                x=pos, y=rank,
                marker_color=bar_colors,
                text=rank, textposition="outside",
            ))
            fig_anim.add_vline(x=custom_r - 0.5, line_dash="dash",
                               line_color=ACCENT, line_width=1.5,
                               annotation_text="Explore | Select",
                               annotation_position="top right")
            fig_anim.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=240,
                title=title_str,
                xaxis_title="Position in sequence",
                yaxis_title="Rank (1=best)",
                yaxis_range=[0, min(n + 2, 50)],
                showlegend=False,
                margin=dict(l=10, r=10, t=50, b=30),
            )
            st.plotly_chart(fig_anim, width="stretch")
            st.caption(f"Gray = explore phase (reject). Yellow = selection phase (still rejecting). Green/Red = final selection. Lower rank = better.")

    # Strategy comparison
    st.subheader("Strategy Comparison (Simulated)")
    n_sims = st.slider("Simulations per strategy", 1000, 10000, 3000, 1000, key="sec_nsims")

    strategies = [
        ("No skip (pick first)", 1, "#9ca3af"),
        (f"Skip 10% (r={max(1,n//10)})", max(1, n // 10), "#3b82f6"),
        (f"Optimal r*={r_star} (37%)", r_star, ACCENT),
        (f"Skip 50% (r={n//2})", n // 2, "#8b5cf6"),
        (f"Skip 63% (r={min(n-1, int(0.63*n))})", min(n - 1, int(0.63 * n)), "#ef4444"),
    ]

    rows = []
    for label, r, color in strategies:
        sim = simulate_secretary(n, r, n_sims, seed=42)
        theory = success_probability_exact(n, r)
        rows.append({
            "Strategy": label,
            "r": r,
            "Skip %": f"{r/n:.1%}",
            "Theory P(success)": f"{theory:.4f}",
            "Simulated P(success)": f"{sim['success_rate']:.4f}",
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Convergence to 1/e
    st.subheader("Convergence to 1/e as n → ∞")
    conv_df = explore_all_n(200)
    fig_conv = go.Figure()
    fig_conv.add_trace(go.Scatter(
        x=conv_df["n"], y=conv_df["p_success"],
        line=dict(color=ACCENT, width=2.5), name="P(success | r*)"
    ))
    fig_conv.add_hline(y=1 / math.e, line_dash="dash", line_color="#6b7280",
                       annotation_text=f"1/e = {1/math.e:.6f}…")
    fig_conv.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=220,
        title="Optimal success probability converges to 1/e",
        xaxis_title="Pool size n", yaxis_title="P(success | r*)",
        yaxis_range=[0, 0.45],
        margin=dict(l=10, r=10, t=40, b=30),
    )
    st.plotly_chart(fig_conv, width="stretch")
    st.caption("No matter the pool size, the optimal strategy guarantees you'll pick the best candidate ~36.8% of the time. The 1/e limit is exact.")
