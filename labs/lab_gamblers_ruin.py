import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from core.gamblers_ruin import (
    ruin_probability_exact, expected_duration_exact,
    simulate_random_walks, capital_trajectory_stats
)

ACCENT = "#f87171"


def render():
    st.markdown(f"""
    <div class="theorem-card" style="--lab-accent:{ACCENT}">
        <strong>Core Insight:</strong> Capital adequacy matters more than edge.
        A 1% edge with 10% capitalization still means ~90% ruin probability.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Parameters")
        p = st.slider("Win probability (p)", 0.30, 0.70, 0.51, 0.01)
        start = st.slider("Starting capital ($)", 5, 500, 100, 5)
        target = st.slider("Target ($)", start + 5, start * 10, start * 2, 5)
        n_sims = st.slider("Simulations", 100, 1000, 500, 100)
        max_steps = st.select_slider("Max steps", [1000, 5000, 10000, 25000], 10000)
        run = st.button("Run Simulation", type="primary", use_container_width=True)

        st.divider()
        ruin_e = ruin_probability_exact(p, start, target)
        dur_e = expected_duration_exact(p, start, target)

        st.markdown("**Exact closed-form results:**")
        st.metric("P(ruin)", f"{ruin_e:.4f}")
        st.metric("P(success)", f"{1-ruin_e:.4f}")
        st.metric("E[steps]", f"{dur_e:,.0f}")

        q = 1 - p
        if abs(p - 0.5) < 0.001:
            st.caption("p=0.5: P(ruin) = 1 − start/target (pure random walk)")
        else:
            st.caption("P(ruin) = [(q/p)ˢ − (q/p)ᵗ] / [1 − (q/p)ᵗ]")

    with col2:
        if run or "gr_result" not in st.session_state:
            with st.spinner("Simulating..."):
                res = simulate_random_walks(p, start, target, n_sims, int(max_steps))
                st.session_state.gr_result = res
                st.session_state.gr_params = (p, start, target, n_sims, max_steps)

        res = st.session_state.gr_result
        paths = res["paths"]
        fc = res["final_capitals"]
        stride = res.get("step_stride", 1)

        n_stored = paths.shape[1]
        x = [i * stride for i in range(n_stored)]

        ruin_mask = fc <= 0
        succ_mask = fc >= target

        fig = go.Figure()

        # Sample paths
        n_show = min(30, n_sims)
        r_idx = np.where(ruin_mask)[0][:n_show // 2]
        s_idx = np.where(succ_mask)[0][:n_show // 2]

        for idx in r_idx:
            fig.add_trace(go.Scatter(x=x, y=paths[idx], mode="lines",
                                      line=dict(color="rgba(239,68,68,0.2)", width=1),
                                      showlegend=False))
        for idx in s_idx:
            fig.add_trace(go.Scatter(x=x, y=paths[idx], mode="lines",
                                      line=dict(color="rgba(16,185,129,0.2)", width=1),
                                      showlegend=False))

        stats = capital_trajectory_stats(paths)
        fig.add_trace(go.Scatter(x=x, y=stats["median"], name="Median",
                                  line=dict(color=ACCENT, width=2.5)))
        fig.add_trace(go.Scatter(
            x=x + x[::-1],
            y=list(stats["p90"]) + list(stats["p10"])[::-1],
            fill="toself", fillcolor="rgba(239,68,68,0.08)",
            line=dict(color="rgba(0,0,0,0)"), name="10th–90th pct"
        ))
        fig.add_hline(y=target, line_dash="dash", line_color="#10b981",
                      annotation_text=f"Target ${target}")
        fig.add_hline(y=0, line_dash="dash", line_color=ACCENT,
                      annotation_text="Ruin")

        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
            title=f"Random Walks — {n_show} sample paths shown",
            xaxis_title="Steps", yaxis_title="Capital ($)",
            legend=dict(orientation="h", y=1.1),
            margin=dict(l=10, r=10, t=50, b=30),
        )
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Simulated P(ruin)", f"{res['ruin_probability']:.4f}")
        with c2:
            st.metric("Exact P(ruin)", f"{ruin_e:.4f}")
        with c3:
            st.metric("Mean steps", f"{res['mean_duration']:,.0f}")

    # Capital adequacy heatmap
    st.subheader("Capital Adequacy Heatmap — P(Ruin)")
    starts_h = list(range(10, 201, 20))
    targets_h = list(range(20, 401, 40))

    heat = np.zeros((len(targets_h), len(starts_h)))
    for i, t in enumerate(targets_h):
        for j, s in enumerate(starts_h):
            heat[i, j] = ruin_probability_exact(p, s, t) if s < t else 0.0

    fig_h = go.Figure(go.Heatmap(
        z=heat,
        x=[str(s) for s in starts_h],
        y=[str(t) for t in targets_h],
        colorscale="RdYlGn_r",
        zmin=0, zmax=1,
        colorbar=dict(title="P(Ruin)", tickformat=".0%"),
    ))
    fig_h.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320,
        title=f"P(Ruin) at p={p:.2f} — row=target, col=start",
        xaxis_title="Starting capital ($)",
        yaxis_title="Target capital ($)",
        margin=dict(l=10, r=10, t=40, b=30),
    )
    st.plotly_chart(fig_h, width="stretch")
    st.caption(f"At p={p:.2f}: to reach double your money (start→2×start) with <10% ruin risk requires enormous capitalization relative to target.")

    # House edge sweep
    st.subheader("Edge Sensitivity: P(Ruin) vs Win Probability")
    p_vals = np.linspace(0.40, 0.60, 100)
    ruin_vals = [ruin_probability_exact(pv, start, target) for pv in p_vals]

    fig_edge = go.Figure()
    fig_edge.add_trace(go.Scatter(
        x=p_vals, y=ruin_vals,
        line=dict(color=ACCENT, width=2.5), fill="tozeroy",
        fillcolor="rgba(239,68,68,0.1)"
    ))
    fig_edge.add_vline(x=0.5, line_dash="dash", line_color="#6b7280",
                       annotation_text="p=0.5 (fair)")
    fig_edge.add_vline(x=p, line_color=ACCENT, line_dash="dot",
                       annotation_text=f"p={p:.2f}")
    fig_edge.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=220,
        xaxis_title="Win probability (p)",
        yaxis_title="P(Ruin)",
        yaxis_tickformat=".0%",
        title=f"P(Ruin) vs Edge — start=${start}, target=${target}",
        margin=dict(l=10, r=10, t=40, b=30),
    )
    st.plotly_chart(fig_edge, width="stretch")
