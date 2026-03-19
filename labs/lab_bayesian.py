import streamlit as st
import plotly.graph_objects as go
import numpy as np
from core.bayesian import (
    beta_parameters_from_prior, update_posterior, posterior_stats,
    beta_pdf_points, sequential_posteriors
)

ACCENT = "#60a5fa"
PRIOR_LABELS = {
    "uniform": "Uniform Beta(1,1)",
    "jeffreys": "Jeffreys Beta(½,½)",
    "informative_heads": "Strong Heads β(10,2)",
    "informative_tails": "Strong Tails β(2,10)",
    "custom": "Custom",
}


def render():
    st.markdown(f"""
    <div class="theorem-card" style="--lab-accent:{ACCENT}">
        <strong>Core Insight:</strong> Your prior washes out. With enough data, everyone converges —
        no matter what you believed before.
    </div>
    """, unsafe_allow_html=True)

    # Init state
    for key, val in [("heads", 0), ("tails", 0), ("obs_seq", [])]:
        if key not in st.session_state:
            st.session_state[key] = val

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Prior")
        prior_type = st.radio("Prior distribution", list(PRIOR_LABELS.keys()),
                               format_func=lambda x: PRIOR_LABELS[x])
        c_alpha, c_beta = 2.0, 2.0
        if prior_type == "custom":
            c_alpha = st.slider("α", 0.1, 30.0, 2.0, 0.1)
            c_beta = st.slider("β", 0.1, 30.0, 2.0, 0.1)

        alpha0, beta0 = beta_parameters_from_prior(prior_type, c_alpha, c_beta)
        st.caption(f"Prior: Beta({alpha0:.1f}, {beta0:.1f})")

        st.subheader("Observations")
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            if st.button("Heads", use_container_width=True):
                st.session_state.heads += 1
                st.session_state.obs_seq.append(1)
        with r1c2:
            if st.button("Tails", use_container_width=True):
                st.session_state.tails += 1
                st.session_state.obs_seq.append(0)
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            if st.button("+10 H", use_container_width=True):
                st.session_state.heads += 10
                st.session_state.obs_seq.extend([1] * 10)
        with r2c2:
            if st.button("+10 T", use_container_width=True):
                st.session_state.tails += 10
                st.session_state.obs_seq.extend([0] * 10)
        r3c1, r3c2 = st.columns(2)
        with r3c1:
            if st.button("+100 H", use_container_width=True):
                st.session_state.heads += 100
                st.session_state.obs_seq.extend([1] * 100)
        with r3c2:
            if st.button("+100 T", use_container_width=True):
                st.session_state.tails += 100
                st.session_state.obs_seq.extend([0] * 100)
        if st.button("Reset", use_container_width=True, type="secondary"):
            st.session_state.heads = 0
            st.session_state.tails = 0
            st.session_state.obs_seq = []

        heads = st.session_state.heads
        tails = st.session_state.tails
        total = heads + tails
        st.metric("Heads", heads)
        st.metric("Tails", tails)
        if total > 0:
            st.metric("Empirical frequency", f"{heads/total:.4f}")

    with col2:
        heads = st.session_state.heads
        tails = st.session_state.tails
        alpha_p, beta_p = update_posterior(alpha0, beta0, heads, tails)
        stats = posterior_stats(alpha_p, beta_p)

        x_prior, y_prior = beta_pdf_points(alpha0, beta0)
        x_post, y_post = beta_pdf_points(alpha_p, beta_p)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_prior, y=y_prior, name=f"Prior Beta({alpha0:.1f},{beta0:.1f})",
            line=dict(color=ACCENT, dash="dash", width=1.5), opacity=0.6
        ))
        fig.add_trace(go.Scatter(
            x=x_post, y=y_post, name=f"Posterior Beta({alpha_p:.1f},{beta_p:.1f})",
            line=dict(color=ACCENT, width=2.5),
            fill="tozeroy", fillcolor="rgba(59,130,246,0.12)"
        ))
        fig.add_vline(x=stats["mean"], line_color=ACCENT, line_width=1.5,
                      annotation_text=f"Mean: {stats['mean']:.3f}",
                      annotation_position="top right")
        if heads + tails > 0:
            fig.add_vrect(x0=stats["ci_low"], x1=stats["ci_high"],
                          fillcolor="rgba(59,130,246,0.07)", layer="below",
                          line_width=0,
                          annotation_text=f"95% CI", annotation_position="top left",
                          annotation_font_size=10)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=300,
            title=f"Posterior after {heads+tails} observations",
            xaxis_title="θ (true probability of heads)",
            yaxis_title="Density",
            xaxis_range=[0, 1],
            legend=dict(orientation="h", y=1.12, x=0),
            margin=dict(l=10, r=10, t=50, b=30),
            font=dict(family="Source Sans 3, sans-serif"),
        )
        st.plotly_chart(fig, width="stretch")

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.metric("Post. Mean", f"{stats['mean']:.4f}")
        with mc2:
            st.metric("Post. Std", f"{stats['std']:.4f}")
        with mc3:
            st.metric("95% CI Low", f"{stats['ci_low']:.4f}")
        with mc4:
            st.metric("95% CI High", f"{stats['ci_high']:.4f}")

    # Sequential timeline
    obs_seq = st.session_state.obs_seq
    if obs_seq:
        st.subheader("Sequential Update Timeline")
        seq = sequential_posteriors(alpha0, beta0, obs_seq)
        means = [a / (a + b) for a, b in seq]
        x_vals = list(range(len(means)))

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=x_vals, y=means, mode="lines",
            line=dict(color=ACCENT, width=2), name="Posterior mean"
        ))
        fig2.add_hline(y=0.5, line_dash="dot", line_color="#9ca3af",
                       annotation_text="0.5 (fair coin)")
        if len(obs_seq) > 0:
            mle = sum(obs_seq) / len(obs_seq)
            fig2.add_hline(y=mle, line_dash="dash", line_color="#10b981",
                           annotation_text=f"MLE={mle:.3f}")
        fig2.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=180,
            xaxis_title="Number of observations",
            yaxis_title="Posterior mean",
            yaxis_range=[0, 1],
            margin=dict(l=10, r=10, t=20, b=30),
        )
        st.plotly_chart(fig2, width="stretch")

    # Convergence race
    st.subheader("Convergence Race — 4 Priors, Same Data")
    prior_configs = [
        ("Uniform β(1,1)", "uniform", 1.0, 1.0, "#3b82f6"),
        ("Jeffreys β(½,½)", "jeffreys", 0.5, 0.5, "#10b981"),
        ("Strong Heads β(10,2)", "informative_heads", 10.0, 2.0, "#ef4444"),
        ("Strong Tails β(2,10)", "informative_tails", 2.0, 10.0, "#f59e0b"),
    ]
    fig3 = go.Figure()
    for name, pt, pa, pb, color in prior_configs:
        a0, b0 = beta_parameters_from_prior(pt, pa, pb)
        seq = sequential_posteriors(a0, b0, obs_seq)
        means3 = [a / (a + b) for a, b in seq]
        fig3.add_trace(go.Scatter(
            x=list(range(len(means3))), y=means3,
            name=name, line=dict(color=color, width=2)
        ))
    fig3.add_hline(y=0.5, line_dash="dot", line_color="#9ca3af")
    fig3.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=230,
        xaxis_title="Observations", yaxis_title="Posterior Mean",
        yaxis_range=[0, 1],
        margin=dict(l=10, r=10, t=20, b=30),
        legend=dict(orientation="h", y=1.12, x=0)
    )
    st.plotly_chart(fig3, width="stretch")
    st.caption("All four priors — even extreme ones — converge to the same posterior as evidence accumulates. The prior washes out.")
