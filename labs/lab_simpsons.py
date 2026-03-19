import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from core.simpsons import (
    generate_simpson_dataset, compute_aggregate_regression,
    compute_group_regressions, berkeley_admissions_data, paradox_strength
)

ACCENT = "#a78bfa"
GROUP_COLORS = ["#60a5fa", "#f87171", "#34d399", "#fbbf24", "#a78bfa"]


def render():
    st.markdown(f"""
    <div class="theorem-card" style="--lab-accent:{ACCENT}">
        <strong>Core Insight:</strong> An aggregate trend can be the exact opposite of every subgroup's trend.
        Always ask: what lurking variable is hiding in the data?
    </div>
    """, unsafe_allow_html=True)

    mode = st.radio("Dataset", ["UC Berkeley Admissions (1973)", "Custom Generator"], horizontal=True)
    st.divider()

    if mode == "UC Berkeley Admissions (1973)":
        _render_berkeley()
    else:
        _render_custom()


def _render_berkeley():
    df = berkeley_admissions_data()

    st.subheader("UC Berkeley 1973 — The Classic Simpson's Paradox")
    st.markdown("""
    A 1975 *Science* paper found apparent bias in UC Berkeley graduate admissions.
    The raw numbers showed women being rejected at higher rates than men.
    But decomposed by department, women were admitted at **equal or higher rates** in 4 of 6 departments.
    """)

    total_m = df["applicants_male"].sum()
    total_f = df["applicants_female"].sum()
    admitted_m = df["admitted_male"].sum()
    admitted_f = df["admitted_female"].sum()
    rate_m = admitted_m / total_m
    rate_f = admitted_f / total_f

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Overall: Men", f"{rate_m:.1%}", help="Aggregate male acceptance rate")
    with c2:
        st.metric("Overall: Women", f"{rate_f:.1%}",
                  delta=f"{(rate_f-rate_m)*100:+.1f}pp vs men")
    with c3:
        st.metric("Total male applicants", f"{total_m:,}")
    with c4:
        st.metric("Total female applicants", f"{total_f:,}")

    st.error("Aggregate view: Women appear *disadvantaged* (lower acceptance rate overall).")

    col1, col2 = st.columns(2)

    with col1:
        fig_dept = go.Figure()
        fig_dept.add_trace(go.Bar(x=df["department"], y=df["rate_male"],
                                   name="Male", marker_color="#60a5fa"))
        fig_dept.add_trace(go.Bar(x=df["department"], y=df["rate_female"],
                                   name="Female", marker_color="#f87171"))
        fig_dept.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280, barmode="group",
            title="Acceptance Rate by Department",
            yaxis_tickformat=".0%",
            yaxis_title="Acceptance rate",
            xaxis_title="Department",
            legend=dict(orientation="h", y=1.1),
            margin=dict(l=10, r=10, t=50, b=30),
        )
        st.plotly_chart(fig_dept, width="stretch")
        st.success("By department: Women admitted at **higher or equal** rates in most departments!")

    with col2:
        # Selectivity vs female fraction (the confound)
        df2 = df.copy()
        df2["total_applicants"] = df2["applicants_male"] + df2["applicants_female"]
        df2["total_admitted"] = df2["admitted_male"] + df2["admitted_female"]
        df2["selectivity"] = df2["total_admitted"] / df2["total_applicants"]
        df2["female_fraction"] = df2["applicants_female"] / df2["total_applicants"]

        fig_conf = go.Figure()
        fig_conf.add_trace(go.Scatter(
            x=df2["selectivity"], y=df2["female_fraction"],
            mode="markers+text",
            text=df2["department"],
            textposition="top center",
            marker=dict(
                size=np.sqrt(df2["total_applicants"]) * 1.5,
                color=ACCENT, opacity=0.75
            ),
        ))
        fig_conf.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280,
            title="The Lurking Variable: Department Selectivity",
            xaxis_title="Department selectivity (acceptance rate)",
            xaxis_tickformat=".0%",
            yaxis_title="Fraction of applicants who are women",
            yaxis_tickformat=".0%",
            margin=dict(l=10, r=10, t=50, b=30),
        )
        st.plotly_chart(fig_conf, width="stretch")
        st.caption("Women disproportionately applied to competitive (low-selectivity) departments — this confound drove the apparent aggregate disadvantage.")

    st.subheader("Department-level Data")
    display_df = df.copy()
    display_df["rate_male"] = display_df["rate_male"].map("{:.1%}".format)
    display_df["rate_female"] = display_df["rate_female"].map("{:.1%}".format)
    display_df.columns = ["Dept", "Men Applied", "Men Admitted", "Women Applied", "Women Admitted", "Men Rate", "Women Rate"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def _render_custom():
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Generator Controls")
        n_groups = st.slider("Number of groups", 2, 5, 2)
        group_size = st.slider("Samples per group", 20, 200, 60, 10)
        within_slope = st.slider("Within-group slope", -1.0, 1.0, 0.6, 0.05,
                                  help="Correlation direction inside each group")
        overall_slope = st.slider("Aggregate slope", -1.0, 1.0, -0.4, 0.05,
                                   help="Overall correlation when ignoring groups")
        noise = st.slider("Noise level", 0.01, 0.3, 0.08, 0.01)
        seed = st.number_input("Seed", 0, 9999, 42)
        show_agg = st.checkbox("Show aggregate trend line", True)
        show_grp = st.checkbox("Show per-group trend lines", True)
        show_ellipse = st.checkbox("Show group ellipses", False)

    df = generate_simpson_dataset(
        n_groups=n_groups,
        group_sizes=[group_size] * n_groups,
        overall_slope=overall_slope,
        within_slope=within_slope,
        noise=noise,
        seed=int(seed),
    )

    agg_reg = compute_aggregate_regression(df)
    group_regs = compute_group_regressions(df)
    strength = paradox_strength(df)

    with col2:
        fig = go.Figure()
        for i, label in enumerate(df["group_label"].unique()):
            subset = df[df["group_label"] == label]
            color = GROUP_COLORS[i % len(GROUP_COLORS)]
            fig.add_trace(go.Scatter(
                x=subset["x"], y=subset["y"],
                mode="markers", name=label,
                marker=dict(color=color, size=6, opacity=0.65)
            ))
            if show_grp and label in group_regs:
                reg = group_regs[label]
                xr = np.linspace(subset["x"].min(), subset["x"].max(), 80)
                yr = reg["slope"] * xr + reg["intercept"]
                fig.add_trace(go.Scatter(x=xr, y=yr, mode="lines",
                                          line=dict(color=color, width=2.5),
                                          showlegend=False))

        if show_agg:
            xr = np.linspace(df["x"].min(), df["x"].max(), 100)
            yr = agg_reg["slope"] * xr + agg_reg["intercept"]
            fig.add_trace(go.Scatter(
                x=xr, y=yr, mode="lines",
                name=f"Aggregate (slope={agg_reg['slope']:+.3f})",
                line=dict(color="#1a1714", width=2, dash="dash")
            ))

        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=340,
            title="Simpson's Paradox",
            xaxis_title="X", yaxis_title="Y",
            legend=dict(orientation="h", y=1.12),
            margin=dict(l=10, r=10, t=50, b=30),
        )
        st.plotly_chart(fig, width="stretch")

    # Summary metrics
    avg_grp = np.mean([v["slope"] for v in group_regs.values()]) if group_regs else 0
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Aggregate slope", f"{agg_reg['slope']:+.3f}")
    with c2:
        st.metric("Avg within-group slope", f"{avg_grp:+.3f}")
    with c3:
        verdict = "Paradox present ✓" if strength > 0.01 else "No paradox"
        st.metric("Paradox strength", f"{strength:.3f}", delta=verdict)

    if strength > 0.01:
        st.success("The aggregate slope and within-group slopes have **opposite signs** — Simpson's Paradox is present.")
    else:
        st.warning("No paradox detected. Try pushing aggregate slope negative while keeping within-slope positive.")

    st.subheader("Regression Summary")
    rows = [{"Group": "AGGREGATE (all data)", "Slope": f"{agg_reg['slope']:+.4f}", "R²": f"{agg_reg['r2']:.4f}"}]
    for label, reg in group_regs.items():
        rows.append({"Group": label, "Slope": f"{reg['slope']:+.4f}", "R²": f"{reg['r2']:.4f}"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
