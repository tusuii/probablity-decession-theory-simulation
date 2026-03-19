import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
from core.prisoners_dilemma import (
    STRATEGIES, run_tournament, play_match, evolutionary_tournament
)

ACCENT = "#22d3ee"


def _strategy_instances():
    return [S() for S in STRATEGIES]


def render():
    st.markdown(f"""
    <div class="theorem-card" style="--lab-accent:{ACCENT}">
        <strong>Core Insight:</strong> Cooperation is not altruism — it's the optimal long-run strategy.
        Tit-for-Tat wins not by being kind, but by being <em>clear</em>: nice, retaliatory, forgiving, and simple.
    </div>
    """, unsafe_allow_html=True)

    strats = _strategy_instances()
    all_names = [s.name for s in strats]

    tab1, tab2, tab3 = st.tabs(["Tournament", "Match Replay", "Evolution"])

    with tab1:
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Setup")
            selected_names = st.multiselect(
                "Strategies", all_names,
                default=all_names[:7]
            )
            n_rounds = st.slider("Rounds per match", 50, 500, 200, 50)
            noise = st.slider("Noise (trembling hand)", 0.0, 0.20, 0.0, 0.01,
                              help="Probability of accidental wrong move")
            n_reps = st.slider("Repetitions", 1, 5, 3)

            run = st.button("Run Tournament", type="primary", use_container_width=True)
            if run:
                sel = [S() for S in STRATEGIES if S().name in selected_names]
                with st.spinner("Running round-robin..."):
                    result = run_tournament(sel, n_rounds, n_reps, noise=noise)
                    st.session_state.pd_tournament = result

        with col2:
            if "pd_tournament" in st.session_state:
                result = st.session_state.pd_tournament
                rankings = result["rankings"]
                color_map = {s.name: s.color for s in strats}
                bar_colors = [color_map.get(name, "#888") for name in rankings.index]

                fig_rank = go.Figure(go.Bar(
                    x=rankings.values, y=rankings.index,
                    orientation="h", marker_color=bar_colors,
                    text=[f"{v:.0f}" for v in rankings.values],
                    textposition="outside",
                ))
                fig_rank.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280,
                    title="Tournament Rankings (Total Score)",
                    xaxis_title="Total score",
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=10, r=10, t=40, b=30),
                )
                st.plotly_chart(fig_rank, width="stretch")
            else:
                st.info("Select strategies and click Run Tournament.")

        if "pd_tournament" in st.session_state:
            result = st.session_state.pd_tournament
            scores = result["scores"]

            fig_heat = px.imshow(
                scores.values,
                labels=dict(x="Opponent (B)", y="Strategy (A)", color="Score"),
                x=scores.columns.tolist(),
                y=scores.index.tolist(),
                color_continuous_scale="RdYlGn",
                text_auto=".0f",
                aspect="auto",
                title="Score Matrix: Strategy A's score against Strategy B (rows vs cols)",
            )
            fig_heat.update_layout(
                height=350, margin=dict(l=10, r=10, t=50, b=30),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_heat, width="stretch")

            st.subheader("Cooperation Rate Matrix")
            coop = result["cooperation_matrix"]
            fig_coop = px.imshow(
                coop.values,
                labels=dict(x="Opponent", y="Strategy", color="Coop Rate"),
                x=coop.columns.tolist(), y=coop.index.tolist(),
                color_continuous_scale="RdYlGn", zmin=0, zmax=1,
                text_auto=".2f", aspect="auto",
                title="Cooperation Rate: How often does row strategy cooperate against column?"
            )
            fig_coop.update_layout(
                height=320, margin=dict(l=10, r=10, t=50, b=30),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_coop, width="stretch")

    with tab2:
        st.subheader("Match Replay")
        ca, cb = st.columns(2)
        with ca:
            sa_name = st.selectbox("Strategy A", all_names, index=2)
        with cb:
            sb_name = st.selectbox("Strategy B", all_names, index=1)

        replay_rounds = st.slider("Rounds", 20, 500, 100, 20, key="mr_rounds")
        replay_noise = st.slider("Noise", 0.0, 0.20, 0.0, 0.01, key="mr_noise")

        sa_inst = next((S() for S in STRATEGIES if S().name == sa_name), None)
        sb_inst = next((S() for S in STRATEGIES if S().name == sb_name), None)

        if sa_inst and sb_inst:
            match = play_match(sa_inst, sb_inst, replay_rounds, noise=replay_noise)
            rounds = list(range(1, replay_rounds + 1))

            # Move grid
            color_map_move = {
                ("C", "C"): "#10b981",   # mutual coop — green
                ("D", "D"): "#ef4444",   # mutual defect — red
                ("C", "D"): "#f59e0b",   # sucker — amber
                ("D", "C"): "#3b82f6",   # exploit — blue
            }
            dot_colors_a = [color_map_move[(ma, mb)] for ma, mb in zip(match["moves_a"], match["moves_b"])]
            dot_colors_b = [color_map_move[(mb, ma)] for mb, ma in zip(match["moves_b"], match["moves_a"])]

            fig_moves = go.Figure()
            fig_moves.add_trace(go.Scatter(
                x=rounds, y=[1.1] * replay_rounds, mode="markers",
                marker=dict(
                    symbol=["circle" if m == "C" else "x" for m in match["moves_a"]],
                    color=dot_colors_a, size=10
                ),
                name=sa_name
            ))
            fig_moves.add_trace(go.Scatter(
                x=rounds, y=[-0.1] * replay_rounds, mode="markers",
                marker=dict(
                    symbol=["circle" if m == "C" else "x" for m in match["moves_b"]],
                    color=dot_colors_b, size=10
                ),
                name=sb_name
            ))
            fig_moves.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=140,
                title=f"Moves: ● = Cooperate, × = Defect | Green=mutual C, Red=mutual D, Amber=exploited, Blue=exploiting",
                yaxis=dict(tickvals=[1.1, -0.1], ticktext=[sa_name, sb_name], range=[-0.8, 1.8]),
                xaxis_title="Round",
                legend=dict(orientation="h", y=1.2),
                margin=dict(l=10, r=10, t=60, b=30),
            )
            st.plotly_chart(fig_moves, width="stretch")

            # Cumulative scores
            cum_a = np.cumsum(match["scores_a"])
            cum_b = np.cumsum(match["scores_b"])
            color_a = next((s.color for s in strats if s.name == sa_name), ACCENT)
            color_b = next((s.color for s in strats if s.name == sb_name), "#ef4444")

            fig_scores = go.Figure()
            fig_scores.add_trace(go.Scatter(x=rounds, y=cum_a, name=sa_name,
                                             line=dict(color=color_a, width=2.5)))
            fig_scores.add_trace(go.Scatter(x=rounds, y=cum_b, name=sb_name,
                                             line=dict(color=color_b, width=2.5)))
            fig_scores.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=240,
                title=f"Cumulative Score — {sa_name}: {match['total_a']} | {sb_name}: {match['total_b']}",
                xaxis_title="Round", yaxis_title="Cumulative score",
                legend=dict(orientation="h", y=1.1),
                margin=dict(l=10, r=10, t=50, b=30),
            )
            st.plotly_chart(fig_scores, width="stretch")

            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1: st.metric(f"{sa_name} total", match["total_a"])
            with mc2: st.metric(f"{sb_name} total", match["total_b"])
            with mc3: st.metric(f"{sa_name} coop rate", f"{match['cooperation_rate_a']:.1%}")
            with mc4: st.metric(f"{sb_name} coop rate", f"{match['cooperation_rate_b']:.1%}")

    with tab3:
        st.subheader("Evolutionary Tournament")
        st.markdown("Each generation, strategies reproduce proportionally to their total tournament score. Watch how cooperation evolves.")

        ce1, ce2 = st.columns([1, 2])
        with ce1:
            n_gens = st.slider("Generations", 10, 100, 40, 5)
            n_rounds_evo = st.slider("Rounds / match", 20, 200, 50, 10)
            st.markdown("**Initial population:**")
            init_pop = {}
            for s in strats[:8]:
                init_pop[s.name] = st.number_input(
                    s.name, 0, 100, 10, 5, key=f"evo_{s.name}"
                )
            run_evo = st.button("Run Evolution", type="primary", use_container_width=True)
            if run_evo:
                pop_nonzero = {k: v for k, v in init_pop.items() if v > 0}
                with st.spinner("Simulating evolution..."):
                    history = evolutionary_tournament(pop_nonzero, n_gens, n_rounds_evo)
                    st.session_state.evo_history = history

        with ce2:
            if "evo_history" in st.session_state:
                history = st.session_state.evo_history
                all_strat_names = list(history[0].keys())
                color_map = {s.name: s.color for s in strats}

                fig_evo = go.Figure()
                for sname in all_strat_names:
                    pops = [gen.get(sname, 0) for gen in history]
                    if max(pops) > 0:
                        fig_evo.add_trace(go.Scatter(
                            x=list(range(len(history))), y=pops,
                            name=sname, mode="lines",
                            line=dict(color=color_map.get(sname, "#888"), width=2.5),
                            stackgroup="one",
                        ))

                fig_evo.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=360,
                    title="Strategy Populations Over Generations",
                    xaxis_title="Generation",
                    yaxis_title="Population count",
                    legend=dict(orientation="h", y=1.12),
                    margin=dict(l=10, r=10, t=60, b=30),
                )
                st.plotly_chart(fig_evo, width="stretch")
                st.caption("Always Defect often spikes early but collapses as cooperating strategies cluster together. Cooperation re-emerges via group dynamics.")
            else:
                st.info("Set populations and click Run Evolution.")

        st.subheader("Why Cooperation Emerges")
        st.markdown("""
| Property | Description |
|---|---|
| **Nice** | Never defects first |
| **Retaliatory** | Immediately punishes defection |
| **Forgiving** | Returns to cooperation after punishment |
| **Clear** | Simple enough that opponents can predict and reciprocate |

TFT has all four. Always Defect has none. In a **one-shot** game, defect always dominates.
In a **repeated** game, the shadow of the future changes the calculus completely.
""")
