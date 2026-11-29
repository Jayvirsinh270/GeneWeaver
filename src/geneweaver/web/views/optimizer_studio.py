"""
Workspace 3: Autonomous Auto-Repair Studio, Clickable Mutation Scratchpad & Multi-Guide Duel.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.optimizer import repair_and_optimize_guide
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.web.styles import get_plotly_theme


_BASE_CYCLE = {"A": "C", "C": "G", "G": "T", "T": "A"}


def _sync_scratch_from_text() -> None:
    """Syncs clickable scratchpad buffer when the user edits the text field directly."""
    val = st.session_state.get("scratchpad_text_input", "").upper().strip()
    filtered = "".join(c for c in val if c in "ACGT")[:20]
    st.session_state.scratch_seq_buffer = filtered


def _sync_scratch_to_active(target_seq: str) -> None:
    """Callback to reset scratchpad sequence to the active guide."""
    st.session_state.scratch_seq_buffer = target_seq
    st.session_state.scratchpad_text_input = target_seq


def _mutate_scratch_base(idx: int) -> None:
    """Callback to cycle nucleotide at index `idx` (A -> C -> G -> T -> A)."""
    current = st.session_state.get("scratch_seq_buffer", "").upper().strip()
    if len(current) != 20 or not (0 <= idx < 20):
        return
    mutated = list(current)
    mutated[idx] = _BASE_CYCLE.get(mutated[idx], "A")
    new_seq = "".join(mutated)
    st.session_state.scratch_seq_buffer = new_seq
    st.session_state.scratchpad_text_input = new_seq


def render_optimizer_workspace(is_light: bool, raw_guide: str, raw_pam: str) -> None:
    """Renders Workspace 3: Auto-Repair, Clickable Mutation Scratchpad & Head-to-Head Duel."""
    pt = get_plotly_theme(is_light)

    sub_repair, sub_scratch, sub_duel = st.tabs([
        "✨ Autonomous Guide Auto-Repair",
        "🔬 Clickable Mutation Scratchpad",
        "⚔️ Head-to-Head Multi-Guide Duel",
    ])

    # ---------------- SUBTAB 1: AUTONOMOUS GUIDE AUTO-REPAIR ----------------
    with sub_repair:
        st.subheader("✨ Autonomous CRISPR Guide Auto-Repair Engine")
        st.caption(
            "Analyzes high-risk off-target bottlenecks and synthesizes repaired alternatives using exonic codon shifting, "
            "5'-distal wobble engineering (Fu et al. Tru-gRNA), and terminal base optimization."
        )

        try:
            dossier = repair_and_optimize_guide(raw_guide[:20].ljust(20, "A"), raw_pam[:3])
            best = dossier.best_candidate

            st.markdown(
                f"""
                <div class="hero-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">
                        <div>
                            <span class="hero-badge">Top Clinical Lead</span>
                            <h3 style="color: var(--primary-indigo-fg); margin: 8px 0 4px 0;">
                                ✨ Repaired Guide: <code>{best.guide_sequence}</code>
                            </h3>
                            <p style="color: var(--text-secondary); margin: 0; font-size: 0.92rem;">
                                Strategy: <strong>{best.optimization_strategy}</strong> ·
                                <strong>{best.estimated_off_target_reduction}</strong>
                            </p>
                        </div>
                        <div style="text-align: right;">
                            <span style="font-size: 0.82rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em;">
                                Therapeutic Fitness
                            </span>
                            <div style="font-size: 1.9rem; font-weight: 800; color: var(--accent-mint); font-family: var(--font-mono);">
                                {best.therapeutic_fitness_index}/100
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_rep1, col_rep2 = st.columns([2, 1])
            with col_rep1:
                st.markdown(f"**Bioinformatic Fix Rationale:** {best.bio_rationale}")
            with col_rep2:
                if st.button("🚀 Apply Best Repaired Guide & Rescan", type="primary", width="stretch", key="adopt_best_repair_btn"):
                    st.session_state.active_guide = best.guide_sequence
                    st.session_state.active_pam = best.pam_motif
                    st.session_state.selected_disease_name = f"{st.session_state.selected_disease_name} (Auto-Repaired)"
                    st.session_state.trigger_scan = True
                    st.toast("Adopted repaired guide! Rescanning...", icon="✨")
                    st.rerun()

            st.markdown("---")
            st.markdown("#### 📋 All Generated Clinical Lead Candidates")

            cand_cols = st.columns(len(dossier.repaired_candidates))
            for i, cand in enumerate(dossier.repaired_candidates):
                with cand_cols[i]:
                    badge_color = (
                        "var(--accent-mint)"
                        if i == 0
                        else ("var(--primary-indigo-fg)" if i == 1 else "var(--accent-amber)")
                    )
                    st.markdown(
                        f"""
                        <div class="seq-card">
                            <strong style="color: {badge_color}; font-family: var(--font-sans);">
                                Candidate #{cand.rank} ({cand.optimization_strategy})
                            </strong><br/>
                            <code style="font-size: 0.94rem; display: inline-block; margin-top: 6px;">{cand.guide_sequence}</code>
                            <div style="font-size: 0.82rem; color: var(--text-secondary); margin-top: 8px; font-family: var(--font-sans);">
                                On-Target: <strong>{cand.on_target_score}%</strong> ({cand.on_target_tier})<br/>
                                Fitness: <strong>{cand.therapeutic_fitness_index}/100</strong><br/>
                                GC: <strong>{cand.gc_pct}%</strong> | Tm: <strong>{cand.melting_temp}°C</strong>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(f"🛡️ {cand.estimated_off_target_reduction}")
                    if st.button(f"Adopt Candidate #{cand.rank}", key=f"btn_cand_{cand.rank}", width="stretch"):
                        st.session_state.active_guide = cand.guide_sequence
                        st.session_state.active_pam = cand.pam_motif
                        st.session_state.selected_disease_name = f"{st.session_state.selected_disease_name} (Candidate #{cand.rank})"
                        st.session_state.trigger_scan = True
                        st.toast(f"Adopted Candidate #{cand.rank}! Launching scan...", icon="🚀")
                        st.rerun()
        except Exception as exc:
            st.error(f"Auto-Repair could not process sequence: {exc}")

    # ---------------- SUBTAB 2: CLICKABLE MUTATION SCRATCHPAD ----------------
    with sub_scratch:
        st.subheader("🔬 In-Silico Live Mutation Scratchpad (Interactive Base Synthesizer)")
        st.caption(
            "Click any nucleotide button below to cycle A → C → G → T in place (or edit the sequence directly) "
            "and watch Doench '16 efficiency, GC stability, and binding thermodynamics update instantaneously."
        )

        default_20 = raw_guide[:20].upper()
        if "scratch_seq_buffer" not in st.session_state:
            st.session_state.scratch_seq_buffer = default_20
        if "scratchpad_text_input" not in st.session_state:
            st.session_state.scratchpad_text_input = st.session_state.scratch_seq_buffer

        sc_col1, sc_col2, sc_col3 = st.columns([2.2, 0.9, 1.1])
        with sc_col1:
            scratch_seq = st.text_input(
                "20-nt Scratchpad Spacer",
                max_chars=20,
                key="scratchpad_text_input",
                on_change=_sync_scratch_from_text,
            ).upper().strip()
        with sc_col2:
            st.write("")
            st.write("")
            st.button(
                "🔄 Sync Active",
                width="stretch",
                key="sync_scratch_btn",
                on_click=_sync_scratch_to_active,
                args=(default_20,),
            )
        with sc_col3:
            st.write("")
            st.write("")
            if st.button("🚀 Scan This Mutant", type="primary", width="stretch", key="scan_scratch_btn"):
                if len(scratch_seq) == 20:
                    st.session_state.active_guide = scratch_seq
                    st.session_state.selected_disease_name = "Custom In-Silico Mutant"
                    st.session_state.trigger_scan = True
                    st.rerun()

        if len(scratch_seq) == 20:
            # Clickable 20-nt interactive nucleotide row
            st.markdown("##### 🧬 Click any base position to mutate (1–10 Distal · 11–20 Seed Core)")
            base_cols = st.columns(20)
            for idx, ch in enumerate(scratch_seq):
                pos = idx + 1
                zone_tag = "S" if pos >= 11 else "D"
                with base_cols[idx]:
                    st.button(
                        f"{ch}\n{pos}",
                        key=f"scratch_base_btn_{idx}",
                        help=f"Position {pos} ({'Seed Core' if zone_tag == 'S' else 'Distal'}): click to mutate {ch} → {_BASE_CYCLE.get(ch, 'A')}",
                        width="stretch",
                        on_click=_mutate_scratch_base,
                        args=(idx,),
                    )

            sc_eval = evaluate_on_target_efficiency(scratch_seq, raw_pam[:3])
            sc_gc = calculate_gc_content(scratch_seq)
            sc_tm = estimate_melting_temp(scratch_seq)

            tiles_html = ""
            for idx, char in enumerate(scratch_seq):
                pos = idx + 1
                if pos == 20:
                    cls = "match-tile"
                elif pos in (1, 2) and char == "T":
                    cls = "mismatch-tile"
                elif pos >= 11:
                    cls = "seed-tile"
                else:
                    cls = "neutral-tile"
                tiles_html += f"<span class='base-tile {cls}'>{char}<sub>{pos}</sub></span>"
            tiles_html += f" &nbsp; <span class='base-tile pam-tile'>{raw_pam[:3]}<sub>PAM</sub></span>"

            st.markdown(f"<div class='seq-card'>{tiles_html}</div>", unsafe_allow_html=True)
            st.caption("Indigo tiles (11–20): Intolerant Seed Core · Emerald #20: Optimal 3' anchor · Purple: PAM lock")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("🎯 On-Target Cleavage", f"{sc_eval.score}/100", delta=sc_eval.tier)
            with m2:
                st.metric("🧬 GC Content", f"{sc_gc}%", delta="Ideal 40–60%" if 40 <= sc_gc <= 60 else "Sub-optimal")
            with m3:
                st.metric("🌡️ Duplex Tm", f"{sc_tm}°C", delta="Wallace Model")
            with m4:
                seed_gc = calculate_gc_content(scratch_seq[10:20])
                st.metric("🔒 Seed GC Density", f"{seed_gc}%", delta="R-loop Anchor")

            if sc_eval.bonuses:
                st.success("✅ " + " | ".join(sc_eval.bonuses))
            if sc_eval.penalties:
                st.warning("⚠️ " + " | ".join(sc_eval.penalties))
        else:
            st.info(f"Enter exactly 20 A/C/G/T nucleotides to activate live biophysical telemetry ({len(scratch_seq)}/20 entered).")

    # ---------------- SUBTAB 3: HEAD-TO-HEAD DUEL ----------------
    with sub_duel:
        st.subheader("⚔️ Head-to-Head Multi-Guide Duel")
        st.caption("Compare two candidate sgRNAs side-by-side to select the optimal clinical lead:")

        duel_col1, duel_col2 = st.columns(2)
        with duel_col1:
            guide_a = st.text_input("Candidate Guide A", value=raw_guide[:20], max_chars=20, key="duel_guide_a").upper().strip()
        with duel_col2:
            guide_b = st.text_input("Candidate Guide B", value="CTAACAGTTGCTTTTATCAC", max_chars=20, key="duel_guide_b").upper().strip()

        if len(guide_a) == 20 and len(guide_b) == 20:
            ot_a = evaluate_on_target_efficiency(guide_a, "NGG")
            ot_b = evaluate_on_target_efficiency(guide_b, "NGG")

            d_c1, d_c2 = st.columns(2)
            with d_c1:
                st.markdown(
                    f"""
                    <div class="glass-card" style="border-left: 4px solid var(--primary-indigo);">
                        <h4>🅰️ Guide A: <code>{guide_a}</code></h4>
                        <p>
                            <strong>On-Target Efficiency:</strong> {ot_a.score}/100 ({ot_a.tier})<br/>
                            <strong>GC Content:</strong> <code>{ot_a.gc_content_pct}%</code> ·
                            <strong>Melting Temp:</strong> <code>{ot_a.melting_temp_c}°C</code><br/>
                            <strong>Verdict:</strong> {ot_a.summary}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for p in ot_a.penalties:
                    st.caption(f"⚠️ {p}")

            with d_c2:
                st.markdown(
                    f"""
                    <div class="glass-card" style="border-left: 4px solid var(--accent-amber);">
                        <h4>🅱️ Guide B: <code>{guide_b}</code></h4>
                        <p>
                            <strong>On-Target Efficiency:</strong> {ot_b.score}/100 ({ot_b.tier})<br/>
                            <strong>GC Content:</strong> <code>{ot_b.gc_content_pct}%</code> ·
                            <strong>Melting Temp:</strong> <code>{ot_b.melting_temp_c}°C</code><br/>
                            <strong>Verdict:</strong> {ot_b.summary}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for p in ot_b.penalties:
                    st.caption(f"⚠️ {p}")

            duel_df = pd.DataFrame({
                "Metric": ["On-Target Efficiency", "GC Balance", "Hybridization Tm"],
                "Guide A": [ot_a.score, ot_a.gc_content_pct, ot_a.melting_temp_c],
                "Guide B": [ot_b.score, ot_b.gc_content_pct, ot_b.melting_temp_c],
            })
            fig_duel = go.Figure(data=[
                go.Bar(name="Guide A", x=duel_df["Metric"], y=duel_df["Guide A"], marker_color="#4F46E5"),
                go.Bar(name="Guide B", x=duel_df["Metric"], y=duel_df["Guide B"], marker_color="#D97706"),
            ])
            fig_duel.update_layout(
                barmode="group",
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                font=dict(color=pt["font_color"]),
                height=320,
            )
            st.plotly_chart(fig_duel, width="stretch")

            if ot_a.score > ot_b.score:
                winner = "🅰️ Candidate Guide A"
                reason = f"higher on-target cleavage score ({ot_a.score} vs {ot_b.score}) and superior nucleotide composition."
            elif ot_b.score > ot_a.score:
                winner = "🅱️ Candidate Guide B"
                reason = f"higher on-target cleavage score ({ot_b.score} vs {ot_a.score}) and superior nucleotide composition."
            else:
                winner = "Both Guides Comparable"
                reason = "identical on-target scores. Selection should be guided by empirical off-target count."

            st.success(f"🏆 **Recommended Lead Candidate:** **{winner}** based on {reason}")
        else:
            st.warning("Please ensure both Guide A and Guide B are exactly 20 nucleotides.")
