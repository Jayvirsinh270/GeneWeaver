"""
Workspace 3: Autonomous Auto-Repair Studio, Clickable Mutation Scratchpad & Multi-Guide Duel.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.batch_screener import screen_guides_batch
from geneweaver.biology.gene_search import GENE_DATABASE
from geneweaver.biology.guide_tiler import tile_sequence_sgrnas
from geneweaver.biology.nucleases import get_supported_nucleases, normalize_guide_for_nuclease
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.optimizer import repair_and_optimize_guide
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.biology.rna_folding import predict_sgrna_folding
from geneweaver.web.styles import get_plotly_theme, render_simple_guide


_BASE_CYCLE = {"A": "C", "C": "G", "G": "T", "T": "A"}


def _sync_scratch_from_text() -> None:
    """Syncs clickable scratchpad buffer when the user edits the text field directly."""
    val = st.session_state.get("scratchpad_text_input", "").upper().strip()
    filtered = "".join(c for c in val if c in "ACGT")
    st.session_state.scratch_seq_buffer = filtered


def _sync_scratch_to_active(target_seq: str) -> None:
    """Callback to reset scratchpad sequence to the active guide."""
    st.session_state.scratch_seq_buffer = target_seq
    st.session_state.scratchpad_text_input = target_seq


def _mutate_scratch_base(idx: int) -> None:
    """Callback to cycle nucleotide at index `idx` (A -> C -> G -> T -> A)."""
    current = st.session_state.get("scratch_seq_buffer", "").upper().strip()
    if not current or not (0 <= idx < len(current)):
        return
    mutated = list(current)
    mutated[idx] = _BASE_CYCLE.get(mutated[idx], "A")
    new_seq = "".join(mutated)
    st.session_state.scratch_seq_buffer = new_seq
    st.session_state.scratchpad_text_input = new_seq


def render_optimizer_workspace(
    is_light: bool,
    raw_guide: str,
    raw_pam: str,
    fasta_path: str = "",
    nuclease_id: str = "sp_cas9",
    max_mismatches: int = 4,
    include_bulges: bool = False,
    is_simple: bool = False,
) -> None:
    """Renders Workspace 3: Auto-Repair, Clickable Mutation Scratchpad, Duel & Batch Guide Screener."""
    pt = get_plotly_theme(is_light)

    sub_repair, sub_scratch, sub_duel, sub_batch, sub_tiler = st.tabs([
        "✨ Auto-Fix Risky Guide" if is_simple else "✨ Autonomous Guide Auto-Repair",
        "🔬 Play With DNA Letters" if is_simple else "🔬 Clickable Mutation Scratchpad",
        "⚔️ Compare Two Guides" if is_simple else "⚔️ Head-to-Head Multi-Guide Duel",
        "🏆 Rank Many Guides at Once" if is_simple else "🏆 Batch Guide Screener",
        "🧬 Design Guides for a Gene" if is_simple else "🧬 Whole-Gene sgRNA Tiler",
    ])

    # ---------------- SUBTAB 1: AUTONOMOUS GUIDE AUTO-REPAIR ----------------
    with sub_repair:
        st.subheader(
            "✨ Automatic Guide Fixer (Safer Alternatives)"
            if is_simple
            else "✨ Autonomous CRISPR Guide Auto-Repair Engine"
        )
        st.caption(
            "Did your Safety Scan find accidental cuts? This tool adjusts 1–2 non-essential letters to reduce accidental DNA damage while keeping your target gene cut intact."
            if is_simple
            else "Analyzes high-risk off-target bottlenecks and synthesizes repaired alternatives using exonic codon shifting, 5'-distal wobble engineering (Fu et al. Tru-gRNA), and terminal base optimization."
        )
        render_simple_guide(
            is_simple,
            "How Auto-Fix Works",
            "CRISPR allows small tweaks near the left end of the 20-letter guide. GeneWeaver tests safer variations and scores them out of 100.",
            bullets=[
                "<strong>Overall Quality Score (Out of 100):</strong> Higher means stronger target cutting AND fewer off-target risks.",
                "Click <strong>Apply Best Repaired Guide & Rescan</strong> to switch to the top fix right away.",
            ],
        )

        try:
            active_disease = str(st.session_state.get("selected_disease_name", "")).upper()
            matched_flank = next(
                (
                    entry.target_exon_sequence
                    for sym, entry in GENE_DATABASE.items()
                    if sym in active_disease or raw_guide[:20] in entry.target_exon_sequence
                ),
                None,
            )
            dossier = repair_and_optimize_guide(
                raw_guide,
                raw_pam,
                locus_flank=matched_flank,
                nuclease_id=nuclease_id,
            )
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
                                {'Overall Quality Score' if is_simple else 'Therapeutic Fitness'}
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
        st.subheader(
            "🔬 Interactive DNA Letter Sandbox"
            if is_simple
            else "🔬 In-Silico Live Mutation Scratchpad (Interactive Base Synthesizer)"
        )
        st.caption(
            "Click any letter button (1–20) below to change A → C → G → T and watch how strong your guide becomes in real time."
            if is_simple
            else "Click any nucleotide button below to cycle A → C → G → T in place (or edit the sequence directly) and watch Doench '16 efficiency, GC stability, and binding thermodynamics update instantaneously."
        )
        render_simple_guide(
            is_simple,
            "Sandbox Tip",
            "Letters 1–10 (left half) are flexible; letters 11–20 (purple Seed Core) control exact target locking.",
        )

        default_20 = normalize_guide_for_nuclease(raw_guide, nuclease_id)
        req_len = len(default_20)
        if "scratch_seq_buffer" not in st.session_state or len(st.session_state.scratch_seq_buffer) != req_len:
            st.session_state.scratch_seq_buffer = default_20
            st.session_state.scratchpad_text_input = default_20
        if "scratchpad_text_input" not in st.session_state:
            st.session_state.scratchpad_text_input = st.session_state.scratch_seq_buffer

        sc_col1, sc_col2, sc_col3 = st.columns([2.2, 0.9, 1.1])
        with sc_col1:
            scratch_seq = st.text_input(
                f"{req_len}-nt Scratchpad Spacer",
                max_chars=req_len,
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
                if len(scratch_seq) == req_len:
                    st.session_state.active_guide = scratch_seq
                    st.session_state.selected_disease_name = "Custom In-Silico Mutant"
                    st.session_state.trigger_scan = True
                    st.rerun()

        if len(scratch_seq) == req_len:
            nuc_info = get_supported_nucleases().get(nuclease_id, get_supported_nucleases()["sp_cas9"])
            s_start, s_end = nuc_info.seed_region_range
            st.markdown(f"##### 🧬 Click any base position to mutate (Seed Core: {s_start}–{s_end} · {nuc_info.name})")
            base_cols = st.columns(req_len)
            for idx, ch in enumerate(scratch_seq):
                pos = idx + 1
                is_seed = s_start <= pos <= s_end
                with base_cols[idx]:
                    st.button(
                        f"{ch}\n{pos}",
                        key=f"scratch_base_btn_{idx}",
                        help=f"Position {pos} ({'Seed Core' if is_seed else 'Distal'}): click to mutate {ch} → {_BASE_CYCLE.get(ch, 'A')}",
                        width="stretch",
                        on_click=_mutate_scratch_base,
                        args=(idx,),
                    )

            sc_eval = evaluate_on_target_efficiency(scratch_seq, raw_pam, nuclease_id=nuclease_id)
            sc_fold = predict_sgrna_folding(scratch_seq, nuclease_id=nuclease_id, suggest_rescues=False)
            sc_gc = calculate_gc_content(scratch_seq)
            sc_tm = estimate_melting_temp(scratch_seq)

            tiles_html = ""
            anchor_pos = 1 if nuc_info.pam_orientation == "5_PRIME" else req_len
            for idx, char in enumerate(scratch_seq):
                pos = idx + 1
                if pos == anchor_pos:
                    cls = "match-tile"
                elif pos in (1, 2) and char == "T":
                    cls = "mismatch-tile"
                elif s_start <= pos <= s_end:
                    cls = "seed-tile"
                else:
                    cls = "neutral-tile"
                tiles_html += f"<span class='base-tile {cls}'>{char}<sub>{pos}</sub></span>"
            pam_badge = f"<span class='base-tile pam-tile'>{raw_pam}<sub>PAM</sub></span>"
            tiles_html = f"{pam_badge} &nbsp; {tiles_html}" if nuc_info.pam_orientation == "5_PRIME" else f"{tiles_html} &nbsp; {pam_badge}"

            st.markdown(f"<div class='seq-card'>{tiles_html}</div>", unsafe_allow_html=True)
            st.caption(f"Indigo tiles ({s_start}–{s_end}): Intolerant Seed Core · Emerald #{anchor_pos}: PAM-proximal anchor · Purple: PAM lock")

            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.metric("🎯 Cutting Power" if is_simple else "🎯 On-Target Cleavage", f"{sc_eval.score}/100", delta=sc_eval.tier)
            with m2:
                st.metric("🧬 Letter Balance (GC)" if is_simple else "🧬 GC Content", f"{sc_gc}%", delta="Ideal 40–60%" if 40 <= sc_gc <= 60 else "Sub-optimal")
            with m3:
                st.metric("🌡️ Grip Temp" if is_simple else "🌡️ Duplex Tm", f"{sc_tm}°C", delta="Heat Stability" if is_simple else "Wallace Model")
            with m4:
                seed_gc = calculate_gc_content(scratch_seq[max(0, s_start - 1):s_end])
                st.metric("🔒 Core Grip Balance" if is_simple else "🔒 Seed GC Density", f"{seed_gc}%", delta="Lock Zone" if is_simple else "R-loop Anchor")
            with m5:
                st.metric(
                    "🧶 Shape Score" if is_simple else "🧶 RNA Fold Score",
                    f"{sc_fold.structural_integrity_score}/100",
                    delta=f"ΔG {sc_fold.spacer_self_delta_g:+.1f} | {sc_fold.seed_accessibility_pct}% open",
                )

            if sc_eval.bonuses:
                st.success("✅ " + " | ".join(sc_eval.bonuses))
            if sc_eval.penalties:
                st.warning("⚠️ " + " | ".join(sc_eval.penalties))
        else:
            st.info(f"Enter exactly {req_len} A/C/G/T nucleotides to activate live biophysical telemetry ({len(scratch_seq)}/{req_len} entered).")

    # ---------------- SUBTAB 3: HEAD-TO-HEAD DUEL ----------------
    with sub_duel:
        st.subheader("⚔️ Compare Two DNA Guides Side-by-Side" if is_simple else "⚔️ Head-to-Head Multi-Guide Duel")
        st.caption(
            "Paste two guide options below to quickly see which one cuts more cleanly:"
            if is_simple
            else "Compare two candidate sgRNAs side-by-side under the active nuclease model to select the optimal clinical lead:"
        )

        duel_len = len(normalize_guide_for_nuclease(raw_guide, nuclease_id))
        duel_col1, duel_col2 = st.columns(2)
        with duel_col1:
            guide_a = st.text_input(
                f"Candidate Guide A ({duel_len} nt)",
                value=normalize_guide_for_nuclease(raw_guide, nuclease_id),
                max_chars=duel_len,
                key="duel_guide_a",
            ).upper().strip()
        with duel_col2:
            guide_b = st.text_input(
                f"Candidate Guide B ({duel_len} nt)",
                value=normalize_guide_for_nuclease("CTAACAGTTGCTTTTATCAC", nuclease_id),
                max_chars=duel_len,
                key="duel_guide_b",
            ).upper().strip()

        if len(guide_a) == duel_len and len(guide_b) == duel_len:
            ot_a = evaluate_on_target_efficiency(guide_a, raw_pam, nuclease_id=nuclease_id)
            ot_b = evaluate_on_target_efficiency(guide_b, raw_pam, nuclease_id=nuclease_id)
            fold_a = predict_sgrna_folding(guide_a, nuclease_id=nuclease_id, suggest_rescues=False)
            fold_b = predict_sgrna_folding(guide_b, nuclease_id=nuclease_id, suggest_rescues=False)

            d_c1, d_c2 = st.columns(2)
            with d_c1:
                st.markdown(
                    f"""
                    <div class="glass-card" style="border-left: 4px solid var(--primary-indigo);">
                        <h4>🅰️ Guide A: <code>{guide_a}</code></h4>
                        <p>
                            <strong>On-Target Efficiency:</strong> {ot_a.score}/100 ({ot_a.tier}) ·
                            <strong>RNA Fold:</strong> {fold_a.structural_integrity_score}/100 ({fold_a.spacer_self_delta_g:+.1f} kcal/mol)<br/>
                            <strong>GC Content:</strong> <code>{ot_a.gc_content_pct}%</code> ·
                            <strong>Melting Temp:</strong> <code>{ot_a.melting_temp_c}°C</code> ·
                            <strong>Seed Access:</strong> <code>{fold_a.seed_accessibility_pct}%</code><br/>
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
                            <strong>On-Target Efficiency:</strong> {ot_b.score}/100 ({ot_b.tier}) ·
                            <strong>RNA Fold:</strong> {fold_b.structural_integrity_score}/100 ({fold_b.spacer_self_delta_g:+.1f} kcal/mol)<br/>
                            <strong>GC Content:</strong> <code>{ot_b.gc_content_pct}%</code> ·
                            <strong>Melting Temp:</strong> <code>{ot_b.melting_temp_c}°C</code> ·
                            <strong>Seed Access:</strong> <code>{fold_b.seed_accessibility_pct}%</code><br/>
                            <strong>Verdict:</strong> {ot_b.summary}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for p in ot_b.penalties:
                    st.caption(f"⚠️ {p}")

            duel_df = pd.DataFrame({
                "Metric": ["On-Target Efficiency", "RNA Fold Score", "Seed Accessibility", "GC Balance", "Hybridization Tm"],
                "Guide A": [ot_a.score, fold_a.structural_integrity_score, fold_a.seed_accessibility_pct, ot_a.gc_content_pct, ot_a.melting_temp_c],
                "Guide B": [ot_b.score, fold_b.structural_integrity_score, fold_b.seed_accessibility_pct, ot_b.gc_content_pct, ot_b.melting_temp_c],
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
            st.warning(f"Please ensure both Guide A and Guide B are exactly {duel_len} nucleotides.")

    # ---------------- SUBTAB 4: BATCH GUIDE SCREENER ----------------
    with sub_batch:
        st.subheader("🏆 Test Many Guides & Pick the Safest Winner" if is_simple else "🏆 Batch Multi-Guide Genome Screener & Pareto Ranker")
        st.caption(
            "Paste multiple guides below to test them all at once — GeneWeaver ranks the strongest & safest guide #1."
            if is_simple
            else "Screen multiple candidate sgRNAs simultaneously against the active genomic FASTA to rank Doench '16 on-target potency against whole-genome off-target specificity."
        )
        render_simple_guide(
            is_simple,
            "How to Read the Winner Chart",
            "On the scatter plot after clicking Screen, the ideal winning guide sits toward the <strong>Top-Right corner</strong> (both strong cutting AND very safe across the genome).",
        )

        m_cur = st.session_state.get("metrics") or {}
        active_fasta = fasta_path or m_cur.get("fasta_target_path", "")
        seed_guides = [normalize_guide_for_nuclease(raw_guide, nuclease_id)]
        try:
            rep_dossier = repair_and_optimize_guide(seed_guides[0], raw_pam, nuclease_id=nuclease_id)
            for cand in rep_dossier.repaired_candidates:
                if cand.guide_sequence not in seed_guides:
                    seed_guides.append(cand.guide_sequence)
        except Exception:
            pass
        for fallback_g in ("CTAACAGTTGCTTTTATCAC", "TCTTGTTTTCGCTGCAGAAA", "GGTGATTTTGGTCTAGCTAC"):
            norm_fb = normalize_guide_for_nuclease(fallback_g, nuclease_id)
            if len(seed_guides) < 5 and norm_fb not in seed_guides:
                seed_guides.append(norm_fb)

        if "batch_guides_text" not in st.session_state:
            st.session_state.batch_guides_text = "\n".join(seed_guides)

        b_c1, b_c2 = st.columns([2.5, 1])
        with b_c1:
            batch_input = st.text_area(
                "Candidate Guide Spacers (one per line)",
                height=140,
                key="batch_guides_text",
            )
        with b_c2:
            st.write("")
            if st.button("🔄 Reset to Lead Pool", width="stretch", key="reset_batch_pool_btn"):
                st.session_state.batch_guides_text = "\n".join(seed_guides)
                st.rerun()
            run_batch_btn = st.button(
                "🚀 Screen & Rank All Guides",
                type="primary",
                width="stretch",
                key="run_batch_screen_btn",
            )

        if run_batch_btn:
            guide_list = [ln.strip().upper() for ln in batch_input.splitlines() if ln.strip()]
            if not guide_list:
                st.warning("Enter at least one candidate guide spacer.")
            else:
                with st.spinner(f"Screening {len(guide_list)} candidate guide(s) across genome..."):
                    if active_fasta:
                        report = screen_guides_batch(
                            guides=guide_list,
                            fasta_path=active_fasta,
                            pam_motif=raw_pam,
                            max_mismatches=max_mismatches,
                            nuclease_id=nuclease_id,
                            include_bulges=include_bulges,
                            custom_annotation_index=st.session_state.get("custom_annotation_index"),
                            coord_offset=int(m_cur.get("coord_offset", 0)),
                        )
                    else:
                        fallback_seq = "".join(f"ACGT{g}AGGTTAC" for g in guide_list)
                        report = screen_guides_batch(
                            guides=guide_list,
                            sequence=fallback_seq,
                            pam_motif=raw_pam,
                            max_mismatches=max_mismatches,
                            nuclease_id=nuclease_id,
                            include_bulges=include_bulges,
                        )
                    st.session_state.batch_screen_report = report

        batch_rep = st.session_state.get("batch_screen_report")
        if batch_rep is not None:
            st.info(f"**Batch Summary:** {batch_rep.executive_summary}")
            if batch_rep.rejected_guides:
                st.warning(
                    "Skipped invalid guide(s): "
                    + "; ".join(f"`{k}` ({v})" for k, v in batch_rep.rejected_guides.items())
                )

            if batch_rep.results:
                top_g = batch_rep.top_lead
                if top_g:
                    tc1, tc2, tc3, tc4 = st.columns(4)
                    with tc1:
                        st.metric("🥇 Top Lead Guide", top_g.guide_seq[:10] + "…", delta=f"Rank #{top_g.rank}")
                    with tc2:
                        st.metric("Composite Lead Score", f"{top_g.composite_lead_score}/100", delta=top_g.clinical_verdict[:22])
                    with tc3:
                        st.metric("Genome Specificity", f"{top_g.genome_specificity_index}/100", delta=f"{top_g.high_risk_off_targets} High Risk")
                    with tc4:
                        st.metric("On-Target (Doench '16)", f"{top_g.on_target_score}/100", delta=top_g.on_target_tier)

                bdf = pd.DataFrame([
                    {
                        "Rank": r.rank,
                        "Guide_Seq": r.guide_seq,
                        "Composite_Score": r.composite_lead_score,
                        "Specificity_Index": r.genome_specificity_index,
                        "On_Target_Score": r.on_target_score,
                        "GC_Pct": r.gc_pct,
                        "Total_Off_Targets": r.total_off_targets,
                        "High_Risk_Off": r.high_risk_off_targets,
                        "Exonic_Off": r.exonic_off_targets,
                        "Clinical_Verdict": r.clinical_verdict,
                    }
                    for r in batch_rep.results
                ])

                fig_pareto = px.scatter(
                    bdf,
                    x="On_Target_Score",
                    y="Specificity_Index",
                    size="Composite_Score",
                    color="Clinical_Verdict",
                    hover_data=["Guide_Seq", "Total_Off_Targets", "High_Risk_Off", "Exonic_Off"],
                    text="Rank",
                    labels={
                        "On_Target_Score": "On-Target Cleavage Score (Doench '16)",
                        "Specificity_Index": "Genome Specificity Index (0–100)",
                    },
                    title="Efficacy vs. Whole-Genome Specificity Pareto Frontier",
                    template=pt["template"],
                    height=330,
                )
                fig_pareto.update_traces(textposition="top center")
                fig_pareto.update_layout(
                    paper_bgcolor=pt["paper_bgcolor"],
                    plot_bgcolor=pt["plot_bgcolor"],
                    font=dict(color=pt["font_color"]),
                    xaxis=dict(range=[0, 105], gridcolor=pt["grid_color"]),
                    yaxis=dict(range=[0, 105], gridcolor=pt["grid_color"]),
                )
                st.plotly_chart(fig_pareto, width="stretch")

                st.dataframe(bdf, width="stretch", hide_index=True)

                if top_g and st.button(
                    f"🚀 Adopt #1 Lead ({top_g.guide_seq}) & Rescan",
                    type="primary",
                    key="adopt_batch_top_lead_btn",
                ):
                    st.session_state.active_guide = top_g.guide_seq
                    st.session_state.active_pam = top_g.pam_motif
                    st.session_state.selected_disease_name = f"{st.session_state.selected_disease_name} (Batch Lead)"
                    st.session_state.trigger_scan = True
                    st.toast(f"Adopted batch lead {top_g.guide_seq}!", icon="🏆")
                    st.rerun()

    # ---------------- SUBTAB 5: WHOLE-GENE sgRNA TILER ----------------
    with sub_tiler:
        st.subheader(
            "🧬 Find the Best CRISPR Guides Across an Entire Gene"
            if is_simple
            else "🧬 Whole-Gene sgRNA Library Tiler (Efficacy × Frameshift KO × Golden-Gate QC)"
        )
        render_simple_guide(
            is_simple,
            "How Whole-Gene Guide Design Works",
            "Pick any disease gene below and GeneWeaver scans the whole sequence on both strands to find every safe landing spot for your molecular scissors.",
            bullets=[
                "<strong>Cutting Strength + Knockout Power:</strong> Combines how well the scissors cut with how likely the gene is permanently shut off.",
                "<strong>Lab Cloning Check:</strong> Automatically flags DNA patterns that break standard lab plasmid assembly (BsmBI / BsaI / poly-T).",
            ],
        )
        st.caption(
            "Tiles (+) and (-) strands across any clinical gene or pasted exon sequence, combining Doench '16 efficiency, "
            "NHEJ/MMEJ frameshift probability, Golden Gate restriction site QC (BsmBI/BsaI/TTTT), and local off-target specificity."
        )

        gene_choices = list(GENE_DATABASE.keys()) + ["Custom Pasted Exon DNA"]
        tc_1, tc_2, tc_3 = st.columns([1.4, 1.0, 1.0])
        with tc_1:
            sel_tile_gene = st.selectbox(
                "Target Gene or Custom DNA",
                options=gene_choices,
                index=0,
                key="tiler_gene_select",
            )
        with tc_2:
            clean_only = st.toggle(
                "🧪 Golden-Gate Clean Only (No BsmBI/BsaI/TTTT)",
                value=False,
                key="tiler_clean_only_toggle",
            )
        with tc_3:
            max_tile_cands = st.slider("Max Ranked Guides", min_value=5, max_value=50, value=20, key="tiler_max_cands")

        if sel_tile_gene != "Custom Pasted Exon DNA":
            g_entry = GENE_DATABASE[sel_tile_gene]
            tile_seq_default = g_entry.target_exon_sequence
            tile_label = f"{g_entry.gene_symbol} ({g_entry.chromosome})"
            st.caption(f"**{g_entry.disease_indication}** · {g_entry.therapeutic_phase} · Exon slice: `{len(tile_seq_default)} bp`")
        else:
            tile_seq_default = st.text_area(
                "Paste Target Exon / Gene DNA Sequence (>= 24 nt)",
                value=GENE_DATABASE["HBB"].target_exon_sequence,
                height=100,
                key="tiler_custom_seq_area",
            )
            tile_label = "Custom Exon Sequence"

        if st.button("🧬 Tile & Rank All Guides Across Sequence", type="primary", key="run_gene_tiler_btn"):
            try:
                tile_rep = tile_sequence_sgrnas(
                    sequence=tile_seq_default,
                    target_name=tile_label,
                    nuclease_id=nuclease_id,
                    pam_motif=raw_pam,
                    max_candidates=max_tile_cands,
                    require_cloning_clean=clean_only,
                    check_local_specificity=True,
                )
                st.session_state.last_gene_tiling_report = tile_rep
            except ValueError as exc:
                st.error(f"Tiling error: {exc}")

        tile_rep = st.session_state.get("last_gene_tiling_report")
        if tile_rep is not None:
            st.info(f"**Tiling Summary:** {tile_rep.executive_summary}")
            if tile_rep.candidates:
                lead_t = tile_rep.top_lead
                tm1, tm2, tm3, tm4 = st.columns(4)
                with tm1:
                    st.metric("PAM Sites Scanned", f"{tile_rep.total_pams_found}", delta=f"{len(tile_rep.candidates)} Ranked")
                with tm2:
                    st.metric("Golden-Gate Clean", f"{tile_rep.cloning_clean_count}/{len(tile_rep.candidates)}", delta="No BsmBI/BsaI/TTTT")
                with tm3:
                    st.metric("Top Therapeutic Score", f"{lead_t.therapeutic_score}/100" if lead_t else "N/A", delta=f"Doench: {lead_t.on_target_score}%" if lead_t else "")
                with tm4:
                    st.metric("Top Frameshift KO", f"{lead_t.frameshift_pct:.1f}%" if lead_t else "N/A", delta=f"Strand {lead_t.strand}" if lead_t else "")

                tdf = pd.DataFrame([
                    {
                        "Rank": c.rank,
                        "Guide_Seq": c.guide_seq,
                        "PAM": c.pam,
                        "Strand": c.strand,
                        "Cut_Pos": c.cut_pos,
                        "CDS_Pct": c.cds_position_pct,
                        "Therapeutic_Score": c.therapeutic_score,
                        "On_Target": c.on_target_score,
                        "Frameshift_KO_Pct": c.frameshift_pct,
                        "Local_Off_Targets": c.local_off_targets,
                        "Cloning_Clean": "✅ Clean" if c.cloning_compatible else "⚠️ Hazard",
                    }
                    for c in tile_rep.candidates
                ])

                fig_tile = px.scatter(
                    tdf,
                    x="Cut_Pos",
                    y="Therapeutic_Score",
                    size="Frameshift_KO_Pct",
                    color="Strand",
                    symbol="Cloning_Clean",
                    color_discrete_map={"(+)": "#4F46E5", "(-)": "#0D9488"},
                    hover_data=["Guide_Seq", "PAM", "On_Target", "Frameshift_KO_Pct", "CDS_Pct", "Local_Off_Targets"],
                    labels={
                        "Cut_Pos": "Cleavage Coordinate Along Target Sequence (bp)",
                        "Therapeutic_Score": "Composite Therapeutic Score (0–100)",
                    },
                    title=f"Whole-Gene sgRNA Tiling Landscape — {tile_rep.target_name}",
                    template=pt["template"],
                    height=330,
                )
                fig_tile.update_layout(
                    paper_bgcolor=pt["paper_bgcolor"],
                    plot_bgcolor=pt["plot_bgcolor"],
                    font=dict(color=pt["font_color"]),
                    xaxis=dict(gridcolor=pt["grid_color"]),
                    yaxis=dict(range=[0, 105], gridcolor=pt["grid_color"]),
                )
                st.plotly_chart(fig_tile, width="stretch")
                st.dataframe(tdf, width="stretch", hide_index=True)

                act1, act2 = st.columns(2)
                with act1:
                    if lead_t and st.button(
                        f"🎯 Adopt #1 Tiled Lead ({lead_t.guide_seq}) & Scan",
                        type="primary",
                        width="stretch",
                        key="adopt_tiled_lead_btn",
                    ):
                        st.session_state.active_guide = lead_t.guide_seq
                        st.session_state.active_pam = tile_rep.pam_motif
                        st.session_state.selected_disease_name = f"{tile_rep.target_name} (Tiled Lead)"
                        st.session_state.trigger_scan = True
                        st.toast(f"Adopted tiled lead {lead_t.guide_seq}!", icon="🧬")
                        st.rerun()
                with act2:
                    if st.button("🏆 Send Top 5 to Batch Screener", width="stretch", key="send_tiled_to_batch_btn"):
                        st.session_state.batch_guides_text = "\n".join(c.guide_seq for c in tile_rep.candidates[:5])
                        st.toast("Top 5 tiled guides loaded into Batch Guide Screener!", icon="🏆")
