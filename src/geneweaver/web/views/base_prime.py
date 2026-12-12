"""
Workspace 4: Base Editing (CBE / ABE + Recommender) & Prime Editing (pegRNA / epegRNA / PE3) Studio.
"""

import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.base_editor import (
    EPEG_MOTIFS,
    PE_SYSTEMS,
    design_pegrna,
    get_supported_base_editors,
    recommend_best_base_editor,
    simulate_base_editing,
)
from geneweaver.biology.presets import estimate_melting_temp
from geneweaver.parser.bit_encoder import get_reverse_complement
from geneweaver.web.styles import get_plotly_theme, render_banner, render_simple_guide


def render_base_prime_workspace(raw_guide: str, is_light: bool = True, is_simple: bool = False) -> None:
    """Renders Workspace 4: Precision Base Editing and Prime Editing pegRNA Architect."""
    pt = get_plotly_theme(is_light)
    sub_base, sub_prime = st.tabs([
        "🎯 Single-Letter DNA Pencil (Base Edit)" if is_simple else "🎯 Base Editing Window & Editor Recommender",
        "🧬 Search-and-Replace DNA Editor (Prime)" if is_simple else "🧬 Prime Editing pegRNA / epegRNA & PE3 Architect",
    ])

    # ---------------- SUBTAB 1: BASE EDITING ----------------
    with sub_base:
        st.subheader(
            "🎯 Swap One DNA Letter Gently (Without Cutting DNA in Half)"
            if is_simple
            else "🎯 Precision Base Editing (CBE & ABE), Bystander Simulator & Enzyme Recommender"
        )
        st.caption(
            "Base Editors work like a pencil and eraser on a single letter (C→T or A→G) with zero full DNA breaks. "
            "Check below whether nearby letters inside the active window might accidentally swap too ('Bystanders')."
            if is_simple
            else "Model Cytosine (C·G → T·A) and Adenine (A·T → G·C) deamination windows without double-stranded breaks. Includes narrow-window YE1-BE4max, ABE8e-V106W, codon translation impact, and automated enzyme recommendation."
        )
        render_simple_guide(
            is_simple,
            "What is a Bystander Mutation?",
            "Imagine erasing one typo with a slightly wide eraser: if two identical letters sit side-by-side inside the purple zone, both may change.",
            bullets=[
                "<strong>Emerald (TARGET):</strong> The letter you want to change.",
                "<strong>Red (BYSTAND):</strong> Nearby neighbor letter that might change unintentionally (0 bystanders is cleanest!).",
            ],
        )

        be_col1, be_col2, be_col3, be_col4 = st.columns([1.2, 1.8, 0.8, 1.0])
        base_editors = get_supported_base_editors()
        with be_col1:
            sel_editor = st.selectbox(
                "Base Editor System",
                options=list(base_editors.keys()),
                format_func=lambda k: base_editors[k].name,
                key="be_editor_choice",
            )
        ed_obj = base_editors[sel_editor]

        with be_col2:
            be_proto = st.text_input(
                "Protospacer Sequence (20 nt)",
                value=raw_guide[:20].ljust(20, "A"),
                max_chars=20,
                key="be_proto_input",
            ).upper().strip()

        with be_col3:
            target_pos = st.number_input(
                "Target Pos (1–20)",
                min_value=1,
                max_value=20,
                value=5,
                key="be_target_pos_input",
            )
        with be_col4:
            be_frame = st.selectbox(
                "Reading Frame",
                options=[None, 0, 1, 2],
                format_func=lambda f: "Non-Coding" if f is None else f"Frame +{f}",
                key="be_reading_frame_sel",
            )

        if len(be_proto) == 20:
            be_res = simulate_base_editing(be_proto, int(target_pos), sel_editor, reading_frame_offset=be_frame)
            be_rec = recommend_best_base_editor(be_proto, int(target_pos), reading_frame_offset=be_frame)

            m_be1, m_be2, m_be3, m_be4 = st.columns(4)
            with m_be1:
                st.metric(
                    "Chance Target Letter Changes" if is_simple else "Primary Edit Conversion",
                    f"{be_res.predicted_on_target_efficiency_pct}%",
                    delta=f"{be_res.target_base} → {be_res.converted_base}",
                )
            with m_be2:
                p_delta = (
                    "Very Clean" if (is_simple and be_res.product_purity_score_pct >= 85)
                    else ("High Purity" if be_res.product_purity_score_pct >= 85 else ("Moderate" if be_res.product_purity_score_pct >= 50 else "Mixed Edits"))
                )
                st.metric("Clean Edit Purity" if is_simple else "Product Purity Score", f"{be_res.product_purity_score_pct}%", delta=p_delta)
            with m_be3:
                b_color = "normal" if be_res.bystander_count == 0 else ("off" if be_res.bystander_count == 1 else "inverse")
                st.metric("Unintended Neighbor Swaps" if is_simple else "Bystander Mutations", f"{be_res.bystander_count}", delta=be_res.bystander_risk_tier, delta_color=b_color)
            with m_be4:
                st.metric(
                    "Pencil Active Zone" if is_simple else "Editing Activity Window",
                    f"Letters {be_res.window_range[0]}–{be_res.window_range[1]}" if is_simple else f"nt {be_res.window_range[0]}–{be_res.window_range[1]}",
                    delta="Inside Zone" if (is_simple and be_res.is_target_in_window) else ("In Window" if be_res.is_target_in_window else "Outside Zone"),
                )

            tiles_be = ""
            w_start, w_end = be_res.window_range
            bystander_positions = [b.position for b in be_res.bystanders_found]

            for idx, char in enumerate(be_proto):
                pos = idx + 1
                in_w = w_start <= pos <= w_end
                if pos == int(target_pos):
                    cls = "target-edit-tile"
                    lbl = "TARGET"
                elif pos in bystander_positions:
                    cls = "bystander-tile"
                    lbl = "BYSTAND"
                elif in_w:
                    cls = "window-tile"
                    lbl = "WIN"
                else:
                    cls = "neutral-tile"
                    lbl = str(pos)

                tiles_be += f"<span class='base-tile {cls}'>{char}<sub>{lbl}</sub></span>"

            st.markdown(f"<div class='seq-card'>{tiles_be}</div>", unsafe_allow_html=True)
            st.caption(
                "Emerald: Intended deamination target · Rose: Unintended bystander mutation · "
                "Dashed Indigo: Deamination catalytic window"
            )

            st.markdown(
                f"**Clean Edited Sequence:** `5'-{be_res.edited_protospacer}-3'` · "
                f"Architecture: *{ed_obj.nickase_architecture}* · RNA Off-Target Risk: `{ed_obj.rna_off_target_tier}`"
            )
            st.markdown(f"**Biophysical Verdict:** {be_res.biophysical_verdict}")
            st.info(f"💡 **Clinical Guidance:** {be_res.remediation_guidance}")

            if be_res.codon_impacts:
                st.markdown("##### 🧬 Reading-Frame Protein Translation Impact")
                ci_df = pd.DataFrame([
                    {
                        "Allele": ci.allele_label,
                        "Codon #": ci.codon_index,
                        "WT -> Edited": f"{ci.wt_codon} -> {ci.edited_codon}",
                        "Amino Acid": f"{ci.wt_aa} -> {ci.edited_aa}",
                        "Consequence": ci.consequence,
                    }
                    for ci in be_res.codon_impacts
                ])
                st.dataframe(ci_df, width="stretch", hide_index=True)

            # Position-by-position deamination activity profile chart (positions 1-20)
            bystander_map = {b.position: b.predicted_edit_rate_pct for b in be_res.bystanders_found}
            pos_x = [f"{i + 1}:{c}" for i, c in enumerate(be_proto)]
            pos_y = []
            bar_colors = []
            for idx_p, ch_p in enumerate(be_proto):
                p_num = idx_p + 1
                if p_num == int(target_pos):
                    pos_y.append(be_res.predicted_on_target_efficiency_pct)
                    bar_colors.append("#059669")
                elif p_num in bystander_map:
                    pos_y.append(bystander_map[p_num])
                    bar_colors.append("#E11D48")
                elif w_start <= p_num <= w_end:
                    pos_y.append(4.0 if ch_p == ed_obj.target_base else 1.5)
                    bar_colors.append("#4F46E5")
                else:
                    pos_y.append(0.5)
                    bar_colors.append("#94A3B8")

            fig_be = go.Figure(
                go.Bar(
                    x=pos_x,
                    y=pos_y,
                    marker_color=bar_colors,
                    text=[f"{v:.0f}%" if v >= 10 else "" for v in pos_y],
                    textposition="outside",
                    hovertemplate="Position %{x}<br>Predicted Deamination: %{y:.1f}%<extra></extra>",
                )
            )
            fig_be.add_vrect(
                x0=w_start - 1.5,
                x1=w_end - 0.5,
                fillcolor="rgba(79, 70, 229, 0.10)",
                line_width=1,
                line_dash="dash",
                line_color="#4F46E5",
                annotation_text=f"Activity Window (nt {w_start}–{w_end})",
                annotation_position="top left",
                annotation_font_color="#4F46E5" if is_light else "#A5B4FC",
            )
            fig_be.update_layout(
                title=f"{ed_obj.name} Deamination Activity Profile (Target vs. Bystanders)",
                xaxis_title="Protospacer Position (5' → 3')",
                yaxis_title="Predicted Conversion (%)",
                yaxis=dict(range=[0, 108], gridcolor=pt["grid_color"]),
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                font=dict(color=pt["font_color"]),
                height=300,
                margin=dict(l=40, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_be, width="stretch")

            # Automated Base Editor Recommender & Comparison Matrix
            st.markdown("##### 🏆 Automated Base Editor Recommender & Window Benchmark")
            render_banner(
                variant="success" if be_rec.best_editor_id else "warn",
                title=f"Optimal Enzyme Match ({be_rec.required_modality})",
                body_html=html.escape(be_rec.summary),
            )
            if be_rec.comparisons:
                cmp_df = pd.DataFrame([
                    {
                        "Rank": c.rank,
                        "Enzyme": c.editor_name,
                        "Window": f"nt {c.window_range[0]}–{c.window_range[1]}",
                        "On-Target %": c.on_target_efficiency_pct,
                        "Purity %": c.product_purity_pct,
                        "Bystanders": c.bystander_count,
                        "Composite": c.composite_rank_score,
                        "Status": c.verdict_tag,
                    }
                    for c in be_rec.comparisons
                ])
                fig_be_cmp = go.Figure(data=[
                    go.Bar(name="On-Target %", x=cmp_df["Enzyme"], y=cmp_df["On-Target %"], marker_color="#4F46E5"),
                    go.Bar(name="Product Purity %", x=cmp_df["Enzyme"], y=cmp_df["Purity %"], marker_color="#0D9488"),
                ])
                fig_be_cmp.update_layout(
                    barmode="group",
                    title="Cross-Editor Efficiency vs. Purity Comparison",
                    template=pt["template"],
                    paper_bgcolor=pt["paper_bgcolor"],
                    plot_bgcolor=pt["plot_bgcolor"],
                    font=dict(color=pt["font_color"]),
                    yaxis=dict(range=[0, 108], gridcolor=pt["grid_color"]),
                    height=270,
                    margin=dict(l=40, r=20, t=45, b=35),
                )
                st.plotly_chart(fig_be_cmp, width="stretch")
                st.dataframe(cmp_df, width="stretch", hide_index=True)

            if be_res.all_possible_alleles:
                with st.expander("🧬 **Predicted Allelic Breakdown (Combinatorial Bystander Outcomes)**", expanded=False):
                    for a_idx, al in enumerate(be_res.all_possible_alleles):
                        st.code(f"Allele #{a_idx+1}: {al}")
        else:
            st.warning("Enter a 20-nucleotide protospacer sequence to simulate base editing.")

    # ---------------- SUBTAB 2: PRIME EDITING ----------------
    with sub_prime:
        st.subheader(
            "🧬 Search-and-Replace DNA Writer (Prime Editing pegRNA)"
            if is_simple
            else "🧬 Prime Editing (pegRNA / epegRNA & PE3/PE5) Architect"
        )
        st.caption(
            "Like 'Find & Replace' in a document: nicks one DNA strand gently and writes your chosen DNA letters using an attached template."
            if is_simple
            else "Design PE2/PE3/PE3b/PE4max/PE5max pegRNAs and 3'-stabilized epegRNAs (evopreQ1 / tmpknot). Computes RTT/PBS thermodynamics, detects poly-C/TTTT hazards, and discovers downstream PE3 nicking sgRNAs."
        )
        render_simple_guide(
            is_simple,
            "What Do PBS, RTT, and epegRNA Mean?",
            "Prime Editing adds a mini-tail to the guide RNA so it can directly type the new DNA spelling without breaking both strands.",
            bullets=[
                "<strong>PBS (Anchor Tail):</strong> Locks onto the DNA strand (aim for 30–38°C temperature).",
                "<strong>RTT (Replacement Template):</strong> Contains the exact new letters to write into the genome.",
                "<strong>epegRNA Cap (evopreQ1):</strong> A protective knot on the tail that keeps cellular enzymes from chewing up your guide.",
            ],
        )

        pe_col1, pe_col2, pe_col3, pe_col4 = st.columns([1, 1, 1.2, 1.2])
        with pe_col1:
            pe_edit_type = st.selectbox(
                "Intended Mutation Type",
                ["SUBSTITUTION", "INSERTION", "DELETION"],
                key="pe_edit_type_choice",
            )
        with pe_col2:
            pe_offset = st.slider(
                "Nick-to-Edit (bp)",
                min_value=1,
                max_value=20,
                value=4,
                help="Distance downstream of the Cas9 nick site (between positions 17 and 18).",
                key="pe_offset_slider",
            )
        with pe_col3:
            pe_system = st.selectbox(
                "Prime Editing System",
                options=list(PE_SYSTEMS.keys()),
                format_func=lambda k: str(PE_SYSTEMS[k]["label"]),
                key="pe_system_select",
            )
        with pe_col4:
            epeg_motif = st.selectbox(
                "3' epegRNA Stability Motif",
                options=list(EPEG_MOTIFS.keys()),
                format_func=lambda k: str(EPEG_MOTIFS[k]["label"]),
                key="pe_epeg_motif_select",
            )

        pe_col5, pe_col6, pe_col7 = st.columns([1.5, 1.5, 1])
        with pe_col5:
            pe_seq_in = st.text_input(
                "Desired Sequence (or deleted bases for DELETION)",
                value="T",
                max_chars=25,
                key="pe_desired_seq",
            ).upper().strip()
        with pe_col6:
            pe_proto = st.text_input(
                "Spacer Sequence (20 nt)",
                value=raw_guide[:20].ljust(20, "A"),
                max_chars=20,
                key="pe_spacer_seq",
            ).upper().strip()
        with pe_col7:
            pe_pbs_len = st.slider(
                "PBS Length (nt)",
                min_value=10,
                max_value=16,
                value=13,
                help="Optimal PBS length is typically 12–14 nt for melting temperatures between 30°C and 38°C.",
                key="pe_pbs_len_slider",
            )

        pe_downstream = st.text_input(
            "Downstream Genomic Flanking Context (for RTT homology & PE3 ngRNA search)",
            value="GACGTACTGACGTACGTACTGGATCGATCGACTAGCTAGCATGCCATGGCTAGCTAGCATCGATCGTAGCATCGATCGACTAGCTAG",
            key="pe_downstream_dna_input",
        ).upper().strip()

        if len(pe_proto) == 20 and len(pe_seq_in) > 0:
            pe_design = design_pegrna(
                target_guide=pe_proto,
                edit_type=pe_edit_type,
                edit_offset_from_nick=pe_offset,
                desired_sequence=pe_seq_in,
                flanking_downstream_dna=pe_downstream,
                pbs_length=pe_pbs_len,
                pe_system=pe_system,
                epeg_motif=epeg_motif,
            )

            m_pe1, m_pe2, m_pe3, m_pe4 = st.columns(4)
            with m_pe1:
                tm_color = "normal" if 30 <= pe_design.pbs_tm_celsius <= 38 else "inverse"
                st.metric("PBS Melting Temp (Tm)", f"{pe_design.pbs_tm_celsius}°C", delta="Ideal 30–38°C", delta_color=tm_color)
            with m_pe2:
                st.metric("PBS Length & GC", f"{pe_design.pbs_length_nt} nt", delta=f"{pe_design.pbs_gc_pct}% GC")
            with m_pe3:
                st.metric("RTT Length & GC", f"{pe_design.rtt_length_nt} nt", delta=f"{pe_design.rtt_gc_pct}% GC")
            with m_pe4:
                feas_col = "normal" if pe_design.feasibility_score >= 80 else ("off" if pe_design.feasibility_score >= 60 else "inverse")
                st.metric("Feasibility Rating", f"{pe_design.feasibility_score}/100", delta=f"{pe_design.pe_system} · {pe_design.feasibility_tier}", delta_color=feas_col)

            motif_seg_html = ""
            if pe_design.epeg_motif != "NONE":
                motif_seg_html = (
                    f"<div class='hdr-seg pe-motif'>"
                    f"<span class='hdr-seg-title'>🛡️ 3' {html.escape(pe_design.epeg_motif)} ({len(pe_design.epeg_linker_seq) + len(pe_design.epeg_motif_seq)} nt)</span>"
                    f"{html.escape(pe_design.epeg_linker_seq)}+{html.escape(pe_design.epeg_motif_seq[:18])}…"
                    f"</div>"
                )
            st.markdown(
                f"""
                <div class="pe-blueprint">
                    <div class="hdr-seg pe-spacer">
                        <span class="hdr-seg-title">🎯 Spacer ({len(pe_design.spacer_seq_20nt)} nt)</span>
                        {html.escape(pe_design.spacer_seq_20nt)}
                    </div>
                    <div class="hdr-seg pe-scaffold">
                        <span class="hdr-seg-title">🧬 Scaffold ({len(pe_design.scaffold_seq)} nt)</span>
                        {html.escape(pe_design.scaffold_seq[:22])}…
                    </div>
                    <div class="hdr-seg pe-rtt">
                        <span class="hdr-seg-title">✏️ RTT ({pe_design.rtt_length_nt} nt)</span>
                        {html.escape(pe_design.rtt_seq)}
                    </div>
                    <div class="hdr-seg pe-pbs">
                        <span class="hdr-seg-title">⚓ PBS ({pe_design.pbs_length_nt} nt · {pe_design.pbs_tm_celsius}°C)</span>
                        {html.escape(pe_design.pbs_seq)}
                    </div>
                    {motif_seg_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # PBS Length Sweep Chart (9 to 17 nt Tm vs Optimal 30-38 C Zone)
            pbs_lens = list(range(9, 18))
            pbs_tms = []
            for p_l in pbs_lens:
                sub_cand = pe_proto[max(0, 17 - p_l):17]
                pbs_tms.append(estimate_melting_temp(get_reverse_complement(sub_cand)))

            fig_pbs = go.Figure()
            fig_pbs.add_hrect(
                y0=30, y1=38,
                fillcolor="rgba(5, 150, 105, 0.12)",
                line_width=1,
                line_dash="dash",
                line_color="#059669",
                annotation_text="Optimal PBS Tm (30–38°C)",
                annotation_position="top left",
            )
            fig_pbs.add_trace(go.Scatter(x=pbs_lens, y=pbs_tms, mode="lines+markers", name="PBS Tm (°C)", line=dict(color="#4F46E5", width=3)))
            fig_pbs.add_trace(go.Scatter(
                x=[pe_design.pbs_length_nt],
                y=[pe_design.pbs_tm_celsius],
                mode="markers+text",
                name="Selected PBS",
                text=[f"{pe_design.pbs_length_nt} nt ({pe_design.pbs_tm_celsius}°C)"],
                textposition="top center",
                marker=dict(size=13, color="#059669", symbol="diamond", line=dict(color="#FFFFFF", width=2)),
            ))
            fig_pbs.update_layout(
                title="PBS Length Calibration Curve (Flap Hybridization Tm)",
                xaxis_title="PBS Length (nt)",
                yaxis_title="Estimated Melting Temp (°C)",
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                font=dict(color=pt["font_color"]),
                xaxis=dict(dtick=1, gridcolor=pt["grid_color"]),
                yaxis=dict(gridcolor=pt["grid_color"]),
                height=265,
                margin=dict(l=40, r=20, t=45, b=35),
            )
            st.plotly_chart(fig_pbs, width="stretch")

            st.markdown("#### 🔬 Synthesized pegRNA Subcomponents")
            c_r1, c_r2 = st.columns(2)
            with c_r1:
                st.markdown("**Primer Binding Site (PBS, 3' terminus):**")
                st.code(pe_design.pbs_seq, language="text")
            with c_r2:
                st.markdown("**Reverse Transcription Template (RTT):**")
                st.code(pe_design.rtt_seq, language="text")

            st.markdown(f"**Complete Full-Length {pe_design.pe_system} Sequence ({len(pe_design.composite_pegrna_seq)} nt):**")
            st.code(pe_design.composite_pegrna_seq, language="text")

            if pe_design.nicking_sgrnas:
                st.markdown(f"##### ✂️ Recommended {pe_design.pe_system} Secondary Nicking sgRNAs (ngRNA)")
                ng_df = pd.DataFrame([
                    {
                        "Spacer (5'->3')": n.spacer_seq,
                        "PAM": n.pam,
                        "Strand": n.strand,
                        "Nick Offset": f"+{n.nick_offset_from_primary_bp} bp",
                        "Strategy": n.strategy_tag,
                        "GC %": n.gc_pct,
                        "QC Note": n.quality_note,
                    }
                    for n in pe_design.nicking_sgrnas
                ])
                st.dataframe(ng_df, width="stretch", hide_index=True)

            for w in pe_design.warnings:
                st.warning(f"⚠️ {w}")
            for rec in pe_design.recommendations:
                st.caption(f"💡 {rec}")
        else:
            st.info("Enter a 20-nt spacer and desired edit sequence to synthesize the pegRNA.")
