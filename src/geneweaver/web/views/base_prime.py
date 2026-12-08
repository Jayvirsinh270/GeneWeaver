"""
Workspace 4: Base Editing (CBE / ABE) & Prime Editing (pegRNA) Studio.
"""

import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.base_editor import (
    get_supported_base_editors,
    simulate_base_editing,
    design_pegrna,
)
from geneweaver.web.styles import get_plotly_theme, render_simple_guide


def render_base_prime_workspace(raw_guide: str, is_light: bool = True, is_simple: bool = False) -> None:
    """Renders Workspace 4: Precision Base Editing and Prime Editing pegRNA Architect."""
    pt = get_plotly_theme(is_light)
    sub_base, sub_prime = st.tabs([
        "🎯 Single-Letter DNA Pencil (Base Edit)" if is_simple else "🎯 Base Editing Window & Bystander Simulator",
        "🧬 Search-and-Replace DNA Editor (Prime)" if is_simple else "🧬 Prime Editing pegRNA Architect",
    ])

    # ---------------- SUBTAB 1: BASE EDITING ----------------
    with sub_base:
        st.subheader(
            "🎯 Swap One DNA Letter Gently (Without Cutting DNA in Half)"
            if is_simple
            else "🎯 Precision Base Editing (CBE & ABE) & Bystander Mutation Simulator"
        )
        st.caption(
            "Base Editors work like a pencil and eraser on a single letter (C→T or A→G) with zero full DNA breaks. "
            "Check below whether nearby letters inside the active window might accidentally swap too ('Bystanders')."
            if is_simple
            else "Model Cytosine (C·G → T·A) and Adenine (A·T → G·C) deamination windows without double-stranded breaks. Detects accidental bystander mutations within the protospacer activity window."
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

        be_col1, be_col2, be_col3 = st.columns([1, 2, 1])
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
                value=raw_guide[:20],
                max_chars=20,
                key="be_proto_input",
            ).upper().strip()

        with be_col3:
            target_pos = st.number_input(
                "Target Base Position (1–20)",
                min_value=1,
                max_value=20,
                value=5,
                key="be_target_pos_input",
            )

        if len(be_proto) == 20:
            be_res = simulate_base_editing(be_proto, target_pos, sel_editor)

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
                if pos == target_pos:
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
                f"Editor Architecture: *{ed_obj.nickase_architecture}*"
            )
            st.markdown(f"**Biophysical Verdict:** {be_res.biophysical_verdict}")
            st.info(f"💡 **Clinical Guidance:** {be_res.remediation_guidance}")

            # Position-by-position deamination activity profile chart (positions 1-20)
            bystander_map = {b.position: b.predicted_edit_rate_pct for b in be_res.bystanders_found}
            pos_x = [f"{i + 1}:{c}" for i, c in enumerate(be_proto)]
            pos_y = []
            bar_colors = []
            for idx_p, ch_p in enumerate(be_proto):
                p_num = idx_p + 1
                if p_num == target_pos:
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
                height=310,
                margin=dict(l=40, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_be, width="stretch")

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
            else "🧬 Prime Editing (pegRNA) Architect (Search-and-Replace Genome Editing)"
        )
        st.caption(
            "Like 'Find & Replace' in a document: nicks one DNA strand gently and writes your chosen DNA letters using an attached template."
            if is_simple
            else "Automate the design of prime editing guide RNAs (pegRNAs). Generates Reverse Transcription Template (RTT) and Primer Binding Site (PBS) without double-stranded DNA breaks or viral donor templates."
        )
        render_simple_guide(
            is_simple,
            "What Do PBS and RTT Mean?",
            "Prime Editing adds a mini-tail to the guide RNA so it can directly type the new DNA spelling.",
            bullets=[
                "<strong>PBS (Anchor Tail):</strong> Locks onto the DNA strand (aim for 30–38°C temperature).",
                "<strong>RTT (Replacement Template):</strong> Contains the exact new letters to write into the genome.",
            ],
        )

        pe_col1, pe_col2, pe_col3 = st.columns([1, 1, 1])
        with pe_col1:
            pe_edit_type = st.selectbox(
                "Intended Mutation Type",
                ["SUBSTITUTION", "INSERTION", "DELETION"],
                key="pe_edit_type_choice",
            )
        with pe_col2:
            pe_offset = st.slider(
                "Nick-to-Edit Distance (bp)",
                min_value=1,
                max_value=20,
                value=4,
                help="Distance downstream of the Cas9 nick site (between positions 17 and 18).",
            )
        with pe_col3:
            pe_pbs_len = st.slider(
                "PBS Length (nt)",
                min_value=10,
                max_value=16,
                value=13,
                help="Optimal PBS length is typically 12–14 nt for melting temperatures between 30°C and 38°C.",
            )

        pe_col4, pe_col5 = st.columns([2, 1])
        with pe_col4:
            pe_seq_in = st.text_input(
                "Desired Synthesized Sequence (to write into DNA)",
                value="T",
                max_chars=25,
                key="pe_desired_seq",
            ).upper().strip()
        with pe_col5:
            pe_proto = st.text_input(
                "Spacer Sequence (20 nt)",
                value=raw_guide[:20],
                max_chars=20,
                key="pe_spacer_seq",
            ).upper().strip()

        if len(pe_proto) == 20 and len(pe_seq_in) > 0:
            pe_design = design_pegrna(
                target_guide=pe_proto,
                edit_type=pe_edit_type,
                edit_offset_from_nick=pe_offset,
                desired_sequence=pe_seq_in,
                pbs_length=pe_pbs_len,
            )

            m_pe1, m_pe2, m_pe3, m_pe4 = st.columns(4)
            with m_pe1:
                tm_color = "normal" if 30 <= pe_design.pbs_tm_celsius <= 38 else "inverse"
                st.metric("PBS Melting Temp (Tm)", f"{pe_design.pbs_tm_celsius}°C", delta="Ideal 30–38°C", delta_color=tm_color)
            with m_pe2:
                st.metric("PBS Length & GC", f"{pe_design.pbs_length_nt} nt", delta=f"{pe_design.pbs_gc_pct}% GC")
            with m_pe3:
                st.metric("RTT Length", f"{pe_design.rtt_length_nt} nt", delta=f"+{pe_design.nick_to_edit_distance_bp} bp offset")
            with m_pe4:
                feas_col = "normal" if pe_design.feasibility_score >= 80 else ("off" if pe_design.feasibility_score >= 60 else "inverse")
                st.metric("Feasibility Rating", f"{pe_design.feasibility_score}/100", delta=pe_design.feasibility_tier, delta_color=feas_col)

            st.markdown("#### 🔬 Synthesized pegRNA Subcomponents")
            c_r1, c_r2 = st.columns(2)
            with c_r1:
                st.markdown("**Primer Binding Site (PBS, 3' terminus):**")
                st.code(pe_design.pbs_seq, language="text")
            with c_r2:
                st.markdown("**Reverse Transcription Template (RTT):**")
                st.code(pe_design.rtt_seq, language="text")

            st.markdown(f"**Complete Full-Length pegRNA Sequence ({len(pe_design.composite_pegrna_seq)} nt):**")
            st.code(pe_design.composite_pegrna_seq, language="text")

            for rec in pe_design.recommendations:
                st.caption(f"💡 {rec}")
        else:
            st.info("Enter a 20-nt spacer and desired edit sequence to synthesize the pegRNA.")
