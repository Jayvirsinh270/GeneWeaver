"""
Workspace 4: Base Editing (CBE / ABE) & Prime Editing (pegRNA) Studio.
"""

import streamlit as st

from geneweaver.biology.base_editor import (
    get_supported_base_editors,
    simulate_base_editing,
    design_pegrna,
)


def render_base_prime_workspace(raw_guide: str) -> None:
    """Renders Workspace 4: Precision Base Editing and Prime Editing pegRNA Architect."""
    sub_base, sub_prime = st.tabs([
        "🎯 Base Editing Window & Bystander Simulator",
        "🧬 Prime Editing pegRNA Architect",
    ])

    # ---------------- SUBTAB 1: BASE EDITING ----------------
    with sub_base:
        st.subheader("🎯 Precision Base Editing (CBE & ABE) & Bystander Mutation Simulator")
        st.caption(
            "Model Cytosine (C·G → T·A) and Adenine (A·T → G·C) deamination windows without double-stranded breaks. "
            "Detects accidental bystander mutations within the protospacer activity window."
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
                    "Primary Edit Conversion",
                    f"{be_res.predicted_on_target_efficiency_pct}%",
                    delta=f"{be_res.target_base} → {be_res.converted_base}",
                )
            with m_be2:
                p_delta = (
                    "High Purity"
                    if be_res.product_purity_score_pct >= 85
                    else ("Moderate" if be_res.product_purity_score_pct >= 50 else "Heterogeneous")
                )
                st.metric("Product Purity Score", f"{be_res.product_purity_score_pct}%", delta=p_delta)
            with m_be3:
                b_color = "normal" if be_res.bystander_count == 0 else ("off" if be_res.bystander_count == 1 else "inverse")
                st.metric("Bystander Mutations", f"{be_res.bystander_count}", delta=be_res.bystander_risk_tier, delta_color=b_color)
            with m_be4:
                st.metric(
                    "Editing Activity Window",
                    f"nt {be_res.window_range[0]}–{be_res.window_range[1]}",
                    delta="In Window" if be_res.is_target_in_window else "Outside Window",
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

            if be_res.all_possible_alleles:
                with st.expander("🧬 **Predicted Allelic Breakdown (Combinatorial Bystander Outcomes)**", expanded=False):
                    for a_idx, al in enumerate(be_res.all_possible_alleles):
                        st.code(f"Allele #{a_idx+1}: {al}")
        else:
            st.warning("Enter a 20-nucleotide protospacer sequence to simulate base editing.")

    # ---------------- SUBTAB 2: PRIME EDITING ----------------
    with sub_prime:
        st.subheader("🧬 Prime Editing (pegRNA) Architect (Search-and-Replace Genome Editing)")
        st.caption(
            "Automate the design of prime editing guide RNAs (pegRNAs). Generates Reverse Transcription Template (RTT) "
            "and Primer Binding Site (PBS) without double-stranded DNA breaks or viral donor templates."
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
