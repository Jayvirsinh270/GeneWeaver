"""
Workspace 5: Dual-Guide Genomic Excision (Virtual Gel) & Epigenetic CRISPRa/CRISPRi Studio.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.dual_guide import (
    simulate_dual_guide_excision,
    design_excision_junction_primers,
    CLINICAL_EXCISION_PRESETS,
)
from geneweaver.biology.epigenetic import (
    ModulationModality,
    EFFECTOR_PROFILES,
    simulate_epigenetic_modulation,
    generate_promoter_window_profile,
    get_clinical_epigenetic_presets,
)
from geneweaver.web.gel_visualizer import build_virtual_gel_plot
from geneweaver.web.styles import get_plotly_theme, render_banner


def render_dual_epigenetic_workspace(is_light: bool) -> None:
    """Renders Workspace 5: Dual-Guide Excision & Epigenetic Transcriptional Modulation."""
    theme_mode = "light" if is_light else "dark"
    pt = get_plotly_theme(is_light)

    sub_dual, sub_epi = st.tabs([
        "✂️ Dual-Guide Excision & Virtual Gel",
        "🎛️ Epigenetic CRISPRa / CRISPRi Modulation",
    ])

    # ---------------- SUBTAB 1: DUAL-GUIDE EXCISION ----------------
    with sub_dual:
        st.subheader("✂️ Dual-Guide Genomic Excision & Paired Nickase (D10A) Architect")
        st.caption(
            "Simulate coordinated dual-guide excision for exon skipping (e.g. DMD Exon 51), oncogene deletion, "
            "or viral provirus removal. Evaluates deletion vs inversion kinetics, paired D10A nickase offsets, and renders a virtual agarose gel."
        )

        st.markdown("##### 🧬 Load Clinical Excision Benchmark")
        exc_presets = CLINICAL_EXCISION_PRESETS
        p_cols = st.columns(3)

        if "dual_g_a" not in st.session_state:
            dflt = exc_presets["dmd_exon_51_skipping"]
            st.session_state.dual_g_a = dflt["guide_a"]
            st.session_state.dual_g_b = dflt["guide_b"]
            st.session_state.dual_cut_a = dflt["cut_a"]
            st.session_state.dual_cut_b = dflt["cut_b"]
            st.session_state.dual_label = dflt["title"]
            st.session_state.dual_strand_a = dflt["strand_a"]
            st.session_state.dual_strand_b = dflt["strand_b"]

        preset_buttons = [
            (0, "🧬 DMD Exon 51 Skipping", "dmd_exon_51_skipping", "btn_dmd_excision"),
            (1, "🎗️ EGFR Exon 19 Deletion", "egfr_exon_19_deletion", "btn_egfr_excision"),
            (2, "🛡️ HIV-1 LTR Excision", "hiv1_proviral_ltr_excision", "btn_hiv_excision"),
        ]
        for col_idx, btn_label, p_key, wid_key in preset_buttons:
            if p_cols[col_idx].button(btn_label, width="stretch", key=wid_key):
                p = exc_presets[p_key]
                st.session_state.dual_g_a = p["guide_a"]
                st.session_state.dual_g_b = p["guide_b"]
                st.session_state.dual_cut_a = p["cut_a"]
                st.session_state.dual_cut_b = p["cut_b"]
                st.session_state.dual_label = p["title"]
                st.session_state.dual_strand_a = p["strand_a"]
                st.session_state.dual_strand_b = p["strand_b"]
                st.rerun()

        st.caption(f"Active Model: **{st.session_state.dual_label}**")
        st.markdown("---")

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.markdown("#### 🅰️ 5' Upstream Guide A")
            dg_a = st.text_input("Guide A Spacer (20 nt)", value=st.session_state.dual_g_a, max_chars=20, key="dg_input_a").upper().strip()
            c_pos_a = st.number_input("Cut Position A (bp)", min_value=1, value=int(st.session_state.dual_cut_a), key="dg_pos_a")
            st_a = st.selectbox("Guide A Strand", ["(+)", "(-)"], index=0 if st.session_state.dual_strand_a == "(+)" else 1, key="dg_strand_a")

        with g_col2:
            st.markdown("#### 🅱️ 3' Downstream Guide B")
            dg_b = st.text_input("Guide B Spacer (20 nt)", value=st.session_state.dual_g_b, max_chars=20, key="dg_input_b").upper().strip()
            c_pos_b = st.number_input("Cut Position B (bp)", min_value=1, value=int(st.session_state.dual_cut_b), key="dg_pos_b")
            st_b = st.selectbox("Guide B Strand", ["(+)", "(-)"], index=1 if st.session_state.dual_strand_b == "(-)" else 0, key="dg_strand_b")

        mode_col1, _ = st.columns([1, 1])
        with mode_col1:
            nuc_mode = st.radio(
                "Cleavage Endonuclease Mode",
                ["Standard Dual Cas9 (Simultaneous DSBs)", "Paired Cas9 D10A Nickases (Single-Strand Nicks)"],
                index=0,
                key="dg_nuc_mode",
            )
            is_nick = "Nickase" in nuc_mode

        if len(dg_a) == 20 and len(dg_b) == 20:
            exc_res = simulate_dual_guide_excision(
                guide_a_seq=dg_a,
                guide_b_seq=dg_b,
                cut_pos_a=int(c_pos_a),
                cut_pos_b=int(c_pos_b),
                is_nickase_mode=is_nick,
                strand_a=st_a,
                strand_b=st_b,
            )

            m_ex1, m_ex2, m_ex3, m_ex4 = st.columns(4)
            with m_ex1:
                st.metric("Target Deletion Span", f"{exc_res.deletion_span_bp:,} bp", delta="Excision Gap")
            with m_ex2:
                st.metric("Predicted Deletion Rate", f"{exc_res.predicted_deletion_efficiency_pct}%", delta="Target Excision")
            with m_ex3:
                st.metric("Inversion Artifact Rate", f"{exc_res.predicted_inversion_rate_pct}%", delta="Inverted Fragment", delta_color="inverse")
            with m_ex4:
                pot_delta = "High Potency" if exc_res.composite_cutting_potency >= 60 else "Moderate"
                st.metric("Composite Cut Potency", f"{exc_res.composite_cutting_potency}/100", delta=pot_delta)

            st.markdown("---")
            st.markdown("#### 🧪 Virtual Agarose Gel Electrophoresis")
            st.caption("Predicted electrophoretic migration comparison between Untreated Control (Wildtype) and Dual-Guide Edited Amplicons:")
            gel_fig = build_virtual_gel_plot(exc_res.virtual_gel_lanes, height=450, theme=theme_mode)
            st.plotly_chart(gel_fig, width="stretch")

            st.markdown("#### 🔬 Deletion Junction & PCR Screening Primers")
            st.markdown(f"**Recombined Deletion Junction:** `{exc_res.deletion_junction_sequence}`")
            st.caption(exc_res.clinical_recommendation)

            j_primers = design_excision_junction_primers(
                chrom="Target Chromosome",
                cut_pos_a=int(c_pos_a),
                cut_pos_b=int(c_pos_b),
            )
            jp_c1, jp_c2 = st.columns(2)
            with jp_c1:
                st.markdown("**Forward Screening Primer (5' → 3'):**")
                st.code(j_primers["forward_primer_5to3"], language="text")
                st.caption(f"Tm: `{j_primers['forward_tm']}°C` · GC: `{j_primers['forward_gc']}%`")
            with jp_c2:
                st.markdown("**Reverse Screening Primer (5' → 3'):**")
                st.code(j_primers["reverse_primer_5to3"], language="text")
                st.caption(f"Tm: `{j_primers['reverse_tm']}°C` · GC: `{j_primers['reverse_gc']}%`")

            for w in exc_res.biophysical_warnings:
                st.warning(f"⚠️ {w}")
        else:
            st.warning("Please ensure both Guide A and Guide B spacers are exactly 20 nucleotides.")

    # ---------------- SUBTAB 2: EPIGENETIC MODULATION ----------------
    with sub_epi:
        st.subheader("🎛️ Epigenetic Transcriptional Modulation Studio (CRISPRa & CRISPRi)")
        st.caption(
            "Precision gene activation (dCas9-VPR, SunTag, SAM) or epigenetic silencing (dCas9-KRAB, KRAB-MeCP2) "
            "without double-stranded DNA breaks. Models promoter distance attenuation relative to the Transcription Start Site (TSS)."
        )

        st.markdown("##### 📌 Clinical Benchmarks (Epigenetic Activation & Silencing)")
        epi_presets = get_clinical_epigenetic_presets()
        ep_cols = st.columns(4)

        if "epigenetic_preset" not in st.session_state:
            st.session_state.epigenetic_preset = "HBG1_Activation_SickleCell"

        preset_items = list(epi_presets.items())
        labels = [
            "🩸 HBG1 Reactivation (Sickle Cell)",
            "🔬 MYC Oncogene Silencing",
            "🛡️ FOXP3 Treg Activation",
            "🛑 KRAS Driver Repression",
        ]

        for p_idx, (p_key, _) in enumerate(preset_items):
            with ep_cols[p_idx]:
                if st.button(labels[p_idx], width="stretch", key=f"btn_epi_{p_key}"):
                    st.session_state.epigenetic_preset = p_key
                    st.rerun()

        active_epi = epi_presets[st.session_state.epigenetic_preset]
        st.markdown(
            f"""
            <div class="glass-card" style="padding: 14px 18px;">
                <span class="gene-badge badge-safe">{active_epi['modality']} Mode</span> &nbsp;
                <strong>{active_epi['name']}</strong> —
                <span style="color: var(--text-secondary); font-size: 0.9rem;">{active_epi['clinical_mechanism']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ep_c1, ep_c2, ep_c3, ep_c4 = st.columns(4)
        with ep_c1:
            epi_gene = st.text_input("Target Gene Symbol", value=active_epi["gene"], max_chars=12, key="epi_gene_in").upper().strip()
        with ep_c2:
            epi_guide = st.text_input("Candidate Spacer (20 nt)", value=active_epi["guide_seq"], max_chars=20, key="epi_guide_in").upper().strip()
        with ep_c3:
            effector_options = list(EFFECTOR_PROFILES.keys())
            eff_idx = effector_options.index(active_epi["effector"]) if active_epi["effector"] in effector_options else 0
            selected_eff = st.selectbox(
                "Effector Fusion Construct",
                effector_options,
                index=eff_idx,
                format_func=lambda k: f"{EFFECTOR_PROFILES[k].name} ({EFFECTOR_PROFILES[k].modality.value})",
                key="epi_eff_select",
            )
        with ep_c4:
            dist_tss = st.number_input(
                "Distance to TSS (bp)",
                value=int(active_epi["distance_to_tss_bp"]),
                min_value=-1000,
                max_value=1000,
                step=5,
                help="Negative values = Upstream Promoter (CRISPRa). Positive values = Downstream Exon 1 / Gene Body (CRISPRi).",
                key="epi_dist_input",
            )

        if len(epi_guide) == 20:
            epi_res = simulate_epigenetic_modulation(
                gene_symbol=epi_gene,
                guide_seq=epi_guide,
                distance_to_tss_bp=int(dist_tss),
                effector_key=selected_eff,
                guide_efficiency_score=88.0,
            )

            em1, em2, em3, em4 = st.columns(4)
            with em1:
                delta_str = "Induction" if epi_res.modality == ModulationModality.ACTIVATION else "Repression"
                st.metric("Predicted Fold Change", f"{epi_res.predicted_fold_change}x", delta=delta_str)
            with em2:
                st.metric("log2 Fold Change", f"{epi_res.log2_fold_change:+0.2f}", delta=f"{epi_res.percent_modulation:+0.1f}%")
            with em3:
                st.metric("Residual Expression", f"{epi_res.retained_expression_pct}%", delta="Relative to WT")
            with em4:
                st.metric("Window Factor", f"{int(epi_res.window_attenuation_factor*100)}%", delta="Spatial Alignment")

            if epi_res.is_in_optimal_window:
                render_banner("success", "✅ Optimal Epigenetic Window Clearance", epi_res.clinical_recommendation)
            else:
                render_banner(
                    "warn",
                    "⚠️ Sub-Optimal Distance from TSS",
                    f"Guide at {dist_tss} bp is outside the canonical optimal window. "
                    f"Spatial attenuation factor is {int(epi_res.window_attenuation_factor*100)}%.",
                )

            st.markdown("#### 📈 Promoter Distance Attenuation Landscape (-600 bp to +500 bp from TSS)")
            curve_data = generate_promoter_window_profile(
                gene_symbol=epi_gene,
                effector_key=selected_eff,
                step_bp=20,
            )
            cdf = pd.DataFrame(curve_data)

            fig_epi = go.Figure()
            cur_eff = EFFECTOR_PROFILES[selected_eff]

            fig_epi.add_vrect(
                x0=cur_eff.optimal_window_start_bp,
                x1=cur_eff.optimal_window_end_bp,
                fillcolor="rgba(79, 70, 229, 0.12)",
                layer="below",
                line_width=1,
                line_color="rgba(79, 70, 229, 0.45)",
                annotation_text="Optimal Activity Window",
                annotation_position="top left",
                annotation_font_color="#4F46E5" if is_light else "#A5B4FC",
            )

            fig_epi.add_vline(
                x=0,
                line_width=2,
                line_dash="dash",
                line_color="#E11D48",
                annotation_text="TSS (0 bp)",
                annotation_position="bottom right",
                annotation_font_color="#E11D48" if is_light else "#FDA4AF",
            )

            fig_epi.add_trace(go.Scatter(
                x=cdf["distance_from_tss_bp"],
                y=cdf["predicted_fold_change"],
                mode="lines",
                name="Promoter Response Curve",
                line=dict(color="#4F46E5", width=3),
                hovertemplate="TSS Distance: %{x} bp<br>Fold Change: %{y}x<extra></extra>",
            ))

            fig_epi.add_trace(go.Scatter(
                x=[epi_res.distance_to_tss_bp],
                y=[epi_res.predicted_fold_change],
                mode="markers+text",
                name="Selected sgRNA Position",
                text=[f"Current Guide ({epi_res.distance_to_tss_bp} bp)"],
                textposition="top center",
                textfont=dict(color=pt["font_color"], size=12),
                marker=dict(size=14, color="#059669", symbol="diamond", line=dict(color="#FFFFFF", width=2)),
            ))

            fig_epi.update_layout(
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                font=dict(color=pt["font_color"]),
                height=340,
                margin=dict(l=40, r=40, t=30, b=40),
                xaxis=dict(title="Distance from Transcription Start Site (TSS) [bp]", gridcolor=pt["grid_color"]),
                yaxis=dict(title="Predicted Fold Change (vs. WT)", gridcolor=pt["grid_color"]),
            )
            st.plotly_chart(fig_epi, width="stretch")

            st.markdown("#### 🧬 Delivery Feasibility & Mechanistic Insights")
            d_c1, d_c2 = st.columns(2)
            with d_c1:
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <h5 style="color: var(--primary-indigo-fg); margin: 0 0 8px 0;">📦 In-Vivo Delivery Compatibility</h5>
                        <p style="margin: 0 0 6px 0;"><strong>Construct Size:</strong> <code>{cur_eff.delivery_size_kb} kb</code></p>
                        <p style="margin: 0 0 6px 0;"><strong>Packaging Assessment:</strong> {epi_res.delivery_feasibility}</p>
                        <p style="margin: 0; color: var(--text-muted); font-size: 0.86rem;">
                            Standard AAV limits single-vector packaging to 4.7 kb. Larger effectors (SunTag, VPR, SAM) require dual-vector trans-splicing or mRNA LNPs.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with d_c2:
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <h5 style="color: var(--accent-teal); margin: 0 0 8px 0;">🔬 Chromatin Architecture &amp; Epigenetic Marks</h5>
                        <p style="margin: 0 0 6px 0;"><strong>Recruited Mark:</strong> <code>{cur_eff.epigenetic_mark}</code></p>
                        <p style="margin: 0 0 6px 0;"><strong>Off-Target Risk:</strong> {epi_res.off_target_epigenetic_risk}</p>
                        <p style="margin: 0; color: var(--text-muted); font-size: 0.86rem;">
                            {cur_eff.description}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            for note in epi_res.biophysical_notes:
                st.caption(f"💡 {note}")
        else:
            st.warning("Enter a 20-nucleotide guide spacer sequence to model epigenetic modulation.")
