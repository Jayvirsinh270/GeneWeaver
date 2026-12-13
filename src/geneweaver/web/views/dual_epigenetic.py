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
from geneweaver.biology.multiplex import (
    MultiplexTargetInput,
    analyze_multiplex_panel,
    get_multiplex_clinical_cocktails,
)
from geneweaver.biology.nucleases import get_supported_nucleases, normalize_guide_for_nuclease
from geneweaver.web.gel_visualizer import build_virtual_gel_plot
from geneweaver.web.styles import get_plotly_theme, render_banner, render_simple_guide


def render_dual_epigenetic_workspace(is_light: bool, is_simple: bool = False) -> None:
    """Renders Workspace 5: Dual-Guide Excision, Epigenetic Modulation & Multiplex Translocation Audit."""
    theme_mode = "light" if is_light else "dark"
    pt = get_plotly_theme(is_light)

    sub_dual, sub_epi, sub_mux = st.tabs([
        "✂️ Cut Out a DNA Stretch & Virtual Gel" if is_simple else "✂️ Dual-Guide Excision & Virtual Gel",
        "🎛️ Turn Genes Up or Down (No Cuts)" if is_simple else "🎛️ Epigenetic CRISPRa / CRISPRi Modulation",
        "🧬 Multi-Gene Mix Safety Check" if is_simple else "🧬 Multiplex & Translocation Audit",
    ])

    # ---------------- SUBTAB 1: DUAL-GUIDE EXCISION ----------------
    with sub_dual:
        st.subheader(
            "✂️ Snip Out a Faulty DNA Section (Two-Guide Deletion)"
            if is_simple
            else "✂️ Dual-Guide Genomic Excision & Paired Nickase (D10A) Architect"
        )
        st.caption(
            "Uses two CRISPR guides at once to remove a broken gene segment (for example, exon skipping in Duchenne muscular dystrophy), then simulates the lab gel test."
            if is_simple
            else "Simulate coordinated dual-guide excision for exon skipping (e.g. DMD Exon 51), oncogene deletion, or viral provirus removal. Evaluates deletion vs inversion kinetics, paired D10A nickase offsets, and renders a virtual agarose gel."
        )
        render_simple_guide(
            is_simple,
            "How to Read the Virtual Gel",
            "Think of the agarose gel as a size sorting ladder: smaller pieces of DNA travel farther down toward the bottom.",
            bullets=[
                "<strong>Top Band (Untreated):</strong> Full-length original DNA before cutting.",
                "<strong>Lower Band (Edited):</strong> Shorter DNA piece — proves the faulty chunk was successfully removed!",
            ],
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

        active_nuc_id = st.session_state.get("active_nuclease", "sp_cas9")
        nucs_map = get_supported_nucleases()
        active_nuc = nucs_map.get(active_nuc_id, nucs_map["sp_cas9"])
        req_len = active_nuc.guide_length_nt

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.markdown("#### 🅰️ 5' Upstream Guide A")
            dg_a = st.text_input(
                f"Guide A Spacer ({req_len} nt)",
                value=normalize_guide_for_nuclease(st.session_state.dual_g_a, active_nuc_id),
                max_chars=req_len,
                key="dg_input_a",
            ).upper().strip()
            c_pos_a = st.number_input("Cut Position A (bp)", min_value=1, value=int(st.session_state.dual_cut_a), key="dg_pos_a")
            st_a = st.selectbox("Guide A Strand", ["(+)", "(-)"], index=0 if st.session_state.dual_strand_a == "(+)" else 1, key="dg_strand_a")

        with g_col2:
            st.markdown("#### 🅱️ 3' Downstream Guide B")
            dg_b = st.text_input(
                f"Guide B Spacer ({req_len} nt)",
                value=normalize_guide_for_nuclease(st.session_state.dual_g_b, active_nuc_id),
                max_chars=req_len,
                key="dg_input_b",
            ).upper().strip()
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

        if len(dg_a) == req_len and len(dg_b) == req_len:
            exc_res = simulate_dual_guide_excision(
                guide_a_seq=dg_a[:20],
                guide_b_seq=dg_b[:20],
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
            st.warning(f"Please ensure both Guide A and Guide B spacers are exactly {req_len} nucleotides ({active_nuc.name}).")

    # ---------------- SUBTAB 2: EPIGENETIC MODULATION ----------------
    with sub_epi:
        st.subheader(
            "🎛️ Gene Volume Knob: Turn Genes ON or OFF Without Cutting DNA"
            if is_simple
            else "🎛️ Epigenetic Transcriptional Modulation Studio (CRISPRa & CRISPRi)"
        )
        st.caption(
            "Uses deactivated Cas9 (cannot cut DNA!) carrying a molecular 'booster' (CRISPRa) or 'dimmer' (CRISPRi) right next to a gene's start switch (TSS)."
            if is_simple
            else "Precision gene activation (dCas9-VPR, SunTag, SAM) or epigenetic silencing (dCas9-KRAB, KRAB-MeCP2) without double-stranded DNA breaks. Models promoter distance attenuation relative to the Transcription Start Site (TSS)."
        )
        render_simple_guide(
            is_simple,
            "Booster vs. Dimmer (Reversible Control)",
            "Because DNA is never cut here, it is much gentler on cells — placement near the gene's 'ON switch' (0 bp TSS) controls how strong the effect is.",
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
            epi_guide = st.text_input(
                f"Candidate Spacer ({req_len} nt)",
                value=normalize_guide_for_nuclease(active_epi["guide_seq"], active_nuc_id),
                max_chars=req_len,
                key="epi_guide_in",
            ).upper().strip()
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

        if len(epi_guide) == req_len:
            epi_res = simulate_epigenetic_modulation(
                gene_symbol=epi_gene,
                guide_seq=epi_guide[:20],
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

    # ---------------- SUBTAB 3: MULTIPLEX & TRANSLOCATION AUDIT ----------------
    with sub_mux:
        st.subheader(
            "🧬 Multi-Gene Mix Safety Check (Translocation Risk)"
            if is_simple
            else "🧬 Multiplex Guide Compatibility & Translocation Risk Analyzer"
        )
        st.caption(
            "When editing multiple genes in the same cell (e.g., CAR-T cancer therapy), simultaneous cuts can accidentally swap chromosome arms. Check if your guide mix is safe below!"
            if is_simple
            else "Evaluate simultaneous multi-locus editing cocktails (e.g. Allogeneic CAR-T TRAC + B2M + PDCD1) for reciprocal chromosomal translocations, steric Cas9 collisions, spacer heterodimers, and AAV cargo capacity."
        )
        render_simple_guide(
            is_simple,
            "What is a Chromosomal Translocation?",
            "If two chromosomes are broken at the same moment, the cell's repair crew can glue Piece A onto Chromosome B by mistake.",
            bullets=[
                "<strong>Green matrix cells (Low score):</strong> Safe combination.",
                "<strong>Red matrix cells (High score):</strong> High chromosome-swap danger — try turning on the <strong>DSB-Free Mode</strong> switch to avoid breaks!",
            ],
        )

        cocktails = get_multiplex_clinical_cocktails()
        if "mux_cocktail_key" not in st.session_state:
            st.session_state.mux_cocktail_key = "cart_triple_ko"

        ck_cols = st.columns(3)
        ck_buttons = [
            (0, "🛡️ CAR-T Triple KO (TRAC+B2M+PDCD1)", "cart_triple_ko"),
            (1, "🩸 Dual HbF (BCL11A+HBG1)", "hbf_dual_reactivation"),
            (2, "⚠️ Cis Steric Audit (HBB Exon 1)", "cis_steric_hbb"),
        ]
        for c_idx, c_lbl, c_key in ck_buttons:
            if ck_cols[c_idx].button(c_lbl, width="stretch", key=f"btn_mux_{c_key}"):
                st.session_state.mux_cocktail_key = c_key
                sel_c = cocktails[c_key]
                st.session_state.mux_targets_text = "\n".join(
                    f"{t['label']},{t['guide_seq']},{t['chromosome']},{t['cut_pos']},{t['pam_motif']}"
                    for t in sel_c["targets"]
                )
                st.rerun()

        active_ck = cocktails[st.session_state.mux_cocktail_key]
        if "mux_targets_text" not in st.session_state:
            st.session_state.mux_targets_text = "\n".join(
                f"{t['label']},{t['guide_seq']},{t['chromosome']},{t['cut_pos']},{t['pam_motif']}"
                for t in active_ck["targets"]
            )

        st.info(f"**Active Clinical Regimen:** {active_ck['title']} — *{active_ck['clinical_context']}*")

        nuc_dict = get_supported_nucleases()
        nuc_keys = list(nuc_dict.keys())
        mx_c1, mx_c2 = st.columns([2.2, 1])
        with mx_c1:
            mux_csv = st.text_area(
                "Cocktail Targets (Label, Guide, Chromosome, Cut_Position, PAM — one per line)",
                height=120,
                key="mux_targets_text",
            )
        with mx_c2:
            dflt_nuc = active_ck.get("nuclease_id", "sp_cas9")
            mux_nuc = st.selectbox(
                "Multiplex Endonuclease",
                options=nuc_keys,
                index=nuc_keys.index(dflt_nuc) if dflt_nuc in nuc_keys else 0,
                format_func=lambda k: nuc_dict[k].name,
                key="mux_nuc_select",
            )
            mux_dsb_free = st.toggle(
                "🛡️ DSB-Free Mode (Base/Prime/Nickase)",
                value=False,
                help="Models translocation suppression when avoiding double-stranded breaks.",
                key="mux_dsb_free_toggle",
            )

        parsed_targets = []
        parse_errors = []
        for idx_line, raw_line in enumerate(mux_csv.splitlines()):
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                parse_errors.append(f"Line {idx_line + 1}: expected `Label, GuideSeq, Chrom, Pos, PAM`")
                continue
            lbl = parts[0]
            g_seq = parts[1].upper()
            chrom = parts[2] if len(parts) >= 3 and parts[2] else "chr1"
            try:
                c_pos = int(parts[3]) if len(parts) >= 4 and parts[3] else 1_000_000
            except ValueError:
                c_pos = 1_000_000
            pam = parts[4] if len(parts) >= 5 and parts[4] else nuc_dict[mux_nuc].canonical_pam
            parsed_targets.append(MultiplexTargetInput(label=lbl, guide_seq=g_seq, chromosome=chrom, cut_pos=c_pos, pam_motif=pam))

        for err in parse_errors:
            st.warning(err)

        if len(parsed_targets) >= 2:
            try:
                mux_rep = analyze_multiplex_panel(
                    targets=parsed_targets,
                    nuclease_id=mux_nuc,
                    is_dsb_nuclease=not mux_dsb_free,
                )
                st.session_state.last_multiplex_report = mux_rep

                mm1, mm2, mm3, mm4 = st.columns(4)
                with mm1:
                    st.metric(
                        "Cocktail Safety Score",
                        f"{mux_rep.overall_safety_score}/100",
                        delta=mux_rep.overall_risk_tier,
                        delta_color="normal" if mux_rep.overall_safety_score >= 70 else "inverse",
                    )
                with mm2:
                    st.metric(
                        "Translocation Hazard",
                        f"{mux_rep.translocation_risk_index}/100",
                        delta="DSB Mode" if mux_rep.is_dsb_nuclease else "DSB-Free Mode",
                        delta_color="inverse" if mux_rep.translocation_risk_index >= 60 else "normal",
                    )
                with mm3:
                    st.metric(
                        "Thermodynamic Tm Spread",
                        f"{mux_rep.tm_spread_c}°C",
                        delta=f"Mean GC: {mux_rep.gc_mean_pct}%",
                    )
                with mm4:
                    st.metric(
                        "All-In-One Cargo Size",
                        f"{mux_rep.estimated_payload_kb} kb",
                        delta="Single AAV OK" if mux_rep.aav_packaging_feasible else ">4.7 kb (LNP/RNP)",
                        delta_color="normal" if mux_rep.aav_packaging_feasible else "off",
                    )

                banner_var = "success" if mux_rep.translocation_risk_index < 30 else ("warn" if mux_rep.translocation_risk_index < 60 else "danger")
                render_banner(
                    banner_var,
                    f"Multiplex Audit Verdict: {mux_rep.overall_risk_tier}",
                    "<br>".join(f"• {rec}" for rec in mux_rep.mitigation_recommendations),
                )

                fig_heat = go.Figure(
                    data=go.Heatmap(
                        z=mux_rep.pairwise_matrix,
                        x=mux_rep.pairwise_labels,
                        y=mux_rep.pairwise_labels,
                        colorscale=[[0.0, "#059669"], [0.45, "#F59E0B"], [1.0, "#E11D48"]],
                        zmin=0,
                        zmax=100,
                        text=[[f"{val:.0f}" for val in row] for row in mux_rep.pairwise_matrix],
                        texttemplate="%{text}",
                        hovertemplate="%{y} × %{x}<br>Pairwise Hazard: %{z:.1f}/100<extra></extra>",
                    )
                )
                fig_heat.update_layout(
                    title="Pairwise Translocation, Steric & Heterodimer Hazard Matrix (0–100)",
                    template=pt["template"],
                    paper_bgcolor=pt["paper_bgcolor"],
                    plot_bgcolor=pt["plot_bgcolor"],
                    font=dict(color=pt["font_color"]),
                    height=340,
                    margin=dict(l=40, r=20, t=50, b=40),
                )
                st.plotly_chart(fig_heat, width="stretch")

                pair_df = pd.DataFrame([
                    {
                        "Pair": pr.pair_label,
                        "Interaction_Type": pr.interaction_type,
                        "Hazard_Score": pr.translocation_risk_score,
                        "Risk_Tier": pr.risk_tier,
                        "Dimer_Overlap_bp": pr.dimer_complementarity_bp,
                        "Cis_Distance_bp": pr.steric_distance_bp if pr.steric_distance_bp is not None else "Inter-Chrom",
                        "Rationale": pr.rationale,
                    }
                    for pr in mux_rep.pairwise_risks
                ])
                st.dataframe(pair_df, width="stretch", hide_index=True)
            except ValueError as exc:
                st.error(f"Multiplex validation error: {exc}")
        else:
            st.info("Provide at least 2 valid target lines to compute multiplex compatibility.")
