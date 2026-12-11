"""
Workspace 6: Post-Cut NHEJ/MMEJ DNA Repair Predictor & Wet-Lab Amplicon FASTQ Validator.
"""

import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.hdr_designer import (
    HDR_DONOR_FORMATS,
    design_hdr_donor,
    get_clinical_hdr_benchmarks,
)
from geneweaver.biology.indel_predictor import (
    resolve_locus_repair_context,
    predict_repair_outcomes,
)
from geneweaver.biology.fastq_analyzer import (
    parse_fastq_records,
    analyze_amplicon_reads,
    generate_demo_fastq_text,
)
from geneweaver.web.styles import get_plotly_theme, render_banner, render_simple_guide


def _resolve_active_target_context(raw_guide: str, raw_pam: str, curr_nuc, fasta_path: str, flank_bp: int = 32):
    """Builds repair context DNA from active scan hit #1 (if scanned) or sidebar guide/nuclease."""
    df_hits = st.session_state.get("df_hits")
    m_cur = st.session_state.get("metrics") or {}
    chrom_name = ""
    cut_pos = None
    locus_seq = ""
    coord_offset = int(m_cur.get("coord_offset", 0)) if m_cur else 0

    if st.session_state.get("scan_completed") and df_hits is not None and len(df_hits) > 0:
        row0 = df_hits.iloc[0]
        chrom_name = str(row0.get("Chromosome", ""))
        cut_pos = int(row0.get("Position", 0))
        locus_seq = str(row0.get("Sequence", ""))
        fasta_eff = str(m_cur.get("fasta_target_path", fasta_path or ""))
    else:
        fasta_eff = fasta_path or ""

    return resolve_locus_repair_context(
        guide_seq=raw_guide,
        pam_seq=raw_pam,
        cut_geometry=getattr(curr_nuc, "cut_geometry", "BLUNT"),
        pam_orientation=getattr(curr_nuc, "pam_orientation", "3_PRIME"),
        fasta_path=fasta_eff,
        chrom_name=chrom_name,
        cut_pos=cut_pos,
        locus_seq=locus_seq,
        coord_offset=coord_offset,
        flank_bp=flank_bp,
    )


def render_repair_lab_workspace(
    is_simple: bool,
    is_light: bool,
    raw_guide: str,
    raw_pam: str,
    curr_nuc,
    fasta_path: str = "",
) -> None:
    """Renders Workspace: Post-Cut NHEJ/MMEJ Indel Predictor & Wet-Lab Amplicon FASTQ Validator."""
    pt = get_plotly_theme(is_light)

    default_ctx, default_cut, default_src = _resolve_active_target_context(raw_guide, raw_pam, curr_nuc, fasta_path)
    ctx_sig = (raw_guide, raw_pam, getattr(curr_nuc, "id", "sp_cas9"), fasta_path, default_ctx[:32])

    if "repair_ctx_input" not in st.session_state:
        st.session_state["repair_ctx_input"] = default_ctx
        st.session_state["repair_cut_input"] = int(default_cut)
        st.session_state["repair_src_label"] = default_src
        st.session_state["repair_ref_amplicon"] = default_ctx
        st.session_state["repair_ref_cut"] = int(default_cut)
        st.session_state["repair_hdr_donor"] = ""
        st.session_state["last_repair_ctx_signature"] = ctx_sig
    elif st.session_state.get("last_repair_ctx_signature") != ctx_sig and not st.session_state.get("repair_manual_lock", False):
        st.session_state["repair_ctx_input"] = default_ctx
        st.session_state["repair_cut_input"] = int(default_cut)
        st.session_state["repair_src_label"] = default_src
        st.session_state["repair_ref_amplicon"] = default_ctx
        st.session_state["repair_ref_cut"] = int(default_cut)
        st.session_state["last_repair_ctx_signature"] = ctx_sig

    def _sync_from_active_scan():
        ctx, c_idx, src = _resolve_active_target_context(raw_guide, raw_pam, curr_nuc, fasta_path)
        st.session_state["repair_ctx_input"] = ctx
        st.session_state["repair_cut_input"] = int(c_idx)
        st.session_state["repair_src_label"] = src
        st.session_state["repair_ref_amplicon"] = ctx
        st.session_state["repair_ref_cut"] = int(c_idx)
        st.session_state["repair_manual_lock"] = False
        st.session_state["last_repair_ctx_signature"] = ctx_sig

    def _load_mmej_benchmark():
        # Strong 4-bp GGCC microhomology flanking DSB at index 42
        mmej_seq = "CTGACTGATCGATCAGTAGCTACGGCCATGACTACGGCCGTACGATCGATCGACTAGCATCG"
        st.session_state["repair_ctx_input"] = mmej_seq
        st.session_state["repair_cut_input"] = 32
        st.session_state["repair_src_label"] = "Microhomology Benchmark (4-nt GGCC Repeat)"
        st.session_state["repair_ref_amplicon"] = mmej_seq
        st.session_state["repair_ref_cut"] = 32
        st.session_state["repair_manual_lock"] = True

    def _load_demo_fastq():
        ctx_use = st.session_state.get("repair_ref_amplicon", default_ctx)
        cut_use = int(st.session_state.get("repair_ref_cut", default_cut))
        pred_use = st.session_state.get("last_indel_prediction")
        hdr_use = st.session_state.get("repair_hdr_donor", "")
        demo_txt = generate_demo_fastq_text(
            reference_amplicon=ctx_use,
            cut_position_in_ref=cut_use,
            prediction_result=pred_use,
            hdr_donor_seq=hdr_use,
            total_reads=900,
            editing_efficiency_target=0.72,
            hdr_fraction_of_edited=0.22 if hdr_use else 0.0,
            seed=42,
        )
        st.session_state["demo_fastq_text"] = demo_txt
        st.session_state["demo_fastq_label"] = "Synthetic Illumina MiSeq Run (900 reads, ~15% reverse-complement)"

    def _enable_hdr_demo():
        ref_seq = st.session_state.get("repair_ref_amplicon", default_ctx)
        c_pos = int(st.session_state.get("repair_ref_cut", default_cut))
        st.session_state["repair_hdr_donor"] = ref_seq[:c_pos] + "GAATTC" + ref_seq[c_pos:]

    sub_pred, sub_fastq, sub_hdr = st.tabs([
        "🧬 How DNA Heals After Cutting" if is_simple else "🧬 Post-Cut NHEJ / MMEJ Repair Predictor",
        "🧪 Check Real Lab Sequencing (.fastq)" if is_simple else "🧪 Wet-Lab Amplicon .fastq Validator",
        "🩹 Design DNA Repair Patch (HDR)" if is_simple else "🩹 HDR Knock-In Donor Designer",
    ])

    # ==================================================================
    # SUBTAB 1: NHEJ / MMEJ DNA REPAIR & FRAMESHIFT PREDICTOR
    # ==================================================================
    with sub_pred:
        st.subheader(
            "🧬 What Happens After CRISPR Cuts the DNA?"
            if is_simple
            else "Post-Cut DSB Repair Outcome Predictor (c-NHEJ vs. MMEJ Microhomology)"
        )
        st.caption(
            "After Cas9 slices the DNA, the cell rushes to patch the break — usually adding or deleting a few letters. See whether that scramble successfully turns off the harmful gene!"
            if is_simple
            else "Forecasts how cellular DNA repair pathways mend the double-strand break — quantifying frameshift knockout probability, templated +1 NHEJ insertions, and flanking microhomology-mediated deletions (-20 to +3 bp)."
        )
        render_simple_guide(
            is_simple,
            "How to Read DNA Healing Scores",
            "When turning OFF a broken gene, we want messy DNA patches that scramble its genetic message ('Frameshift').",
            bullets=[
                "<strong>Gene Turn-Off Rate (Frameshift %):</strong> Aim for <strong>75%+</strong> if you want to knock out a harmful gene completely.",
                "<strong>Indigo &amp; Teal bars:</strong> Scrambled edits that successfully turn the gene OFF.",
                "<strong>Amber bars (3, 6, 9 letters):</strong> Multiple-of-3 edits that keep the gene reading frame intact (may still leave the protein partially active).",
            ],
        )

        btn_c1, btn_c2, btn_c3 = st.columns([1.2, 1.3, 1.5])
        with btn_c1:
            st.button(
                "🔄 Sync Active Scan Locus",
                on_click=_sync_from_active_scan,
                width="stretch",
                key="repair_sync_btn",
            )
        with btn_c2:
            st.button(
                "🔬 Load High-MMEJ Repeat Example",
                on_click=_load_mmej_benchmark,
                width="stretch",
                key="repair_mmej_demo_btn",
            )
        with btn_c3:
            geom_override = st.selectbox(
                "Cleavage Geometry",
                options=["BLUNT", "STAGGERED_5NT_OVERHANG"],
                index=0 if getattr(curr_nuc, "cut_geometry", "BLUNT") == "BLUNT" else 1,
                key="repair_geom_select",
                label_visibility="collapsed",
            )

        ctx_c1, ctx_c2 = st.columns([3, 1])
        with ctx_c1:
            ctx_dna = st.text_input(
                "Target Locus DNA Window (5' -> 3', centered on cut site):",
                key="repair_ctx_input",
                help="Double-stranded reference DNA spanning the CRISPR cleavage site (>= 16 nt).",
            )
        with ctx_c2:
            max_cut = max(8, len(ctx_dna.strip()) - 5) if ctx_dna.strip() else 40
            if int(st.session_state.get("repair_cut_input", 15)) > max_cut:
                st.session_state["repair_cut_input"] = max(4, max_cut // 2)
            cut_idx = st.number_input(
                "DSB Cut Position (0-based):",
                min_value=4,
                max_value=max(6, max_cut),
                step=1,
                key="repair_cut_input",
            )

        clean_ctx = "".join(c for c in ctx_dna.upper() if c in ("A", "C", "G", "T"))
        if len(clean_ctx) < 12:
            st.warning("Enter at least 12 valid nucleotides (`A`, `C`, `G`, `T`) to model post-cut repair outcomes.")
        else:
            pred = predict_repair_outcomes(
                target_context_dna=clean_ctx,
                cut_index=int(cut_idx),
                cut_geometry=geom_override,
                context_source=st.session_state.get("repair_src_label", "Target Sequence"),
            )
            st.session_state["last_indel_prediction"] = pred

            # Show exact cleavage marker snippet
            left_s = pred.target_context_dna[max(0, pred.cut_index - 18):pred.cut_index]
            right_s = pred.target_context_dna[pred.cut_index:min(len(pred.target_context_dna), pred.cut_index + 18)]
            st.markdown(
                f"**Source:** `{pred.context_source}` · **DSB Cleavage Site:** `...{left_s} ✂️ {right_s}...` "
                f"(Base `-4` upstream of PAM: `{pred.target_context_dna[pred.cut_index - 1]}`)"
            )

            # Top KPI Deck
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                tier_lbl = "Strong Gene Turn-Off" if (is_simple and pred.knockout_efficacy_tier == "HIGH_KO") else (
                    "High Knockout Efficacy" if pred.knockout_efficacy_tier == "HIGH_KO" else (
                        "Moderate Knockout" if pred.knockout_efficacy_tier == "MODERATE_KO" else "May Leave Protein Active"
                    )
                )
                st.metric(
                    "Gene Turn-Off Rate (Frameshift)" if is_simple else "Frameshift Rate (Knockout)",
                    f"{pred.frameshift_pct:.1f}%",
                    delta=tier_lbl,
                    delta_color="normal" if pred.frameshift_pct >= 66.0 else "inverse",
                )
            with k2:
                st.metric(
                    "Patch Style (Overlap vs. Quick Glue)" if is_simple else "MMEJ vs. NHEJ Balance",
                    f"{pred.mmej_share_pct:.1f}% Overlap" if is_simple else f"{pred.mmej_share_pct:.1f}% MMEJ",
                    delta=f"{pred.nhej_share_pct:.1f}% Quick Glue" if is_simple else f"{pred.nhej_share_pct:.1f}% NHEJ",
                )
            with k3:
                st.metric(
                    "Predictability Score" if is_simple else "Repair Precision Score",
                    f"{pred.repair_precision_score:.1f} / 100",
                    delta=f"Top Result Share: {pred.top1_allele_pct:.1f}%" if is_simple else f"Top-1 Allele: {pred.top1_allele_pct:.1f}%",
                )
            with k4:
                st.metric(
                    "Most Likely DNA Change" if is_simple else "Dominant Predicted Allele",
                    pred.dominant_event,
                    delta=f"Intact-Frame Risk: {pred.in_frame_pct:.1f}%" if is_simple else f"In-Frame Rate: {pred.in_frame_pct:.1f}%",
                )

            # Spectrum + Pathway Chart
            ch_l, ch_r = st.columns([1.6, 1.0])
            with ch_l:
                sizes = list(pred.indel_spectrum.keys())
                probs = list(pred.indel_spectrum.values())
                colors = [
                    "#F59E0B" if (abs(s) % 3 == 0 and s != 0) else ("#0D9488" if s > 0 else "#4F46E5")
                    for s in sizes
                ]
                frame_tags = ["In-Frame (3n bp)" if (abs(s) % 3 == 0 and s != 0) else ("Insertion (FS)" if s > 0 else "Deletion (FS)") for s in sizes]

                fig_spec = go.Figure(
                    go.Bar(
                        x=[f"+{s}" if s > 0 else str(s) for s in sizes],
                        y=probs,
                        marker_color=colors,
                        text=[f"{p:.1f}%" if p >= 3.0 else "" for p in probs],
                        textposition="outside",
                        customdata=frame_tags,
                        hovertemplate="Indel: %{x} bp<br>Probability: %{y:.2f}%<br>Frame: %{customdata}<extra></extra>",
                    )
                )
                fig_spec.update_layout(
                    title="Predicted Indel Size Spectrum (% of Edited Alleles)",
                    xaxis_title="Net Indel Size (bp)",
                    yaxis_title="Predicted Share (%)",
                    template=pt["template"],
                    paper_bgcolor=pt["paper_bgcolor"],
                    plot_bgcolor=pt["plot_bgcolor"],
                    font_color=pt["font_color"],
                    height=340,
                    margin=dict(l=40, r=20, t=50, b=40),
                )
                st.plotly_chart(fig_spec, width="stretch")
                st.caption("Color key: Indigo = Frameshift Deletion · Teal = Templated Insertion · Amber = In-Frame (3n bp) Allele")

            with ch_r:
                fig_frame = go.Figure(
                    go.Pie(
                        labels=["Frameshift (Protein Loss)", "In-Frame (3n Retained)"],
                        values=[pred.frameshift_pct, pred.in_frame_pct],
                        hole=0.58,
                        marker=dict(colors=["#4F46E5", "#F59E0B"]),
                        textinfo="label+percent",
                    )
                )
                fig_frame.update_layout(
                    title="Reading-Frame Disruption Split",
                    template=pt["template"],
                    paper_bgcolor=pt["paper_bgcolor"],
                    font_color=pt["font_color"],
                    height=340,
                    margin=dict(l=15, r=15, t=50, b=20),
                    showlegend=False,
                )
                st.plotly_chart(fig_frame, width="stretch")

            notes_html = "<br>".join(f"• {n}" for n in pred.pathway_notes)
            render_banner(
                variant="info" if pred.frameshift_pct >= 66.0 else "warn",
                title="Biophysical DSB Repair Summary",
                body_html=notes_html,
            )

            st.markdown("##### 🏆 Top Predicted Repair Alleles")
            allele_rows = [
                {
                    "Rank": ev.rank,
                    "Outcome": ev.indel_label,
                    "Indel (bp)": f"+{ev.indel_size}" if ev.indel_size > 0 else str(ev.indel_size),
                    "Pathway": ev.pathway,
                    "Frame Impact": "Frameshift (KO)" if ev.is_frameshift else "In-Frame (3n)",
                    "Prob (%)": ev.probability_pct,
                    "Microhomology": f"{ev.microhomology_seq} ({ev.microhomology_len} nt)" if ev.microhomology_len >= 2 else "None",
                    "Aligned Junction": ev.visual_alignment,
                }
                for ev in pred.top_events
            ]
            allele_df = pd.DataFrame(allele_rows)
            st.dataframe(allele_df, width="stretch", hide_index=True)
            st.download_button(
                "📥 Export Predicted Repair Alleles (.csv)",
                data=allele_df.to_csv(index=False).encode("utf-8"),
                file_name=f"geneweaver_predicted_indels_{raw_guide[:10]}.csv",
                mime="text/csv",
                key="dl_pred_indels_csv",
            )

    # ==================================================================
    # SUBTAB 2: WET-LAB AMPLICON .FASTQ / .FASTQ.GZ ANALYZER
    # ==================================================================
    with sub_fastq:
        st.subheader(
            "🧪 Verify Real Lab Sequencing (.fastq)"
            if is_simple
            else "Wet-Lab Amplicon Sequencing QC & Editing Quantifier (.fastq / .fastq.gz)"
        )
        st.caption(
            "Upload DNA sequencing reads from a real lab experiment (.fastq) or click the button below to generate a sample run — GeneWeaver counts how many DNA molecules were edited cleanly."
            if is_simple
            else "Upload raw `.fastq`, `.fastq.gz`, `.fq`, or `.fasta` NGS amplicon reads (or launch a synthetic MiSeq test run) to measure observed WT vs. NHEJ/MMEJ Indels vs. HDR precise integration and benchmark directly against predicted outcomes."
        )
        render_simple_guide(
            is_simple,
            "Quick Test for Beginners",
            "Don't have a sequencing file handy? Click <strong>Generate &amp; Analyze Demo Run (.fastq)</strong> on the right to simulate 900 real lab DNA reads in one second.",
            bullets=[
                "<strong>Editing Efficiency:</strong> What % of cells in the dish actually got edited by CRISPR.",
                "<strong>Wild-Type (WT):</strong> Untouched original DNA · <strong>Deletion / Insertion:</strong> Cut &amp; patched DNA · <strong>HDR Precise:</strong> Rewritten with a clean donor template.",
            ],
        )

        top_u1, top_u2 = st.columns([2, 1])
        with top_u1:
            uploaded_fq = st.file_uploader(
                "Upload Amplicon Sequencing File (.fastq, .fastq.gz, .fq, .fasta):",
                type=["fastq", "fq", "gz", "fasta", "fa", "txt"],
                key="repair_fastq_uploader",
            )
        with top_u2:
            st.markdown(" ")
            st.button(
                "⚡ Generate & Analyze Demo Run (.fastq)",
                type="primary",
                on_click=_load_demo_fastq,
                width="stretch",
                key="repair_demo_fastq_btn",
            )
            st.button(
                "🧬 Inject 6bp EcoRI HDR Donor Template",
                on_click=_enable_hdr_demo,
                width="stretch",
                key="repair_demo_hdr_btn",
            )

        with st.expander("⚙️ **Reference Amplicon, HDR Donor & QC Thresholds**", expanded=True):
            cfg_c1, cfg_c2 = st.columns([2.2, 1])
            with cfg_c1:
                ref_amp = st.text_area(
                    "Wild-Type Reference Amplicon Sequence (5' -> 3'):",
                    height=82,
                    key="repair_ref_amplicon",
                )
                hdr_donor = st.text_input(
                    "Optional HDR Donor Template / Expected Knock-In Sequence:",
                    key="repair_hdr_donor",
                    placeholder="Leave empty for NHEJ/MMEJ indel quantification only",
                )
            with cfg_c2:
                max_ref_cut = max(12, len(ref_amp.strip()) - 8) if ref_amp.strip() else 40
                if int(st.session_state.get("repair_ref_cut", 18)) > max_ref_cut:
                    st.session_state["repair_ref_cut"] = max(8, max_ref_cut // 2)
                ref_cut_pos = st.number_input(
                    "Cut Position in Amplicon:",
                    min_value=8,
                    max_value=max(10, max_ref_cut),
                    step=1,
                    key="repair_ref_cut",
                )
                min_q = st.slider("Min Mean Phred Quality (Q):", min_value=10, max_value=35, value=20, key="repair_min_phred")
                q_win = st.slider("Quantification Window (±bp):", min_value=8, max_value=30, value=16, key="repair_quant_win")

        raw_payload = None
        payload_name = ""
        if uploaded_fq is not None:
            raw_payload = uploaded_fq.getvalue()
            payload_name = uploaded_fq.name
        elif st.session_state.get("demo_fastq_text"):
            raw_payload = st.session_state["demo_fastq_text"]
            payload_name = st.session_state.get("demo_fastq_label", "demo_amplicon.fastq")

        if raw_payload is None:
            st.info(
                "Upload a wet-lab `.fastq` / `.fastq.gz` amplicon file above, or click **Generate & Analyze Demo Run (.fastq)** "
                "to run a full Mini-CRISPResso2 sequencing QC audit."
            )
        else:
            clean_ref = "".join(c for c in ref_amp.upper() if c in ("A", "C", "G", "T"))
            if len(clean_ref) < 24:
                st.warning("Reference amplicon sequence must be at least 24 valid bases (A/C/G/T).")
            else:
                reads = parse_fastq_records(raw_payload, filename=payload_name)
                if not reads:
                    st.error("No valid FASTQ or FASTA sequence reads could be parsed from the provided input.")
                else:
                    fq_res = analyze_amplicon_reads(
                        reads=reads,
                        reference_amplicon=clean_ref,
                        cut_position_in_ref=int(ref_cut_pos),
                        hdr_donor_seq=hdr_donor,
                        min_avg_phred=float(min_q),
                        quant_window_bp=int(q_win),
                        prediction_result=st.session_state.get("last_indel_prediction"),
                    )

                    st.success(f"**Analyzed Input:** `{payload_name}` · Mean Read Quality: `Q{fq_res.mean_phred_quality:.1f}`")

                    m1, m2, m3, m4, m5 = st.columns(5)
                    with m1:
                        st.metric(
                            "Clean Reads Checked" if is_simple else "QC-Passed Reads",
                            f"{fq_res.passed_qc_reads:,} / {fq_res.total_reads:,}",
                            delta=f"{fq_res.low_quality_reads:,} noisy reads skipped" if is_simple else f"{fq_res.low_quality_reads:,} low-Q filtered",
                            delta_color="inverse" if fq_res.low_quality_reads > fq_res.total_reads * 0.2 else "normal",
                        )
                    with m2:
                        st.metric(
                            "% DNA Edited in Lab" if is_simple else "Editing Efficiency",
                            f"{fq_res.editing_efficiency_pct:.1f}%",
                            delta=f"{fq_res.modified_reads:,} edited reads",
                        )
                    with m3:
                        st.metric(
                            "Patch vs. Template Edit" if is_simple else "Indel vs. HDR Split",
                            f"{fq_res.indel_pct:.1f}% Indel",
                            delta=f"{fq_res.hdr_pct:.1f}% Donor | {fq_res.wt_pct:.1f}% Unchanged" if is_simple else f"{fq_res.hdr_pct:.1f}% HDR | {fq_res.wt_pct:.1f}% WT",
                        )
                    with m4:
                        st.metric(
                            "Observed Turn-Off %" if is_simple else "Observed Frameshift %",
                            f"{fq_res.frameshift_pct:.1f}%",
                            delta=f"{fq_res.in_frame_pct:.1f}% In-Frame",
                        )
                    with m5:
                        r_val = f"r = {fq_res.predicted_vs_observed_r:.3f}" if fq_res.predicted_vs_observed_r is not None else "N/A"
                        st.metric(
                            "Prediction Match Accuracy" if is_simple else "Pred. vs Obs. Match",
                            r_val,
                            delta="1.00 = Perfect match" if is_simple else "Indel Spectrum Pearson r",
                        )

                    vc1, vc2 = st.columns([1.0, 1.6])
                    with vc1:
                        labels = ["Wild-Type (WT)", "Deletion (DEL)", "Insertion (INS)", "HDR Precise", "Substitution", "Unaligned"]
                        vals = [
                            fq_res.wt_reads,
                            fq_res.deletion_reads,
                            fq_res.insertion_reads,
                            fq_res.hdr_reads,
                            fq_res.substitution_reads,
                            fq_res.unaligned_reads,
                        ]
                        fig_donut = go.Figure(
                            go.Pie(
                                labels=labels,
                                values=vals,
                                hole=0.56,
                                marker=dict(colors=["#64748B", "#4F46E5", "#0D9488", "#059669", "#F59E0B", "#E11D48"]),
                                textinfo="label+percent",
                            )
                        )
                        fig_donut.update_layout(
                            title="Amplicon Read Classification",
                            template=pt["template"],
                            paper_bgcolor=pt["paper_bgcolor"],
                            font_color=pt["font_color"],
                            height=350,
                            margin=dict(l=15, r=15, t=50, b=20),
                            showlegend=False,
                        )
                        st.plotly_chart(fig_donut, width="stretch")

                    with vc2:
                        obs_sizes = sorted(fq_res.indel_histogram_edited_pct.keys())
                        obs_vals = [fq_res.indel_histogram_edited_pct[s] for s in obs_sizes]
                        x_lbls = [f"+{s}" if s > 0 else str(s) for s in obs_sizes]

                        fig_comp = go.Figure()
                        fig_comp.add_trace(
                            go.Bar(
                                name="Observed Wet-Lab (% of Indels)",
                                x=x_lbls,
                                y=obs_vals,
                                marker_color="#0D9488",
                            )
                        )
                        pred_obj = st.session_state.get("last_indel_prediction")
                        if pred_obj is not None:
                            pred_vals = [pred_obj.indel_spectrum.get(s, 0.0) for s in obs_sizes]
                            fig_comp.add_trace(
                                go.Bar(
                                    name="Predicted In-Silico (% of Edits)",
                                    x=x_lbls,
                                    y=pred_vals,
                                    marker_color="#4F46E5",
                                    opacity=0.72,
                                )
                            )
                        fig_comp.update_layout(
                            barmode="group",
                            title="Observed Wet-Lab vs. Predicted Indel Spectrum",
                            xaxis_title="Indel Size (bp)",
                            yaxis_title="Share (%)",
                            template=pt["template"],
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font_color=pt["font_color"],
                            height=350,
                            margin=dict(l=40, r=20, t=50, b=40),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                        )
                        st.plotly_chart(fig_comp, width="stretch")

                    if fq_res.qc_notes:
                        render_banner(
                            variant="success" if fq_res.editing_efficiency_pct > 25.0 else "info",
                            title="Sequencing QC & Validation Summary",
                            body_html="<br>".join(f"• {note}" for note in fq_res.qc_notes),
                        )

                    st.markdown("##### 📋 Top Observed Amplicon Alleles")
                    obs_rows = [
                        {
                            "Rank": al.rank,
                            "Category": al.category,
                            "Indel (bp)": f"+{al.indel_size}" if al.indel_size > 0 else (str(al.indel_size) if al.indel_size < 0 else "0"),
                            "Reads": al.read_count,
                            "% Aligned": al.pct_of_aligned,
                            "% Edited": al.pct_of_edited,
                            "Frameshift": "Yes" if al.is_frameshift else "No",
                            "Cut Window Alignment": al.aligned_preview,
                        }
                        for al in fq_res.top_alleles
                    ]
                    obs_df = pd.DataFrame(obs_rows)
                    st.dataframe(obs_df, width="stretch", hide_index=True)

                    dl1, dl2 = st.columns(2)
                    with dl1:
                        st.download_button(
                            "📥 Export Observed Allele Table (.csv)",
                            data=obs_df.to_csv(index=False).encode("utf-8"),
                            file_name="geneweaver_fastq_alleles.csv",
                            mime="text/csv",
                            width="stretch",
                        )
                    with dl2:
                        if st.session_state.get("demo_fastq_text") and uploaded_fq is None:
                            st.download_button(
                                "🧬 Download Demo Sequencing Reads (.fastq)",
                                data=st.session_state["demo_fastq_text"].encode("utf-8"),
                                file_name="geneweaver_demo_amplicon.fastq",
                                mime="text/plain",
                                width="stretch",
                            )

    # ==================================================================
    # SUBTAB 3: HDR KNOCK-IN DONOR & SILENT PAM-SHIELD DESIGNER
    # ==================================================================
    with sub_hdr:
        st.subheader(
            "🩹 Design a DNA Repair Patch (Fix a Letter or Insert a Tag)"
            if is_simple
            else "🩹 HDR Knock-In Donor Designer & Silent PAM-Shield Architect"
        )
        st.caption(
            "To replace broken DNA letters cleanly (or insert a gene tag), cells need a custom DNA repair template ('donor') with matching left & right velcro arms."
            if is_simple
            else "Designs asymmetric (Richardson '16) and symmetric ssODN or dsDNA HDR templates, automatically engineers synonymous PAM-blocking shield mutations to stop Cas9 re-cutting, and detects diagnostic RFLP restriction sites."
        )
        render_simple_guide(
            is_simple,
            "How the DNA Repair Patch Works",
            "Think of an HDR donor like a replacement cloth patch with matching DNA on both sides of your new sequence.",
            bullets=[
                "<strong>Homology Arms:</strong> Matching left &amp; right DNA handles that guide the cell to paste your patch at the exact cut.",
                "<strong>Silent PAM Shield:</strong> Disguises the safety lock so Cas9 does not re-cut the newly fixed DNA!",
            ],
        )

        hdr_benchmarks = get_clinical_hdr_benchmarks()
        if "hdr_ctx_input" not in st.session_state:
            b0 = hdr_benchmarks["hbb_sickle_correction"]
            st.session_state["hdr_ctx_input"] = str(b0["context_dna"])
            st.session_state["hdr_cut_input"] = int(b0["cut_index"])
            st.session_state["hdr_edit_type"] = str(b0["edit_type"])
            st.session_state["hdr_edit_offset"] = int(b0["edit_offset"])
            st.session_state["hdr_desired_seq"] = str(b0["desired_seq"])
            st.session_state["hdr_del_len"] = int(b0["delete_length"])
            st.session_state["hdr_format_sel"] = str(b0["donor_format"])

        hb1, hb2, hb3, hb4 = st.columns(4)
        with hb1:
            if st.button("🩸 HBB Sickle Fix (E6V→E6)", width="stretch", key="btn_hdr_hbb"):
                b = hdr_benchmarks["hbb_sickle_correction"]
                st.session_state["hdr_ctx_input"] = str(b["context_dna"])
                st.session_state["hdr_cut_input"] = int(b["cut_index"])
                st.session_state["hdr_edit_type"] = str(b["edit_type"])
                st.session_state["hdr_edit_offset"] = int(b["edit_offset"])
                st.session_state["hdr_desired_seq"] = str(b["desired_seq"])
                st.session_state["hdr_format_sel"] = str(b["donor_format"])
                st.rerun()
        with hb2:
            if st.button("🧪 EcoRI RFLP Knock-In", width="stretch", key="btn_hdr_ecori"):
                b = hdr_benchmarks["ecori_rflp_tag"]
                st.session_state["hdr_ctx_input"] = str(b["context_dna"])
                st.session_state["hdr_cut_input"] = int(b["cut_index"])
                st.session_state["hdr_edit_type"] = str(b["edit_type"])
                st.session_state["hdr_edit_offset"] = int(b["edit_offset"])
                st.session_state["hdr_desired_seq"] = str(b["desired_seq"])
                st.session_state["hdr_format_sel"] = str(b["donor_format"])
                st.rerun()
        with hb3:
            if st.button("✨ HiBiT Reporter Tag", width="stretch", key="btn_hdr_hibit"):
                b = hdr_benchmarks["hibit_epitope_tag"]
                st.session_state["hdr_ctx_input"] = str(b["context_dna"])
                st.session_state["hdr_cut_input"] = int(b["cut_index"])
                st.session_state["hdr_edit_type"] = str(b["edit_type"])
                st.session_state["hdr_edit_offset"] = int(b["edit_offset"])
                st.session_state["hdr_desired_seq"] = str(b["desired_seq"])
                st.session_state["hdr_format_sel"] = str(b["donor_format"])
                st.rerun()
        with hb4:
            if st.button("🔄 Sync Active Target (±100 bp)", width="stretch", key="btn_hdr_sync"):
                h_ctx, h_cut, _ = _resolve_active_target_context(raw_guide, raw_pam, curr_nuc, fasta_path, flank_bp=100)
                st.session_state["hdr_ctx_input"] = h_ctx
                st.session_state["hdr_cut_input"] = int(h_cut)
                st.rerun()

        hc1, hc2, hc3 = st.columns([1.4, 1.0, 1.0])
        with hc1:
            hdr_fmt = st.selectbox(
                "Donor Template Architecture",
                options=list(HDR_DONOR_FORMATS.keys()),
                format_func=lambda k: str(HDR_DONOR_FORMATS[k]["label"]),
                key="hdr_format_sel",
            )
        with hc2:
            hdr_edit_type = st.selectbox(
                "Edit Operation",
                options=["SUBSTITUTION", "INSERTION", "DELETION"],
                key="hdr_edit_type",
            )
        with hc3:
            hdr_frame = st.selectbox(
                "Reading Frame (Silent Shield)",
                options=[0, 1, 2, None],
                format_func=lambda f: f"Coding Frame +{f}" if f is not None else "Non-Coding (Any PAM Silent Mut)",
                key="hdr_frame_sel",
            )

        hd1, hd2, hd3, hd4 = st.columns([2.2, 0.9, 0.9, 1.0])
        with hd1:
            hdr_desired = st.text_input(
                "Desired Knock-In / Replacement DNA" if hdr_edit_type != "DELETION" else "Delete Span (ignored for DELETION)",
                key="hdr_desired_seq",
                disabled=(hdr_edit_type == "DELETION"),
            )
        with hd2:
            hdr_offset = st.number_input("Cut-to-Edit Offset (bp)", min_value=-20, max_value=20, step=1, key="hdr_edit_offset")
        with hd3:
            hdr_del_len = st.number_input("Delete Length (bp)", min_value=1, max_value=40, step=1, key="hdr_del_len", disabled=(hdr_edit_type != "DELETION"))
        with hd4:
            st.write("")
            hdr_silent = st.toggle("🛡️ Silent PAM Shield", value=True, key="hdr_silent_toggle")

        hdr_ctx_col, hdr_cut_col = st.columns([3.2, 1.0])
        with hdr_ctx_col:
            hdr_ctx = st.text_area("Target Genomic Locus Context (5' -> 3', >= 40 bp)", height=85, key="hdr_ctx_input")
        with hdr_cut_col:
            max_h_cut = max(12, len(hdr_ctx.strip()) - 10) if hdr_ctx.strip() else 80
            if int(st.session_state.get("hdr_cut_input", 20)) > max_h_cut:
                st.session_state["hdr_cut_input"] = max(10, max_h_cut // 2)
            hdr_cut = st.number_input("DSB Cut Index (0-based)", min_value=10, max_value=max_h_cut, step=1, key="hdr_cut_input")

        try:
            hdr_res = design_hdr_donor(
                target_context_dna=hdr_ctx,
                cut_index=int(hdr_cut),
                edit_type=hdr_edit_type,
                desired_sequence=hdr_desired or "A",
                edit_offset_from_cut=int(hdr_offset),
                delete_length=int(hdr_del_len),
                donor_format=hdr_fmt,
                pam_motif=raw_pam,
                pam_orientation=getattr(curr_nuc, "pam_orientation", "3_PRIME"),
                silent_pam_block=hdr_silent,
                reading_frame_offset=hdr_frame,
            )

            hm1, hm2, hm3, hm4 = st.columns(4)
            with hm1:
                st.metric("Predicted HDR Rate", f"{hdr_res.predicted_hdr_efficiency_pct}%", delta=hdr_res.hdr_quality_tier)
            with hm2:
                st.metric("Total Donor Length", f"{hdr_res.total_donor_length_bp} nt", delta=f"{len(hdr_res.left_arm_seq)} / {len(hdr_res.right_arm_seq)} nt arms")
            with hm3:
                st.metric("Cut-to-Edit Distance", f"{hdr_res.edit_distance_from_cut_bp} bp", delta="Optimal <=10 bp" if hdr_res.edit_distance_from_cut_bp <= 10 else "Distant (>10 bp)")
            with hm4:
                shield_lbl = "✅ Protected" if hdr_res.re_cut_risk_prevented else "⚠️ Re-Cut Risk"
                st.metric("Re-Cleavage Shield", shield_lbl, delta="PAM Ablated" if hdr_res.silent_mutation.applied else "Edit/Seed Shield")

            shield_html = ""
            if hdr_res.silent_mutation.applied:
                sm = hdr_res.silent_mutation
                codon_txt = f" ({sm.original_codon}→{sm.mutated_codon}, p.{sm.amino_acid})" if sm.original_codon else ""
                shield_html = (
                    f"<div class='hdr-seg hdr-shield'>"
                    f"<span class='hdr-seg-title'>🛡️ Silent PAM Shield</span>"
                    f"{html.escape(sm.original_base)} → {html.escape(sm.mutated_base)}{html.escape(codon_txt)}"
                    f"</div>"
                )
            edit_disp = html.escape(hdr_res.payload_seq) if hdr_res.payload_seq else f"[DEL {hdr_del_len} bp]"
            st.markdown(
                f"""
                <div class="hdr-blueprint">
                    <div class="hdr-seg hdr-arm">
                        <span class="hdr-seg-title">5' Left Arm ({len(hdr_res.left_arm_seq)} nt · {hdr_res.left_arm_gc_pct}% GC)</span>
                        {html.escape(hdr_res.left_arm_seq)}
                    </div>
                    <div class="hdr-seg hdr-edit">
                        <span class="hdr-seg-title">✏️ Edit ({hdr_res.edit_type})</span>
                        {edit_disp}
                    </div>
                    {shield_html}
                    <div class="hdr-seg hdr-arm">
                        <span class="hdr-seg-title">3' Right Arm ({len(hdr_res.right_arm_seq)} nt · {hdr_res.right_arm_gc_pct}% GC)</span>
                        {html.escape(hdr_res.right_arm_seq)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            render_banner(
                variant="success" if hdr_res.re_cut_risk_prevented else "warn",
                title=f"Synthesis: {hdr_res.synthesis_modality}",
                body_html=f"{html.escape(hdr_res.silent_mutation.mechanism)}<br/>{html.escape(hdr_res.clinical_guidance)}",
            )

            # Cut-to-Edit Distance vs HDR Efficiency Attenuation Curve
            dist_grid = list(range(0, 26))
            eff_curve = [round(max(5.0, min(88.0, (hdr_res.predicted_hdr_efficiency_pct + hdr_res.edit_distance_from_cut_bp * 2.1) - d * 2.1)), 1) for d in dist_grid]
            fig_hdr = go.Figure()
            fig_hdr.add_vrect(
                x0=0,
                x1=10,
                fillcolor="rgba(5, 150, 105, 0.10)",
                line_width=1,
                line_dash="dash",
                line_color="#059669",
                annotation_text="Optimal HDR Window (<=10 bp)",
                annotation_position="top right",
            )
            fig_hdr.add_trace(go.Scatter(x=dist_grid, y=eff_curve, mode="lines", name="Distance Decay", line=dict(color="#4F46E5", width=3)))
            fig_hdr.add_trace(go.Scatter(
                x=[hdr_res.edit_distance_from_cut_bp],
                y=[hdr_res.predicted_hdr_efficiency_pct],
                mode="markers+text",
                name="Current Design",
                text=[f"{hdr_res.predicted_hdr_efficiency_pct}% @ {hdr_res.edit_distance_from_cut_bp} bp"],
                textposition="top center",
                marker=dict(size=13, color="#059669", symbol="diamond", line=dict(color="#FFFFFF", width=2)),
            ))
            fig_hdr.update_layout(
                title="Cut-to-Edit Distance vs. Predicted HDR Knock-In Efficiency",
                xaxis_title="Distance from DSB Cut Site (bp)",
                yaxis_title="Predicted HDR Efficiency (%)",
                yaxis=dict(range=[0, 100], gridcolor=pt["grid_color"]),
                xaxis=dict(gridcolor=pt["grid_color"]),
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                font=dict(color=pt["font_color"]),
                height=280,
                margin=dict(l=40, r=20, t=45, b=35),
            )
            st.plotly_chart(fig_hdr, width="stretch")

            if hdr_res.diagnostic_enzymes:
                rflp_df = pd.DataFrame([
                    {
                        "Enzyme": d.enzyme,
                        "Motif": d.recognition_seq,
                        "RFLP Change": d.change_type,
                        "WT Cuts": d.wt_count,
                        "HDR Cuts": d.hdr_count,
                    }
                    for d in hdr_res.diagnostic_enzymes
                ])
                st.markdown("##### 🧪 Diagnostic RFLP Restriction Screening Sites")
                st.dataframe(rflp_df, width="stretch", hide_index=True)

            def _send_hdr_to_fastq(ref_seq: str, cut_i: int, donor_seq: str) -> None:
                st.session_state["repair_ref_amplicon"] = ref_seq
                st.session_state["repair_ref_cut"] = int(cut_i)
                st.session_state["repair_hdr_donor"] = donor_seq
                st.session_state["repair_manual_lock"] = True

            ha1, ha2, ha3 = st.columns(3)
            with ha1:
                if st.button(
                    "🧪 Send Donor to FASTQ Validator",
                    type="primary",
                    width="stretch",
                    key="hdr_to_fastq_btn",
                    on_click=_send_hdr_to_fastq,
                    args=(hdr_res.target_context_dna, int(hdr_res.cut_index), hdr_res.full_donor_seq),
                ):
                    st.toast("Loaded HDR donor into FASTQ Validator!", icon="🧪")
            with ha2:
                fasta_payload = (
                    f">GeneWeaver_HDR_Sense_{hdr_res.donor_format}_{hdr_res.total_donor_length_bp}nt\n"
                    f"{hdr_res.full_donor_seq}\n"
                    f">GeneWeaver_HDR_Antisense_{hdr_res.total_donor_length_bp}nt\n"
                    f"{hdr_res.antisense_donor_seq}\n"
                )
                st.download_button(
                    "📥 Download Donor FASTA (.fa)",
                    data=fasta_payload.encode("utf-8"),
                    file_name="geneweaver_hdr_donor.fa",
                    mime="text/plain",
                    width="stretch",
                    key="dl_hdr_fasta_btn",
                )
            with ha3:
                order_df = pd.DataFrame([{
                    "Format": hdr_res.donor_format,
                    "Length_nt": hdr_res.total_donor_length_bp,
                    "Synthesis": hdr_res.synthesis_modality,
                    "HDR_Est_Pct": hdr_res.predicted_hdr_efficiency_pct,
                    "Sense_Donor_5to3": hdr_res.full_donor_seq,
                    "Antisense_Donor_5to3": hdr_res.antisense_donor_seq,
                }])
                st.download_button(
                    "📄 Oligo Order Sheet (.csv)",
                    data=order_df.to_csv(index=False).encode("utf-8"),
                    file_name="geneweaver_hdr_oligo_order.csv",
                    mime="text/csv",
                    width="stretch",
                    key="dl_hdr_csv_btn",
                )
        except ValueError as exc:
            st.warning(f"HDR design parameters need adjustment: {exc}")
