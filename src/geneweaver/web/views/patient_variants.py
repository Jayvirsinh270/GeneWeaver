"""
Workspace 6: Patient-Personalized Genomic Variant (ClinVar / dbSNP / VCF) Analyzer.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.variant_analyzer import (
    GenomicVariant,
    parse_vcf_lines,
    audit_patient_variants,
    get_clinvar_benchmark_variants,
)
from geneweaver.web.styles import get_plotly_theme, render_simple_guide


def render_patient_variants_workspace(is_light: bool, is_simple: bool = False) -> None:
    """Renders Workspace 6: Patient Variant & ClinVar/VCF Audit."""
    pt = get_plotly_theme(is_light)

    st.subheader(
        "🩺 Will This CRISPR Treatment Work for a Specific Patient's DNA?"
        if is_simple
        else "🩺 Patient-Personalized Genomic Variant (ClinVar / dbSNP / VCF) Analyzer"
    )
    st.caption(
        "Every person has small natural spelling differences (variants/SNPs) in their DNA. Check whether a patient's DNA difference breaks the safety lock or creates a brand-new accidental cut risk."
        if is_simple
        else "Audit patient-specific single nucleotide polymorphisms (SNPs) and indels against CRISPR guides. Detects PAM destruction (therapy loss), PAM creation (de-novo off-targets), seed mismatch penalties, and calculates Allele-Specific Selectivity Ratios."
    )
    render_simple_guide(
        is_simple,
        "How Patient DNA Matching Works",
        "Even a single letter difference in a patient's DNA can change whether a treatment works safely.",
        bullets=[
            "<strong>Standard Reference DNA vs. Patient DNA:</strong> Compare cutting rates between average DNA and this patient's DNA.",
            "<strong>Selective Editing (e.g. 50x+):</strong> Sometimes we <em>want</em> CRISPR to cut ONLY the disease-causing copy while sparing the healthy copy!",
        ],
    )

    st.markdown("##### 📌 Clinical Benchmarks (ClinVar / dbSNP Pre-Loaded)")
    bench_cols = st.columns(4)
    clinvar_benchmarks = get_clinvar_benchmark_variants()

    if "variant_preset" not in st.session_state:
        st.session_state.variant_preset = "HBB_rs334_SickleCell"

    preset_keys = list(clinvar_benchmarks.keys())
    labels = [
        "🩸 Sickle Cell (HBB)",
        "🧠 Huntington's (HTT)",
        "🔬 BRAF V600E (Melanoma)",
        "🫁 EGFR T790M (NSCLC)",
    ]

    for b_idx, (b_key, b_lbl) in enumerate(zip(preset_keys, labels)):
        with bench_cols[b_idx]:
            if st.button(b_lbl, width="stretch", key=f"btn_var_bench_{b_key}"):
                st.session_state.variant_preset = b_key
                st.rerun()

    active_bench = clinvar_benchmarks[st.session_state.variant_preset]
    st.info(f"**Loaded Case Study:** {active_bench['name']} — *{active_bench['clinical_context']}*")

    v_c1, v_c2, v_c3 = st.columns(3)
    with v_c1:
        guide_v = st.text_input("Candidate Guide Spacer (20 nt)", value=active_bench["guide_seq"], max_chars=20, key="var_guide_input").upper().strip()
    with v_c2:
        pam_v = st.text_input("PAM Motif (IUPAC)", value=active_bench["pam_motif"], max_chars=5, key="var_pam_input").upper().strip()
    with v_c3:
        loc_v = st.number_input("Target Locus Start Position", value=active_bench["target_locus_start"], step=1, key="var_loc_input")

    st.markdown("##### 🧪 Patient Variant Inputs")
    var_mode = st.radio(
        "Variant Input Mode",
        ["Curated Patient Variant (Quick Audit)", "Paste or Upload VCF v4.2"],
        horizontal=True,
        key="var_mode_radio",
    )

    parsed_variants = []
    if var_mode == "Curated Patient Variant (Quick Audit)":
        pv_c1, pv_c2, pv_c3, pv_c4, pv_c5 = st.columns(5)
        with pv_c1:
            v_chr = st.text_input("Chromosome", value=active_bench["chrom"], key="pv_chr")
        with pv_c2:
            v_pos = st.number_input("Variant Position", value=active_bench["pos"], step=1, key="pv_pos")
        with pv_c3:
            v_ref = st.text_input("Reference Allele (WT)", value=active_bench["ref"], max_chars=10, key="pv_ref").upper()
        with pv_c4:
            v_alt = st.text_input("Patient Allele (ALT)", value=active_bench["alt"], max_chars=10, key="pv_alt").upper()
        with pv_c5:
            v_rs = st.text_input("Variant ID / dbSNP", value=active_bench["name"].split()[-1].rstrip(")"), key="pv_id")

        parsed_variants.append(GenomicVariant(
            chrom=v_chr,
            pos=int(v_pos),
            ref=v_ref,
            alt=v_alt,
            variant_id=v_rs,
            gene_symbol=active_bench["gene"],
            clinical_significance=active_bench["clinical_significance"],
            heterozygous=True,
        ))
    else:
        default_vcf = (
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPATIENT\n"
            f"{active_bench['chrom']}\t{active_bench['pos']}\t{active_bench['name'].split()[-1].rstrip(')')}\t"
            f"{active_bench['ref']}\t{active_bench['alt']}\t100\tPASS\t"
            f"GENE={active_bench['gene']};CLNSIG={active_bench['clinical_significance']}\tGT\t0/1\n"
        )
        uploaded_vcf = st.file_uploader("Upload `.vcf` file (optional)", type=["vcf", "txt"], key="vcf_file_upload")
        if uploaded_vcf is not None:
            vcf_text = uploaded_vcf.getvalue().decode("utf-8", errors="replace")
        else:
            vcf_text = st.text_area("Paste VCF 4.2 Lines", value=default_vcf, height=130, key="vcf_paste_area")
        parsed_variants = parse_vcf_lines(vcf_text)

    if len(guide_v) == 20 and parsed_variants:
        dossier = audit_patient_variants(
            guide_seq=guide_v,
            pam_motif=pam_v,
            variants=parsed_variants,
            patient_id="PATIENT-001",
            target_locus_start=int(loc_v),
        )

        st.markdown("---")
        if dossier.risk_level == "THERAPY_CONTRAINDICATED":
            st.error("🚨 **CLINICAL ALERT: THERAPY CONTRAINDICATED IN THIS PATIENT** — PAM motif is destroyed by patient SNP! Cas9 cleavage is abolished (~0%).")
        elif dossier.risk_level == "HIGH_RISK":
            st.warning("⚠️ **SAFETY WARNING: DE-NOVO PATIENT OFF-TARGET** — Variant creates a novel PAM site not present in reference genome.")
        elif dossier.risk_level == "CAUTION":
            st.warning("⚠️ **EFFICACY CAUTION: SEED REGION MISMATCH** — Mutation in critical PAM-proximal seed window reduces on-target potency.")
        else:
            st.success("✅ **CLEARANCE APPROVED: THERAPY VIABLE** — No patient variants disrupt target protospacer or PAM site.")

        m_v1, m_v2, m_v3, m_v4 = st.columns(4)
        with m_v1:
            st.metric("DNA Differences Checked" if is_simple else "Variants Audited", f"{dossier.num_variants_screened}", delta=f"{len(dossier.impacted_variants)} Affected" if is_simple else f"{len(dossier.impacted_variants)} Impacted")
        with m_v2:
            top_impact = dossier.impacted_variants[0] if dossier.impacted_variants else None
            ref_aff = top_impact.ref_affinity_score if top_impact else 92.0
            st.metric("Works on Standard DNA" if is_simple else "Ref Allele Cut Rate", f"{ref_aff}%", delta="Reference Genome")
        with m_v3:
            alt_aff = top_impact.alt_affinity_score if top_impact else 92.0
            st.metric("Works on Patient's DNA" if is_simple else "Patient Allele Cut Rate", f"{alt_aff}%", delta="Patient Genome", delta_color="normal" if alt_aff > 50 else "inverse")
        with m_v4:
            sel_ratio = top_impact.allele_selectivity_ratio if top_impact else 1.0
            st.metric("Mutant-Only Preference" if is_simple else "Allele Selectivity", f"{sel_ratio}x", delta="Targets Variant Only" if (is_simple and sel_ratio >= 10) else ("Discriminatory Power" if sel_ratio >= 10 else ("Cuts Both Equally" if is_simple else "Non-selective")))

        if top_impact:
            if len(dossier.impacted_variants) == 1:
                fig_comp = go.Figure(data=[
                    go.Bar(
                        x=["Reference (WT) Allele", "Patient (ALT) Allele"],
                        y=[top_impact.ref_affinity_score, top_impact.alt_affinity_score],
                        marker_color=["#4F46E5", "#E11D48" if top_impact.alt_affinity_score < 10 else "#059669"],
                        text=[f"{top_impact.ref_affinity_score}%", f"{top_impact.alt_affinity_score}%"],
                        textposition="auto",
                    )
                ])
            else:
                v_labels = [
                    f"{imp.variant.variant_id} ({imp.variant.chrom}:{imp.variant.pos})"
                    for imp in dossier.impacted_variants
                ]
                fig_comp = go.Figure(data=[
                    go.Bar(
                        name="Reference (WT) Allele",
                        x=v_labels,
                        y=[imp.ref_affinity_score for imp in dossier.impacted_variants],
                        marker_color="#4F46E5",
                        text=[f"{imp.ref_affinity_score}%" for imp in dossier.impacted_variants],
                        textposition="auto",
                    ),
                    go.Bar(
                        name="Patient (ALT) Allele",
                        x=v_labels,
                        y=[imp.alt_affinity_score for imp in dossier.impacted_variants],
                        marker_color="#0D9488",
                        text=[f"{imp.alt_affinity_score}%" for imp in dossier.impacted_variants],
                        textposition="auto",
                    ),
                ])
                fig_comp.update_layout(barmode="group")

            fig_comp.update_layout(
                title="CRISPR Cleavage Affinity: Reference vs Patient Variant Allele(s)",
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                font=dict(color=pt["font_color"]),
                height=310,
                yaxis=dict(title="Predicted Cleavage Affinity (%)", range=[0, 108], gridcolor=pt["grid_color"]),
            )
            st.plotly_chart(fig_comp, width="stretch")

            st.markdown("##### 📋 Variant Impact Breakdown")
            v_rows = []
            for imp in dossier.impacted_variants:
                v_rows.append({
                    "Variant ID": imp.variant.variant_id,
                    "Position": f"{imp.variant.chrom}:{imp.variant.pos}",
                    "Alleles": f"{imp.variant.ref} → {imp.variant.alt}",
                    "Consequence": imp.consequence.value,
                    "Ref Cut %": f"{imp.ref_affinity_score}%",
                    "Patient Cut %": f"{imp.alt_affinity_score}%",
                    "Selectivity": f"{imp.allele_selectivity_ratio}x",
                    "Recommendation": imp.recommendation,
                })
            v_df = pd.DataFrame(v_rows)
            st.dataframe(v_df, width="stretch", hide_index=True)
            st.download_button(
                "📥 Export Patient Variant Audit (.csv)",
                data=v_df.to_csv(index=False).encode("utf-8"),
                file_name=f"geneweaver_patient_variant_audit_{guide_v[:10]}.csv",
                mime="text/csv",
                key="dl_patient_vcf_audit_csv",
            )

        if dossier.key_findings:
            st.markdown("##### 🔍 Key Clinical Findings")
            for kf in dossier.key_findings:
                st.caption(f"• {kf}")
    else:
        st.info("Ensure the candidate guide spacer is 20 nucleotides and valid variants are provided.")
