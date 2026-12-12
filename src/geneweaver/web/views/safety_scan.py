"""
Workspace 1: Safety Overview, Whole-Genome Hotspots, Ideogram, Delivery & Candidate Table.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geneweaver.biology.nucleases import (
    apply_nuclease_fidelity,
    get_supported_nucleases,
    normalize_guide_for_nuclease,
)
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.web.ideogram import build_karyotype_ideogram_plot
from geneweaver.web.styles import get_plotly_theme, render_banner, render_simple_guide


def render_safety_scan_workspace(
    is_simple: bool,
    is_light: bool,
    max_mismatches: int,
    gc_pct: float,
    tm_est: float,
    on_target_preview,
    raw_guide: str,
    curr_nuc,
) -> None:
    """Renders Workspace 1: Genome Safety Overview and Filterable Candidate Table."""
    theme_mode = "light" if is_light else "dark"
    pt = get_plotly_theme(is_light)

    sub_overview, sub_table = st.tabs([
        "🌟 Safety Summary, Ideogram & Delivery" if is_simple else "📊 Overview, Hotspots, Ideogram & Delivery",
        "📋 List of Cut Sites" if is_simple else "📋 Filterable Candidate Table",
    ])

    with sub_overview:
        if st.session_state.scan_completed and st.session_state.df_hits is not None:
            df = st.session_state.df_hits
            m = st.session_state.metrics

            if len(df) == 0:
                render_banner(
                    "success",
                    "🎉 Zero Off-Target Mutations Detected!",
                    (
                        f"Scanned <strong>{m['total_bp']:,} bp</strong> of genomic sequence. "
                        f"No off-target binding sites were detected with &le; {max_mismatches} mismatches and canonical PAM. "
                        f"Clinical Specificity Rating: <strong>100%</strong> | On-Target Efficiency: <strong>{m['on_target_score']}%</strong>."
                    ),
                )
            else:
                if is_simple:
                    high_count = int((df["Risk_Tier"] == "HIGH_RISK").sum())
                    cancer_hits = (
                        int(df["Is_Cancer_Hallmark"].fillna(False).astype(bool).sum())
                        if "Is_Cancer_Hallmark" in df.columns
                        else 0
                    )

                    if high_count > 0:
                        alert_extra = (
                            f" Additionally, <strong>{cancer_hits} accidental cut site(s)</strong> are located in critical human genes."
                            if cancer_hits > 0
                            else ""
                        )
                        render_banner(
                            "danger",
                            f"🚨 Safety Alert: {high_count} High-Danger Site(s) Detected",
                            (
                                f"The molecular scissors might accidentally cut unintended DNA locations because they closely "
                                f"resemble your target address.{alert_extra} "
                                f"<strong>Review the high-danger sites below before proceeding with wet-lab experiments.</strong>"
                            ),
                        )
                    else:
                        render_banner(
                            "success",
                            "✅ Target DNA is Highly Specific",
                            (
                                "No dangerous accidental cut sites were found in this genome region. "
                                "The scissors will cleanly edit the intended gene with minimal risk of unintended damage!"
                            ),
                        )

                    col_s1, col_s2 = st.columns([1, 1])
                    with col_s1:
                        st.subheader("📊 Risk Breakdown (Simple)")
                        tier_map = {
                            "HIGH_RISK": "🚨 High Danger (Likely to cut)",
                            "MODERATE_RISK": "🟡 Warning (Might cut)",
                            "LOW_RISK": "🟢 Safe (Unlikely to cut)",
                            "BENIGN": "🟢 Safe (Too many typos to cut)",
                        }
                        df_simple = df.copy()
                        df_simple["Category"] = df_simple["Risk_Tier"].map(tier_map).fillna("Other")
                        cat_counts = df_simple["Category"].value_counts().reset_index()
                        cat_counts.columns = ["Risk Category", "Number of Sites"]

                        fig_simple_pie = px.pie(
                            cat_counts,
                            values="Number of Sites",
                            names="Risk Category",
                            hole=0.55,
                            color="Risk Category",
                            color_discrete_map={
                                "🚨 High Danger (Likely to cut)": "#E11D48",
                                "🟡 Warning (Might cut)": "#D97706",
                                "🟢 Safe (Unlikely to cut)": "#4F46E5",
                                "🟢 Safe (Too many typos to cut)": "#059669",
                            },
                            template=pt["template"],
                            height=350,
                        )
                        fig_simple_pie.update_layout(
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font=dict(color=pt["font_color"]),
                        )
                        st.plotly_chart(fig_simple_pie, width="stretch")

                    with col_s2:
                        st.subheader("🎯 Target Cutting Power")
                        st.markdown(
                            f"""
                            * **Cutting Strength:** **{m['on_target_score']}/100 ({m['on_target_tier']})**
                            * **Plain Meaning:** {m['on_target_summary']}
                            * **DNA Letter Balance (GC):** {gc_pct}% *(Ideal range: 40–60%)*
                            * **Grip Temperature (Tm):** {tm_est}°C
                            """
                        )
                        for b in m.get("on_target_bonuses", []):
                            st.caption(f"✅ {b}")
                        for p in m.get("on_target_penalties", []):
                            st.caption(f"⚠️ {p}")

                        st.markdown("##### 💉 Real-Body Medicine Readiness")
                        d_s1, d_s2 = st.columns(2)
                        with d_s1:
                            st.metric("Delivery Into Cells", f"{m.get('transduction_eff', 88.0)}%", delta="How well it enters tissue")
                            st.metric("Clinical Readiness", f"{m.get('fda_feasibility', 80.0)}/100", delta="Overall feasibility score")
                        with d_s2:
                            st.metric("DNA Accessibility", f"{m.get('chromatin_access', 85.0)}%", delta="How open the DNA is")
                            st.metric("Expected Lab/Body Edit", f"{m.get('effective_in_vivo_cutting', 70.0)}%", delta=f"{m.get('cell_type', 'Target Cells')[:22]}")

                    st.subheader("🚨 Priority Sites to Review")
                    danger_sites = df[df["Risk_Tier"] == "HIGH_RISK"]
                    if len(danger_sites) > 0:
                        for _, r in danger_sites.iterrows():
                            cut_pct = int(r["Hsu_Score"] * 100)
                            is_ontarget = r["Mismatches"] == 0
                            badge = "🎯 Intended Target Gene" if is_ontarget else "🚨 Dangerous Accidental Cut Site"
                            gene_txt = f" | Gene: **{r['Gene_Symbol']}** ({r['Genomic_Feature']})"
                            cancer_warn = " ⚠️ **[CRITICAL GENE AT RISK]**" if r.get("Is_Cancer_Hallmark", False) else ""
                            st.warning(
                                f"**{r['Chromosome']}, Position {r['Position']:,}** — **{badge}**{cancer_warn}\n\n"
                                f"* **Chance of Cutting:** **{cut_pct}%**\n"
                                f"* **Spelling Mistakes (Typos):** **{r['Mismatches']} letter difference(s)**{gene_txt}\n"
                                f"* **DNA Code:** `{r['Sequence']}`"
                            )
                    else:
                        st.success("🎉 Zero high-danger unintended sites found — your guide is well separated from risky look-alike genes!")

                    with st.expander("🗺️ **Where on the Chromosomes Do Matches Appear? (Simple Chromosome Map)**", expanded=False):
                        st.caption("Each colored dot shows a location along your DNA chromosomes where the guide found a match or near-match:")
                        fig_ideogram_s = build_karyotype_ideogram_plot(df, theme=theme_mode)
                        st.plotly_chart(fig_ideogram_s, width="stretch")
                else:
                    chart_col1, chart_col2 = st.columns([2, 1])

                    with chart_col1:
                        st.subheader("Genome-Wide Cleavage Probability (Manhattan Plot)")
                        fig_manhattan = px.scatter(
                            df,
                            x="Position",
                            y="Hsu_Score",
                            color="Risk_Tier",
                            color_discrete_map={
                                "HIGH_RISK": "#E11D48",
                                "MODERATE_RISK": "#D97706",
                                "LOW_RISK": "#4F46E5",
                                "BENIGN": "#64748B",
                            },
                            hover_data=[
                                "Chromosome", "Position", "Strand", "Bulge_Type", "Gene_Symbol",
                                "Genomic_Feature", "Mismatches", "Hsu_Score", "CFD_Score",
                            ],
                            labels={
                                "Hsu_Score": "Hsu-Zhang Cleavage Probability",
                                "Position": "Genomic Coordinate (bp)",
                            },
                            template=pt["template"],
                            height=380,
                        )
                        fig_manhattan.update_traces(marker=dict(size=10, line=dict(width=1, color="#FFFFFF")))
                        fig_manhattan.update_layout(
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font=dict(color=pt["font_color"]),
                            xaxis=dict(gridcolor=pt["grid_color"]),
                            yaxis=dict(gridcolor=pt["grid_color"]),
                        )
                        st.plotly_chart(fig_manhattan, width="stretch")

                    with chart_col2:
                        st.subheader("Genomic Feature Distribution")
                        feat_counts = df["Genomic_Feature"].value_counts().reset_index()
                        feat_counts.columns = ["Genomic_Feature", "Count"]
                        fig_feat = px.pie(
                            feat_counts,
                            values="Count",
                            names="Genomic_Feature",
                            hole=0.55,
                            color_discrete_sequence=["#E11D48", "#D97706", "#4F46E5", "#059669"],
                            template=pt["template"],
                            height=380,
                        )
                        fig_feat.update_layout(
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font=dict(color=pt["font_color"]),
                        )
                        st.plotly_chart(fig_feat, width="stretch")

                    st.subheader("📐 Mismatch Distance & Strand Architecture")
                    dist_col1, dist_col2 = st.columns(2)
                    with dist_col1:
                        mm_strand_df = (
                            df.groupby(["Mismatches", "Strand"], as_index=False)
                            .size()
                            .rename(columns={"size": "Site_Count"})
                        )
                        fig_mm = px.bar(
                            mm_strand_df,
                            x="Mismatches",
                            y="Site_Count",
                            color="Strand",
                            barmode="group",
                            color_discrete_map={"(+)": "#4F46E5", "(-)": "#0D9488"},
                            labels={"Mismatches": "Mismatch Distance (bp)", "Site_Count": "Candidate Loci"},
                            title="Candidate Sites by Mismatch Count & Strand",
                            template=pt["template"],
                            height=300,
                        )
                        fig_mm.update_layout(
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font=dict(color=pt["font_color"]),
                            xaxis=dict(dtick=1, gridcolor=pt["grid_color"]),
                            yaxis=dict(gridcolor=pt["grid_color"]),
                        )
                        st.plotly_chart(fig_mm, width="stretch")

                    with dist_col2:
                        fig_conc = px.scatter(
                            df,
                            x="Hsu_Score",
                            y="CFD_Score",
                            color="Risk_Tier",
                            symbol="Strand" if "Strand" in df.columns else None,
                            color_discrete_map={
                                "HIGH_RISK": "#E11D48",
                                "MODERATE_RISK": "#D97706",
                                "LOW_RISK": "#4F46E5",
                                "BENIGN": "#64748B",
                            },
                            hover_data=["Chromosome", "Position", "Gene_Symbol", "Bulge_Type"],
                            labels={"Hsu_Score": "Hsu-Zhang Score", "CFD_Score": "Doench CFD Score"},
                            title="Hsu-Zhang vs. CFD Scoring Concordance",
                            template=pt["template"],
                            height=300,
                        )
                        fig_conc.update_traces(marker=dict(size=9, line=dict(width=1, color="#FFFFFF")))
                        fig_conc.update_layout(
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font=dict(color=pt["font_color"]),
                            xaxis=dict(range=[-0.03, 1.05], gridcolor=pt["grid_color"]),
                            yaxis=dict(range=[-0.03, 1.05], gridcolor=pt["grid_color"]),
                        )
                        st.plotly_chart(fig_conc, width="stretch")

                    # Spacer Positional Mismatch Frequency Profile
                    guide_ref = str(m.get("guide_used", raw_guide)).upper()
                    g_len = len(guide_ref)
                    is_5p = m.get("nuclease_pam_orient", "3_PRIME") == "5_PRIME"
                    pam_len_m = len(str(m.get("pam_used", "NGG")))
                    pos_counts = [0] * g_len
                    off_rows = df[df["Mismatches"] > 0] if "Mismatches" in df.columns else df.iloc[0:0]
                    for _, r_mm in off_rows.iterrows():
                        if r_mm.get("Bulge_Type", "NONE") != "NONE":
                            continue
                        loc_seq = str(r_mm.get("Sequence", "")).upper()
                        spacer = loc_seq[pam_len_m:pam_len_m + g_len] if is_5p else loc_seq[:g_len]
                        for i_pos in range(min(g_len, len(spacer))):
                            if spacer[i_pos] != guide_ref[i_pos]:
                                pos_counts[i_pos] += 1

                    if sum(pos_counts) > 0:
                        seed_s, seed_e = m.get("nuclease_seed_range", (11, 20))
                        pos_labels = [f"{i + 1}:{guide_ref[i]}" for i in range(g_len)]
                        bar_cols = [
                            "#E11D48" if seed_s <= (i + 1) <= seed_e else "#4F46E5"
                            for i in range(g_len)
                        ]
                        fig_mm_pos = px.bar(
                            x=pos_labels,
                            y=pos_counts,
                            labels={"x": "Protospacer Position (5' → 3')", "y": "Off-Target Mismatch Count"},
                            title=f"Mismatch Distribution Across Spacer (Seed Core: nt {seed_s}–{seed_e} Highlighted in Rose)",
                            template=pt["template"],
                            height=270,
                        )
                        fig_mm_pos.update_traces(marker_color=bar_cols)
                        fig_mm_pos.update_layout(
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font=dict(color=pt["font_color"]),
                            xaxis=dict(gridcolor=pt["grid_color"]),
                            yaxis=dict(gridcolor=pt["grid_color"]),
                            margin=dict(l=40, r=20, t=45, b=35),
                        )
                        st.plotly_chart(fig_mm_pos, width="stretch")

                    st.subheader("🎯 Guide On-Target Efficacy (Doench et al. Rule Set 2 Model)")
                    ot1, ot2, ot3 = st.columns([1, 1, 2])
                    with ot1:
                        st.metric("On-Target Score", f"{m['on_target_score']}/100", delta=m["on_target_tier"])
                    with ot2:
                        st.metric(
                            "Exonic Coding Disruptions",
                            f"{m['exonic_hits_count']}",
                            delta="High Consequence",
                            delta_color="inverse" if m["exonic_hits_count"] > 0 else "normal",
                        )
                    with ot3:
                        st.markdown(f"**Bioinformatic Summary:** {m['on_target_summary']}")
                        if m.get("on_target_bonuses"):
                            st.caption("✅ " + " | ".join(m["on_target_bonuses"]))
                        if m.get("on_target_penalties"):
                            st.caption("⚠️ " + " | ".join(m["on_target_penalties"]))

                    st.subheader("🚨 Priority Action: Highest Cleavage Risk Sites")
                    high_risks = (
                        df[(df["Hsu_Score"] >= 0.10) | (df["CFD_Score"] >= 0.10)]
                        .sort_values(by=["Hsu_Score", "CFD_Score"], ascending=False)
                        .head(4)
                    )
                    if len(high_risks) > 0:
                        for _, r in high_risks.iterrows():
                            risk_badge = "🔴 High Risk" if r["Hsu_Score"] >= 0.50 else "🟡 Moderate Risk"
                            cancer_flag = (
                                " | 🛡️ **[TUMOR SUPPRESSOR/ONCOGENE ALERT]**"
                                if r.get("Is_Cancer_Hallmark", False)
                                else ""
                            )
                            bulge_lbl = r.get("Bulge_Type", "NONE")
                            bulge_flag = f" | 🧬 **[{bulge_lbl}]**" if bulge_lbl != "NONE" else ""
                            st.warning(
                                f"**{r['Chromosome']}:{r['Position']:,} ({r['Strand']})** — "
                                f"{risk_badge} (Hsu: **{r['Hsu_Score']}** | CFD: **{r['CFD_Score']}**) | "
                                f"Gene: **{r['Gene_Symbol']}** ({r['Genomic_Feature']}){cancer_flag}{bulge_flag} | "
                                f"Locus: `{r['Sequence']}`"
                            )
                    else:
                        st.info("No high-risk off-target sites detected above score threshold 0.10.")

                    st.subheader("🧬 Whole-Genome Cytogenetic Ideogram (Hotspot Map)")
                    st.caption("Macroscopic chromosomal visualization mapping p-arm, centromere, and q-arm off-target hot zones:")
                    fig_ideogram = build_karyotype_ideogram_plot(df, theme=theme_mode)
                    st.plotly_chart(fig_ideogram, width="stretch")

                    st.subheader("💉 Preclinical In-Vivo Delivery & Patient Tissue Feasibility")
                    st.caption(
                        f"Simulating delivery kinetics in **{m.get('cell_type', 'Target Tissue')}** "
                        f"via **{m.get('delivery_modality', 'LNP')}**:"
                    )
                    d1, d2, d3, d4 = st.columns(4)
                    with d1:
                        st.metric("Transduction Uptake", f"{m.get('transduction_eff', 88.0)}%", delta="Target Tissue")
                    with d2:
                        st.metric("Chromatin Access", f"{m.get('chromatin_access', 85.0)}%", delta="Euchromatin")
                    with d3:
                        st.metric("In-Vivo Cutting Rate", f"{m.get('effective_in_vivo_cutting', 70.0)}%", delta="Net Tissue Potency")
                    with d4:
                        feas_score = m.get("fda_feasibility", 80.0)
                        feas_color = "normal" if feas_score >= 75 else ("off" if feas_score >= 50 else "inverse")
                        st.metric(
                            "🏛️ FDA IND Feasibility",
                            f"{feas_score}/100",
                            delta=m.get("feasibility_tier", "HIGH_FEASIBILITY"),
                            delta_color=feas_color,
                        )

                    st.markdown(f"**Regulatory Guidance:** {m.get('deliv_recommendation', 'Preclinical profile satisfactory.')}")
                    if m.get("deliv_advantages"):
                        st.caption("✅ " + " | ".join(m["deliv_advantages"][:2]))
                    if m.get("deliv_warnings"):
                        st.caption("⚠️ " + " | ".join(m["deliv_warnings"][:2]))

                    st.subheader(f"🧬 Endonuclease Architecture: {m.get('nuclease_name', 'SpCas9')}")
                    st.caption(f"Biophysical constraints & packaging parameters for **{m.get('nuclease_organism', 'CRISPR Nuclease')}**:")
                    np1, np2, np3, np4 = st.columns(4)
                    with np1:
                        st.metric("Cut Geometry", m.get("nuclease_cut", "BLUNT"), delta="Cleavage Type")
                    with np2:
                        st.metric("PAM Recognition", f"{m.get('pam_used', 'NGG')}", delta=f"{m.get('nuclease_pam_orient', '3_PRIME')} Orientation")
                    with np3:
                        aav_fit = m.get("nuclease_aav", False)
                        st.metric(
                            "AAV Packaging",
                            "✅ Single AAV" if aav_fit else "⚠️ Dual-AAV / LNP",
                            delta="<4.7 kb Capsid" if aav_fit else ">4.7 kb Requires LNP",
                            delta_color="normal" if aav_fit else "inverse",
                        )
                    with np4:
                        s_r = m.get("nuclease_seed_range", (11, 20))
                        st.metric("Seed Core", f"nt {s_r[0]}–{s_r[1]}", delta="Mismatch Critical")

                    st.markdown(f"**Cleavage Mechanism:** {m.get('nuclease_cleavage_desc', 'Double-stranded DNA break.')}")
                    if m.get("nuclease_advantages"):
                        st.caption("✅ " + " | ".join(m["nuclease_advantages"][:2]))
                    if m.get("nuclease_warnings"):
                        st.caption("⚠️ " + " | ".join(m["nuclease_warnings"][:2]))

                    with st.expander("⚖️ **Cross-Nuclease Specificity & AAV Packaging Comparison**", expanded=False):
                        st.caption(
                            "Projects how your scanned off-target burden and on-target efficiency scale across all 7 GeneWeaver endonucleases:"
                        )
                        nuc_rows = []
                        off_df = df[df["Mismatches"] > 0] if "Mismatches" in df.columns else df.iloc[0:0]
                        for n_id, n_prof in get_supported_nucleases().items():
                            n_guide = normalize_guide_for_nuclease(raw_guide, n_id)
                            n_ot = evaluate_on_target_efficiency(n_guide, n_prof.canonical_pam, nuclease_id=n_id)
                            scaled_burden = sum(
                                apply_nuclease_fidelity(
                                    float(r["Hsu_Score"]),
                                    int(r["Mismatches"]),
                                    nuclease_id=n_id,
                                    bulge_type=str(r.get("Bulge_Type", "NONE")),
                                )
                                for _, r in off_df.iterrows()
                            )
                            nuc_rows.append({
                                "Nuclease": n_prof.name,
                                "PAM": f"{n_prof.canonical_pam} ({n_prof.pam_orientation})",
                                "On-Target": n_ot.score,
                                "Projected Off-Target Burden": round(scaled_burden, 3),
                                "Specificity Mult": f"{n_prof.specificity_multiplier:.2f}x",
                                "Single AAV": "✅ Yes" if n_prof.aav_packageable else "LNP / Dual-AAV",
                            })
                        nuc_cmp_df = pd.DataFrame(nuc_rows)
                        fig_nuc = go.Figure(data=[
                            go.Bar(
                                name="On-Target Score",
                                x=nuc_cmp_df["Nuclease"],
                                y=nuc_cmp_df["On-Target"],
                                marker_color="#4F46E5",
                            ),
                            go.Bar(
                                name="Scaled Off-Target Burden (x10)",
                                x=nuc_cmp_df["Nuclease"],
                                y=(nuc_cmp_df["Projected Off-Target Burden"] * 10.0).round(2),
                                marker_color="#E11D48",
                            ),
                        ])
                        fig_nuc.update_layout(
                            barmode="group",
                            title="Cross-Nuclease On-Target Potency vs. Scaled Off-Target Risk",
                            template=pt["template"],
                            paper_bgcolor=pt["paper_bgcolor"],
                            plot_bgcolor=pt["plot_bgcolor"],
                            font=dict(color=pt["font_color"]),
                            height=270,
                            margin=dict(l=40, r=20, t=45, b=40),
                            yaxis=dict(gridcolor=pt["grid_color"]),
                        )
                        st.plotly_chart(fig_nuc, width="stretch")
                        st.dataframe(nuc_cmp_df, width="stretch", hide_index=True)
        else:
            st.markdown(
                f"""
                <div class="glass-card" style="padding: 32px; text-align: center;">
                    <h2 style="margin-bottom: 8px;">⚡ Ready to Execute Whole-Genome Alignment Scan</h2>
                    <p style="max-width: 640px; margin: 0 auto 20px auto; line-height: 1.6;">
                        Targeted to <strong>{st.session_state.selected_disease_name}</strong> with lead spacer
                        <code>{raw_guide}</code> ({curr_nuc.name}).
                    </p>
                    <div class="feature-mini-grid">
                        <div class="feature-mini-card">
                            <div class="feature-mini-title">🚀 Fast Alignment</div>
                            <div class="feature-mini-desc">2-bit binary genomic compression with streaming kernels.</div>
                        </div>
                        <div class="feature-mini-card">
                            <div class="feature-mini-title">🎛️ Epigenetic Tuning</div>
                            <div class="feature-mini-desc">CRISPRa / CRISPRi gene control without DNA breaks.</div>
                        </div>
                        <div class="feature-mini-card">
                            <div class="feature-mini-title">✂️ Dual-Guide Excision</div>
                            <div class="feature-mini-desc">Exon skipping &amp; virtual agarose gel electrophoresis.</div>
                        </div>
                        <div class="feature-mini-card">
                            <div class="feature-mini-title">🩺 Patient Variant Audit</div>
                            <div class="feature-mini-desc">Detect PAM destruction and de-novo off-targets in VCFs.</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _, col_c2, _ = st.columns([1, 2, 1])
            with col_c2:
                if st.button("🚀 Execute Whole-Genome Alignment Scan Now", type="primary", width="stretch", key="main_run_btn"):
                    st.session_state.trigger_scan = True
                    st.rerun()

    with sub_table:
        if st.session_state.scan_completed and st.session_state.df_hits is not None:
            df = st.session_state.df_hits
            if len(df) == 0:
                st.success("🎉 **Zero Off-Target Mutations Detected!** No candidates matching tolerance thresholds.")
            else:
                st.subheader("📋 Detected DNA Cut Sites" if is_simple else "Filter and Search Discovered Candidates")
                render_simple_guide(
                    is_simple,
                    "How to Read This DNA Match Table",
                    "Every row is a place in the DNA that resembles your target address.",
                    bullets=[
                        "<strong>0 (Exact Target)</strong> is the intended disease gene you want to edit.",
                        "<strong>2–4 typos</strong> in red (High Danger) should be avoided — use <strong>✨ Optimizer</strong> to swap to a safer guide.",
                    ],
                )

                fcol1, fcol2, fcol3, fcol4 = st.columns(4)
                with fcol1:
                    tier_filter = st.multiselect(
                        "Filter by Safety Risk" if is_simple else "Filter by Risk Tier",
                        options=["HIGH_RISK", "MODERATE_RISK", "LOW_RISK", "BENIGN"],
                        default=["HIGH_RISK", "MODERATE_RISK", "LOW_RISK", "BENIGN"],
                    )
                with fcol2:
                    feat_options = list(df["Genomic_Feature"].unique()) if "Genomic_Feature" in df.columns else []
                    feat_filter = st.multiselect(
                        "Genomic Feature",
                        options=feat_options,
                        default=feat_options,
                    )
                with fcol3:
                    max_m_filter = st.slider(
                        "Max Spelling Mistakes" if is_simple else "Filter Max Mismatches",
                        0, max_mismatches, max_mismatches,
                    )
                with fcol4:
                    search_query = st.text_input("Search Coordinates / Genes", "")

                filtered_df = (
                    df[df["Risk_Tier"].isin(tier_filter) & (df["Mismatches"] <= max_m_filter)]
                    if "Risk_Tier" in df.columns
                    else df
                )
                if feat_filter and "Genomic_Feature" in filtered_df.columns:
                    filtered_df = filtered_df[filtered_df["Genomic_Feature"].isin(feat_filter)]
                if search_query and len(filtered_df) > 0:
                    filtered_df = filtered_df[
                        filtered_df["Chromosome"].str.contains(search_query, case=False)
                        | filtered_df["Sequence"].str.contains(search_query, case=False)
                        | filtered_df["Gene_Symbol"].str.contains(search_query, case=False)
                        | filtered_df["Position"].astype(str).str.contains(search_query)
                    ]

                plus_n = int((filtered_df["Strand"] == "(+)").sum()) if "Strand" in filtered_df.columns else 0
                minus_n = int((filtered_df["Strand"] == "(-)").sum()) if "Strand" in filtered_df.columns else 0
                bulge_n = (
                    int((filtered_df["Bulge_Type"].fillna("NONE") != "NONE").sum())
                    if "Bulge_Type" in filtered_df.columns
                    else 0
                )
                cap_c1, cap_c2 = st.columns([3, 1])
                with cap_c1:
                    st.caption(
                        f"Showing **{len(filtered_df):,}** of **{len(df):,}** candidate sites · "
                        f"Sense `(+)` **{plus_n}** · Antisense `(-)` **{minus_n}** · Bulges **{bulge_n}**"
                    )
                with cap_c2:
                    st.download_button(
                        label="📥 Export Filtered CSV",
                        data=filtered_df.to_csv(index=False),
                        file_name=f"geneweaver_filtered_{st.session_state.metrics.get('guide_used', 'guide')}.csv",
                        mime="text/csv",
                        width="stretch",
                        key="dl_filtered_table_csv",
                    )

                if is_simple:
                    display_df = pd.DataFrame({
                        "Location": filtered_df["Chromosome"] + " : " + filtered_df["Position"].astype(str) + " " + filtered_df["Strand"],
                        "Gene / Feature": filtered_df["Gene_Symbol"] + " (" + filtered_df["Genomic_Feature"] + ")",
                        "Safety Status": filtered_df["Risk_Tier"].map({
                            "HIGH_RISK": "🔴 High Danger",
                            "MODERATE_RISK": "🟡 Possible Cut",
                            "LOW_RISK": "🟢 Safe (Unlikely)",
                            "BENIGN": "🟢 Safe (No Cut)",
                        }),
                        "Spelling Mistakes": filtered_df.apply(
                            lambda row: (
                                f"{row['Mismatches']} typo{'s' if row['Mismatches'] != 1 else ''}"
                                + (f" ({row['Bulge_Type']})" if row.get("Bulge_Type", "NONE") != "NONE" else "")
                            ) if row["Mismatches"] > 0 else "0 (Exact Target)",
                            axis=1,
                        ),
                        "Cut Probability": (filtered_df["Hsu_Score"] * 100).round(1).astype(str) + "%",
                        "DNA Sequence": filtered_df["Sequence"],
                    })
                    st.dataframe(display_df, width="stretch", hide_index=True)
                else:
                    st.dataframe(
                        filtered_df.sort_values(by="Hsu_Score", ascending=False),
                        width="stretch",
                        hide_index=True,
                    )
        else:
            st.info("Run a scan to view tabular candidate data.")
