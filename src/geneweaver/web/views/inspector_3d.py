"""
Workspace 2: DNA Mismatch Spell-Checker, PCR Primers & 3D Macromolecular Cas9 Viewer.
"""

import html
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from geneweaver.biology.cloning_designer import (
    calculate_rnp_formulation,
    design_cloning_oligos,
    get_supported_cloning_vectors,
)
from geneweaver.biology.primer import design_validation_primers, extract_flanking_from_fasta
from geneweaver.web.structure_viewer import generate_3dmol_html
from geneweaver.web.styles import render_simple_guide


def render_inspector_3d_workspace(is_simple: bool, is_light: bool) -> None:
    """Renders Workspace 2: Base-by-Base Mismatch Inspector, PCR Primers & 3D Cas9 Pocket."""
    theme_mode = "light" if is_light else "dark"

    if st.session_state.scan_completed and st.session_state.df_hits is not None and len(st.session_state.df_hits) > 0:
        df = st.session_state.df_hits
        st.subheader(
            "🔍 Visual DNA Spell-Checker & 3D Scissors Model"
            if is_simple
            else "Base-by-Base Nucleotide Mismatch, PCR Primers & 3D Structural Pocket"
        )
        render_simple_guide(
            is_simple,
            "DNA Letter-by-Letter Spell-Checker",
            "Compare your 20-letter guide against any matched DNA spot in the genome.",
            bullets=[
                "<strong>Green letters (✓):</strong> Exact DNA match — the CRISPR scissors grip tightly here.",
                "<strong>Red letters (✕):</strong> Typos/differences — typos near the right side (letters 11–20) usually block accidental cuts.",
                "<strong>Purple letters (PAM):</strong> Required safety lock sequence sitting next to the target.",
            ],
        )

        # Accessible Legend Card (Icon + Text + Color, never color alone)
        st.markdown(
            """
            <div class="glass-card" style="padding: 12px 18px; display: flex; align-items: center; gap: 18px; flex-wrap: wrap;">
                <strong style="color: var(--text-muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em;">
                    Nucleotide Key:
                </strong>
                <span style="display: inline-flex; align-items: center; gap: 7px;">
                    <span class="base-tile match-tile">A</span>
                    <strong style="color: var(--tile-match-fg);">✓ Match</strong>
                    <span style="color: var(--text-muted); font-size: 0.84rem;">(Target Alignment)</span>
                </span>
                <span style="display: inline-flex; align-items: center; gap: 7px;">
                    <span class="base-tile mismatch-tile">G</span>
                    <strong style="color: var(--tile-mismatch-fg);">✕ Mismatch</strong>
                    <span style="color: var(--text-muted); font-size: 0.84rem;">(Binding Penalty)</span>
                </span>
                <span style="display: inline-flex; align-items: center; gap: 7px;">
                    <span class="base-tile pam-tile">AGG</span>
                    <strong style="color: var(--tile-pam-fg);">🔒 PAM Lock</strong>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        def format_locus_option(i: int) -> str:
            row_i = df.iloc[i]
            m_count = row_i["Mismatches"]
            strand_lbl = row_i.get("Strand", "(+)")
            bulge_lbl = row_i.get("Bulge_Type", "NONE")
            bulge_tag = f" | {bulge_lbl}" if bulge_lbl != "NONE" else ""
            gene_tag = f"[{row_i.get('Gene_Symbol', 'Locus')}]"
            if is_simple:
                if m_count == 0 and bulge_lbl == "NONE":
                    return f"Site #{i+1}: Pos {row_i['Position']:,} {strand_lbl} {gene_tag} — 🎯 Exact Match (Intended Target)"
                if row_i["Risk_Tier"] == "HIGH_RISK":
                    return f"Site #{i+1}: Pos {row_i['Position']:,} {strand_lbl} {gene_tag} — 🚨 High Danger ({m_count} typo{bulge_tag}, {int(row_i['Hsu_Score']*100)}% cut chance)"
                if row_i["Risk_Tier"] == "MODERATE_RISK":
                    return f"Site #{i+1}: Pos {row_i['Position']:,} {strand_lbl} {gene_tag} — 🟡 Warning ({m_count} typo{bulge_tag}, {int(row_i['Hsu_Score']*100)}% cut chance)"
                return f"Site #{i+1}: Pos {row_i['Position']:,} {strand_lbl} {gene_tag} — 🟢 Safe ({m_count} typos{bulge_tag}, won't cut)"
            return (
                f"#{i+1}: {row_i['Chromosome']}:{row_i['Position']:,} {strand_lbl} | "
                f"Gene: {row_i.get('Gene_Symbol', 'N/A')} ({row_i.get('Genomic_Feature', 'N/A')}) | "
                f"Mismatches: {m_count}{bulge_tag} | Hsu: {row_i['Hsu_Score']}"
            )

        selected_idx = st.selectbox(
            "Select DNA Location to Inspect:" if is_simple else "Select Candidate Off-Target Locus to Inspect:",
            options=list(range(len(df))),
            format_func=format_locus_option,
        )

        row = df.iloc[selected_idx]
        target_g = st.session_state.metrics["guide_used"]
        locus_s = row["Sequence"]
        bulge_type = row.get("Bulge_Type", "NONE")

        guide_tiles = ""
        locus_tiles = ""
        mismatch_positions = []
        g_len = len(target_g)
        is_5prime = st.session_state.metrics.get("nuclease_pam_orient", "3_PRIME") == "5_PRIME"
        pam_str = st.session_state.metrics.get("pam_used", "NGG")
        nuc_pam_len = len(pam_str)

        if bulge_type != "NONE":
            from geneweaver.baseline.cpu_aligner import _find_best_1nt_bulge
            locus_pam = locus_s[:nuc_pam_len] if is_5prime else locus_s[-nuc_pam_len:]
            raw_loc_g = locus_s[nuc_pam_len:] if is_5prime else locus_s[:-nuc_pam_len]
            _, locus_guide = _find_best_1nt_bulge(target_g, raw_loc_g, bulge_type, max_mismatches=6)
            if not locus_guide:
                locus_guide = (raw_loc_g + "A" * g_len)[:g_len]
        elif is_5prime:
            locus_pam = locus_s[:nuc_pam_len] if len(locus_s) >= nuc_pam_len else pam_str
            locus_guide = locus_s[nuc_pam_len:nuc_pam_len + g_len] if len(locus_s) >= nuc_pam_len + g_len else locus_s
        else:
            locus_guide = locus_s[:g_len]
            locus_pam = locus_s[g_len:g_len + nuc_pam_len] if len(locus_s) >= g_len + nuc_pam_len else pam_str

        for idx in range(g_len):
            t_char = target_g[idx] if idx < len(target_g) else "N"
            l_char = locus_guide[idx] if idx < len(locus_guide) else "N"
            pos_num = idx + 1
            guide_tiles += f"<span class='base-tile match-tile'>{t_char}<sub>{pos_num}</sub></span>"
            if t_char == l_char:
                locus_tiles += f"<span class='base-tile match-tile'>{l_char}<sub>✓</sub></span>"
            else:
                mismatch_positions.append(pos_num)
                locus_tiles += f"<span class='base-tile mismatch-tile'>{l_char}<sub>✕</sub></span>"

        pam_tile_guide = f"<span class='base-tile pam-tile'>{pam_str}<sub>PAM</sub></span>"
        pam_tile_locus = f"<span class='base-tile pam-tile'>{locus_pam}<sub>PAM</sub></span>"

        if is_5prime:
            guide_tiles = f"{pam_tile_guide} &nbsp; {guide_tiles}"
            locus_tiles = f"{pam_tile_locus} &nbsp; {locus_tiles}"
        else:
            guide_tiles += f" &nbsp; {pam_tile_guide}"
            locus_tiles += f" &nbsp; {pam_tile_locus}"

        st.markdown(
            f"""
            <div class="seq-card">
                <div style="margin-bottom: 10px; white-space: nowrap;">
                    <span class="seq-row-label">Target Guide:</span> {guide_tiles}
                </div>
                <div style="white-space: nowrap;">
                    <span class="seq-row-label">Patient DNA:</span> {locus_tiles}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="explainer-box">
                <h4 style="margin: 0 0 8px 0; color: var(--primary-indigo-fg);">🏛️ Genomic Context &amp; Gene Annotation</h4>
                <span class="gene-badge badge-exon">{row.get('Genomic_Feature', 'Exon')}</span> &nbsp;
                <strong>Gene:</strong> <code>{row.get('Gene_Symbol', 'N/A')}</code> &nbsp;|&nbsp;
                <strong>Strand:</strong> <code>{row.get('Strand', '(+)')}</code> &nbsp;|&nbsp;
                <strong>Bulge:</strong> <code>{bulge_type}</code> &nbsp;|&nbsp;
                <strong>Source:</strong> <code>{row.get('Annotation_Source', 'Curated / Heuristic')}</code> &nbsp;|&nbsp;
                <strong>Clinical Impact:</strong> <code>{row.get('Clinical_Consequence', 'N/A')}</code><br/>
                <span style="color: var(--text-secondary); font-size: 0.9rem; display: inline-block; margin-top: 6px;">
                    {row.get('Gene_Description', '')}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        n_s_start, n_s_end = st.session_state.metrics.get("nuclease_seed_range", (11, 20))
        n_name = st.session_state.metrics.get("nuclease_name", "SpCas9")

        if is_simple:
            if row["Mismatches"] == 0:
                st.success(
                    f"🎯 **This is your exact target gene!** All {g_len} letters match perfectly. "
                    f"{n_name} will bind with 100% affinity and make the intended therapeutic cut here."
                )
            else:
                has_seed_mistake = any(n_s_start <= p <= n_s_end for p in mismatch_positions)
                has_distal_mistake = any(p < n_s_start or p > n_s_end for p in mismatch_positions)

                if has_seed_mistake and not has_distal_mistake:
                    st.info(
                        f"🛡️ **Spelling mistake at letter #{mismatch_positions} (Seed Core):** "
                        f"Because this typo is inside the critical seed zone (letters {n_s_start}–{n_s_end}), "
                        f"it disrupts {n_name} cleavage, dropping cut chance to **{int(row['Hsu_Score']*100)}%**."
                    )
                elif has_distal_mistake and not has_seed_mistake:
                    st.warning(
                        f"⚠️ **Spelling mistake at letter #{mismatch_positions} (Distal Zone):** "
                        f"Because this typo is outside the core seed, the scissors can still latch on "
                        f"with **{int(row['Hsu_Score']*100)}% probability**."
                    )
                else:
                    st.info(
                        f"🛡️ **Multiple spelling mistakes at letters #{mismatch_positions}:** "
                        f"With multiple typos spread across the sequence, {n_name} struggles to bind "
                        f"(**{int(row['Hsu_Score']*100)}% chance**)."
                    )
        else:
            n_desc = st.session_state.metrics.get("nuclease_cleavage_desc", "Blunt double-strand break.")
            n_cut = st.session_state.metrics.get("nuclease_cut", "BLUNT")
            aav_str = "Single AAV (<4.7 kb)" if st.session_state.metrics.get("nuclease_aav", False) else "Dual-AAV / LNP"
            st.markdown(
                f"""
                <div class="glass-card" style="padding: 14px 18px; font-size: 0.9rem;">
                    <span class="arrow-indicator">✂️ {n_name} Cleavage Architecture:</span>
                    <span style="color: var(--text-secondary);">{n_desc}</span><br/>
                    <strong>Seed Region (Positions {n_s_start}–{n_s_end}):</strong> Intolerant to mismatches; disrupts R-loop propagation.<br/>
                    <strong>Break Geometry:</strong> <code>{n_cut}</code> · <strong>Vector Compatibility:</strong> <code>{aav_str}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander(
            "🔬 **Lab Verification Tool: Starter DNA Pieces (PCR Primers)**"
            if is_simple
            else "🔬 **Wet-Lab Experimental Validation: Automated PCR Primer Designer**",
            expanded=True,
        ):
            st.caption(
                "Short DNA starter pairs scientists order to copy this exact DNA region in the lab and check if CRISPR made the edit:"
                if is_simple
                else "Matched PCR primer pair to amplify this specific genomic locus for T7E1 cleavage assay or deep NGS amplicon sequencing:"
            )
            m_cur = st.session_state.get("metrics") or {}
            up_flank, down_flank = extract_flanking_from_fasta(
                fasta_path=m_cur.get("fasta_target_path", ""),
                chrom_name=str(row["Chromosome"]),
                cut_pos=int(row["Position"]),
                locus_len=len(str(row["Sequence"])),
                coord_offset=int(m_cur.get("coord_offset", 0)),
            )
            primer_set = design_validation_primers(
                row["Chromosome"],
                int(row["Position"]),
                row["Sequence"],
                flanking_upstream=up_flank,
                flanking_downstream=down_flank,
            )

            pcol1, pcol2 = st.columns(2)
            with pcol1:
                st.markdown("**Forward Primer (5' → 3'):**")
                st.code(primer_set.forward_primer, language="text")
                st.caption(
                    f"Tm: `{primer_set.forward_tm}°C` · GC: `{primer_set.forward_gc}%` · "
                    f"3' Clamp: `{'✓' if primer_set.forward_gc_clamp else 'Weak'}`"
                )
            with pcol2:
                st.markdown("**Reverse Primer (5' → 3'):**")
                st.code(primer_set.reverse_primer, language="text")
                st.caption(
                    f"Tm: `{primer_set.reverse_tm}°C` · GC: `{primer_set.reverse_gc}%` · "
                    f"3' Clamp: `{'✓' if primer_set.reverse_gc_clamp else 'Weak'}`"
                )

            st.markdown(
                f"""
                <div class="qc-pill-row">
                    <span class="qc-pill">🧬 Source: <strong>{primer_set.flanking_source}</strong></span>
                    <span class="qc-pill">📏 Amplicon: <strong>{primer_set.amplicon_length_bp} bp</strong></span>
                    <span class="qc-pill">🌡️ Tm Δ: <strong>{primer_set.tm_delta_c}°C</strong></span>
                    <span class="qc-pill">🔗 Dimer Risk: <strong>{primer_set.self_dimer_risk}</strong></span>
                    <span class="qc-pill">🏅 QC Tier: <strong>{primer_set.primer_quality_tier}</strong></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Thermal Cycling Conditions (Standard Q5 / Phusion Polymerase):**")
            pcr_df = pd.DataFrame(list(primer_set.pcr_protocol.items()), columns=["Step", "Condition"])
            st.table(pcr_df)

        with st.expander(
            "🧬 **Lab Order Ready: Cloning DNA Oligos & RNP Mix Recipe**"
            if is_simple
            else "🧬 **Wet-Lab sgRNA Cloning Oligo Duplex & RNP Formulation Calculator**",
            expanded=False,
        ):
            st.caption(
                "Ready-to-order DNA strands to insert your guide into standard lab plasmids, plus the exact liquid recipe for mixing Cas9 protein and guide RNA:"
                if is_simple
                else "Generates Golden-Gate annealing oligos (with U6 5'-G rule & restriction site QC), T7 IVT primers, and molar-balanced RNP complexing recipes."
            )
            cl_vectors = get_supported_cloning_vectors()
            active_nuc_id = st.session_state.metrics.get("nuclease_id", "sp_cas9")
            dflt_vec = "cas12a_py010_bsmbi" if active_nuc_id in ("cas12a_cpf1", "cas_mini") else "lenticrisprv2_bsmbi"
            vec_keys = list(cl_vectors.keys())

            oc1, oc2, oc3 = st.columns([1.6, 0.8, 0.8])
            with oc1:
                sel_vec = st.selectbox(
                    "Cloning Vector / IVT System",
                    options=vec_keys,
                    index=vec_keys.index(dflt_vec),
                    format_func=lambda k: str(cl_vectors[k]["name"]),
                    key="insp_cloning_vec_select",
                )
            with oc2:
                enforce_g = st.toggle("U6 5'-G Rule", value=True, key="insp_u6_g_toggle")
            with oc3:
                rnp_rxns = st.number_input("RNP Reactions", min_value=1, max_value=96, value=4, step=1, key="insp_rnp_rxns")

            try:
                oligo_res = design_cloning_oligos(
                    guide_seq=target_g,
                    vector_id=sel_vec,
                    nuclease_id=active_nuc_id,
                    enforce_u6_g=enforce_g,
                )
                rnp_res = calculate_rnp_formulation(
                    nuclease_id=active_nuc_id,
                    reaction_count=int(rnp_rxns),
                )

                qc_badge = "✅ Cloning Clean" if oligo_res.cloning_compatible else "⚠️ Restriction/Pol-III Hazard"
                st.markdown(
                    f"""
                    <div class="oligo-duplex-card">
                        <div><strong>5' Sense ({oligo_res.sense_length_nt} nt):</strong> <code>{html.escape(oligo_res.sense_oligo_5to3)}</code></div>
                        <div><strong>5' Antisense ({oligo_res.antisense_length_nt} nt):</strong> <code>{html.escape(oligo_res.antisense_oligo_5to3)}</code></div>
                    </div>
                    <div class="qc-pill-row">
                        <span class="qc-pill">✂️ Enzyme: <strong>{html.escape(oligo_res.restriction_enzyme)}</strong></span>
                        <span class="qc-pill">🧬 U6 5'-G Added: <strong>{'Yes' if oligo_res.u6_5prime_g_prepended else 'No'}</strong></span>
                        <span class="qc-pill">🧪 QC Status: <strong>{qc_badge}</strong></span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for w_ol in oligo_res.warnings:
                    st.warning(f"⚠️ {w_ol}")

                rm1, rm2, rm3, rm4 = st.columns(4)
                with rm1:
                    st.metric("Cas Protein (20 uM)", f"{rnp_res.cas_protein_ul} uL", delta=f"{rnp_res.cas_mass_ug} ug")
                with rm2:
                    st.metric("sgRNA (100 uM)", f"{rnp_res.sgrna_ul} uL", delta=f"{rnp_res.sgrna_mass_ug} ug")
                with rm3:
                    st.metric("10x Cas Buffer", f"{rnp_res.buffer_10x_ul} uL", delta=f"{rnp_res.reaction_count} rxns")
                with rm4:
                    st.metric("Nuclease-Free H2O", f"{rnp_res.water_ul} uL", delta=f"Total {rnp_res.total_mix_ul} uL")

                st.download_button(
                    "📥 Download Oligo & RNP Sheet (.csv)",
                    data=pd.DataFrame([{
                        "Guide_Seq": oligo_res.guide_seq,
                        "Vector": oligo_res.vector_name,
                        "Sense_Oligo_5to3": oligo_res.sense_oligo_5to3,
                        "Antisense_Oligo_5to3": oligo_res.antisense_oligo_5to3,
                        "Cloning_Clean": oligo_res.cloning_compatible,
                        "RNP_Reactions": rnp_res.reaction_count,
                        "Cas_uL": rnp_res.cas_protein_ul,
                        "sgRNA_uL": rnp_res.sgrna_ul,
                        "Buffer_10x_uL": rnp_res.buffer_10x_ul,
                        "Water_uL": rnp_res.water_ul,
                    }]).to_csv(index=False).encode("utf-8"),
                    file_name=f"geneweaver_cloning_oligos_{oligo_res.guide_seq[:10]}.csv",
                    mime="text/csv",
                    key="dl_insp_cloning_csv",
                )
            except ValueError as exc:
                st.info(f"Cloning oligo preview unavailable for current spacer: {exc}")

        with st.expander(
            "🧬 **Interactive 3D Picture of the CRISPR Scissors Cutting DNA**"
            if is_simple
            else f"🧬 **3D Macromolecular {n_name} Cleavage Pocket Viewer**",
            expanded=True,
        ):
            st.caption(
                f"Drag to rotate and scroll to zoom! This 3D molecule shows {n_name} holding your DNA guide inside its cutting pocket."
                if is_simple
                else f"Interactive WebGL 3D model of the {n_name} ribonucleoprotein complex showing steric mismatch clashes inside the catalytic pocket:"
            )
            mol_html = generate_3dmol_html(
                target_guide=target_g,
                locus_seq=locus_s,
                mismatch_positions=mismatch_positions,
                height=520,
                theme=theme_mode,
                nuclease_id=st.session_state.metrics.get("nuclease_id", "sp_cas9"),
                nuclease_name=n_name,
            )
            components.html(mol_html, height=530)

    elif st.session_state.scan_completed:
        st.info("Zero off-target mutations detected to inspect. Target sequence is 100% specific in this genomic region!")
    else:
        st.info("Run an alignment scan to inspect nucleotide mismatches and the 3D cleavage pocket.")
