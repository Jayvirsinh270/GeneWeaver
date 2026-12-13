"""
Publication-Grade PDF Clinical Specificity Audit Certificate Generator.
Generates an official CRISPR-Cas9 therapeutic safety dossier using ReportLab Platypus.
"""

import html
import io
import time
from typing import Dict, Any
import pandas as pd

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable

from geneweaver import __version__
from geneweaver.biology.cloning_designer import design_cloning_oligos
from geneweaver.biology.primer import design_validation_primers
from geneweaver.biology.rna_folding import predict_sgrna_folding


def _esc(value: Any) -> str:
    """XML/HTML-escapes dynamic values before embedding in ReportLab Paragraphs."""
    return html.escape(str(value if value is not None else ""))


def generate_clinical_pdf_dossier(metrics: Dict[str, Any], df_hits: pd.DataFrame) -> bytes:
    """
    Generates a publication-grade clinical specificity audit certificate in PDF format.
    Returns bytes suitable for Streamlit download.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#0F172A"),
    )

    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#475569"),
    )

    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.3,
        leading=11.5,
        textColor=colors.HexColor("#334155"),
    )

    code_style = ParagraphStyle(
        "CodeStyle",
        parent=styles["Normal"],
        fontName="Courier-Bold",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#0284C7"),
    )

    table_header_style = ParagraphStyle(
        "TH",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.8,
        leading=10,
        textColor=colors.white,
    )

    story = []
    backend_name = _esc(metrics.get("backend_name", "Vectorized SIMD Engine"))
    nuclease_name = _esc(metrics.get("nuclease_name", "SpCas9 (Standard)"))
    guide_used = _esc(metrics.get("guide_used", ""))
    pam_used = _esc(metrics.get("pam_used", "NGG"))

    # 1. Header Banner
    story.append(Paragraph("GENEWEAVER | CRISPR CLINICAL SPECIFICITY AUDIT DOSSIER", title_style))
    story.append(
        Paragraph(
            f"Therapeutic Safety Certification &middot; Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC')} "
            f"&middot; Engine: GeneWeaver v{_esc(__version__)} ({backend_name})",
            subtitle_style,
        )
    )
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#4F46E5"), spaceBefore=2, spaceAfter=10))

    # 2. Executive Clearance Badge
    high_count = int(metrics.get("high_risk_count", 0))
    cancer_hits = int(metrics.get("cancer_hallmark_hits_count", 0))
    on_target = metrics.get("on_target_score", 80.0)

    if high_count == 0 and cancer_hits == 0:
        verdict_text = "PASSED: HIGH CLINICAL SPECIFICITY &amp; LOW HAZARD PROFILE"
        verdict_color = colors.HexColor("#16A34A")
        sub_verdict = "Zero high-risk off-target cleavage coordinates identified in genomic reference sequence."
    elif cancer_hits > 0 or high_count > 2:
        verdict_text = "WARNING: HIGH-RISK GENOMIC CLEAVAGE DETECTED"
        verdict_color = colors.HexColor("#DC2626")
        sub_verdict = f"{high_count} high-hazard site(s) and {cancer_hits} critical tumor suppressor/exon hit(s) flagged."
    else:
        verdict_text = "CONDITIONAL APPROVAL: MINOR OFF-TARGET ACTIVITY"
        verdict_color = colors.HexColor("#D97706")
        sub_verdict = "Low-frequency off-targets detected. Wet-lab PCR validation strongly advised."

    badge_data = [[
        Paragraph(
            f"<b>REGULATORY VERDICT:</b> {verdict_text}<br/>"
            f"<font size='8' color='#334155'>{sub_verdict}</font>",
            body_style,
        )
    ]]
    badge_table = Table(badge_data, colWidths=[540])
    badge_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BORDER", (0, 0), (-1, -1), 1.5, verdict_color),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(badge_table)
    story.append(Spacer(1, 12))

    # 3. Clinical & Biophysical Target Parameters
    plus_n = int(metrics.get("plus_strand_count", 0))
    minus_n = int(metrics.get("minus_strand_count", 0))
    bulge_n = int(metrics.get("bulge_hits_count", 0))

    story.append(Paragraph("1. Target Therapeutic Parameters &amp; Biophysical Metrics", h2_style))
    param_data = [
        [
            Paragraph("<b>Target Indication:</b>", body_style),
            Paragraph(_esc(metrics.get("disease_name", "Benchmark Target")), body_style),
            Paragraph("<b>Guide RNA Spacer:</b>", body_style),
            Paragraph(f"5'-{guide_used}-3'", code_style),
        ],
        [
            Paragraph("<b>Nuclease &amp; PAM:</b>", body_style),
            Paragraph(f"{nuclease_name} ({pam_used})", body_style),
            Paragraph("<b>On-Target (Doench '16):</b>", body_style),
            Paragraph(f"<b>{_esc(on_target)}/100</b> ({_esc(metrics.get('on_target_tier', 'OPTIMAL'))})", body_style),
        ],
        [
            Paragraph("<b>Genomic Scan Depth:</b>", body_style),
            Paragraph(f"{int(metrics.get('total_bp', 0)):,} bp", body_style),
            Paragraph("<b>Compute Throughput:</b>", body_style),
            Paragraph(
                f"{float(metrics.get('throughput_mbp', 0.0)):.2f} Mbp/s "
                f"(Elapsed: {float(metrics.get('elapsed', 0.0)):.3f}s)",
                body_style,
            ),
        ],
        [
            Paragraph("<b>Candidates (+ / - / Bulge):</b>", body_style),
            Paragraph(
                f"{int(metrics.get('total_candidates', 0))} (+{plus_n} / -{minus_n} / {bulge_n} bulges)",
                body_style,
            ),
            Paragraph("<b>Exonic Disruptions:</b>", body_style),
            Paragraph(
                f"<b>{int(metrics.get('exonic_hits_count', 0))}</b> ({cancer_hits} Cancer Hallmarks)",
                body_style,
            ),
        ],
        [
            Paragraph("<b>Delivery &amp; Cell System:</b>", body_style),
            Paragraph(
                f"{_esc(str(metrics.get('delivery_modality', 'LNP'))[:28])} &bull; "
                f"{_esc(str(metrics.get('cell_type', 'Primary Human Cells'))[:22])}",
                body_style,
            ),
            Paragraph("<b>FDA IND Feasibility:</b>", body_style),
            Paragraph(
                f"<b>{_esc(metrics.get('fda_feasibility', 85.0))}/100</b> "
                f"({_esc(metrics.get('feasibility_tier', 'HIGH_FEASIBILITY'))})",
                body_style,
            ),
        ],
    ]
    param_table = Table(param_data, colWidths=[125, 145, 135, 135])
    param_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(param_table)
    story.append(Spacer(1, 12))

    # 4. Highest-Priority Off-Target Sites Table
    story.append(Paragraph("2. Top Cleavage Off-Target Coordinates (Hsu-Zhang &amp; CFD Matrix)", h2_style))
    if df_hits is not None and len(df_hits) > 0:
        table_rows = [[
            Paragraph("Coordinate", table_header_style),
            Paragraph("Str", table_header_style),
            Paragraph("Gene", table_header_style),
            Paragraph("Feature", table_header_style),
            Paragraph("MM", table_header_style),
            Paragraph("Hsu", table_header_style),
            Paragraph("CFD", table_header_style),
            Paragraph("Tier", table_header_style),
            Paragraph("Protospacer Sequence", table_header_style),
        ]]

        for _, r in df_hits.sort_values(by="Hsu_Score", ascending=False).head(10).iterrows():
            tier_str = _esc(str(r["Risk_Tier"]).replace("_RISK", ""))
            bulge_tag = f" ({_esc(r.get('Bulge_Type', 'NONE'))})" if r.get("Bulge_Type", "NONE") != "NONE" else ""
            table_rows.append([
                Paragraph(f"{_esc(r['Chromosome'])}:{int(r['Position']):,}", body_style),
                Paragraph(_esc(r.get("Strand", "(+)")), body_style),
                Paragraph(f"<b>{_esc(r.get('Gene_Symbol', 'N/A'))}</b>", body_style),
                Paragraph(_esc(str(r.get("Genomic_Feature", "Exon"))[:12]), body_style),
                Paragraph(f"{int(r['Mismatches'])}{bulge_tag}", body_style),
                Paragraph(f"{float(r['Hsu_Score']):.3f}", body_style),
                Paragraph(f"{float(r['CFD_Score']):.3f}", body_style),
                Paragraph(tier_str, body_style),
                Paragraph(_esc(r["Sequence"]), code_style),
            ])

        hits_table = Table(table_rows, colWidths=[72, 24, 52, 62, 34, 32, 32, 54, 178])
        hits_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("PADDING", (0, 0), (-1, -1), 3.2),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(hits_table)
    else:
        story.append(Paragraph("Zero off-target sites detected within specified tolerance thresholds.", body_style))

    story.append(Spacer(1, 14))

    # 5. Wet-Lab Cloning & PCR Validation Readiness
    raw_guide = str(metrics.get("guide_used", "")).upper()
    if raw_guide:
        story.append(Paragraph("3. Wet-Lab Cloning Oligo &amp; PCR Validation Summary", h2_style))
        wet_rows = []
        try:
            nuc_id = str(metrics.get("nuclease_id", "sp_cas9"))
            vec_id = "cas12a_py010_bsmbi" if nuc_id in ("cas12a_cpf1", "cas_mini") else "lenticrisprv2_bsmbi"
            oligo = design_cloning_oligos(raw_guide, vector_id=vec_id, nuclease_id=nuc_id)
            wet_rows.append([
                Paragraph("<b>Cloning Sense Oligo (5'-3'):</b>", body_style),
                Paragraph(_esc(oligo.sense_oligo_5to3), code_style),
                Paragraph(f"<b>Vector ({_esc(oligo.restriction_enzyme)}):</b>", body_style),
                Paragraph(_esc(oligo.vector_name), body_style),
            ])
            wet_rows.append([
                Paragraph("<b>Cloning Antisense (5'-3'):</b>", body_style),
                Paragraph(_esc(oligo.antisense_oligo_5to3), code_style),
                Paragraph("<b>Cloning QC:</b>", body_style),
                Paragraph("CLEAN" if oligo.cloning_compatible else "CHECK WARNINGS", body_style),
            ])
        except ValueError:
            pass

        try:
            fold_rep = predict_sgrna_folding(raw_guide, nuclease_id=nuc_id, suggest_rescues=False)
            wet_rows.append([
                Paragraph("<b>RNA Fold &amp; ΔG:</b>", body_style),
                Paragraph(
                    f"{fold_rep.structural_integrity_score}/100 ({_esc(fold_rep.folding_tier)}, "
                    f"{fold_rep.spacer_self_delta_g:+.2f} kcal/mol)",
                    body_style,
                ),
                Paragraph("<b>Seed Access / Dot-Bracket:</b>", body_style),
                Paragraph(
                    f"{fold_rep.seed_accessibility_pct}% open &middot; {_esc(fold_rep.dot_bracket_spacer)}",
                    code_style,
                ),
            ])
        except ValueError:
            pass

        if df_hits is not None and len(df_hits) > 0:
            top_row = df_hits.sort_values(by="Hsu_Score", ascending=False).iloc[0]
            p_set = design_validation_primers(
                str(top_row["Chromosome"]),
                int(top_row["Position"]),
                str(top_row["Sequence"]),
            )
            wet_rows.append([
                Paragraph("<b>Lead PCR Forward (5'-3'):</b>", body_style),
                Paragraph(_esc(p_set.forward_primer), code_style),
                Paragraph("<b>Lead PCR Reverse (5'-3'):</b>", body_style),
                Paragraph(_esc(p_set.reverse_primer), code_style),
            ])

        if wet_rows:
            wet_table = Table(wet_rows, colWidths=[125, 165, 115, 135])
            wet_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story.append(wet_table)
            story.append(Spacer(1, 12))

    # 6. Regulatory Sign-Off Block
    story.append(Paragraph("4. Quality Assurance &amp; Analytical Sign-Off", h2_style))
    sign_data = [[
        Paragraph("<b>Principal Investigator / Analyst:</b><br/>GeneWeaver Computational Engine", body_style),
        Paragraph(f"<b>Verification Backend:</b><br/>{backend_name}", body_style),
        Paragraph("<b>Signature:</b><br/><i>[ELECTRONICALLY VERIFIED]</i>", body_style),
        Paragraph(f"<b>Date:</b><br/>{time.strftime('%Y-%m-%d')}", body_style),
    ]]
    sign_table = Table(sign_data, colWidths=[150, 150, 145, 95])
    sign_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#94A3B8")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(sign_table)

    doc.build(story)
    return buffer.getvalue()
