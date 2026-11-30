"""
GeneWeaver Shared Alignment Scan Runner & Session History Manager.
Routes genomic streaming scans through EngineRouter (CUDA Shared-Mem or Vectorized SIMD),
supports bidirectional (+) & (-) strands, optional 1-nt DNA/RNA bulges,
and high-fidelity nuclease specificity scaling.
"""

import time
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import streamlit as st

from geneweaver.exceptions import InvalidGuideError, InvalidPamError, FastaParseError
from geneweaver.parser.validator import validate_and_clean_guide, validate_and_clean_pam, validate_fasta_file
from geneweaver.parser.fasta_streamer import FastaStreamer
from geneweaver.baseline.cpu_aligner import _find_best_1nt_bulge
from geneweaver.biology.cfd import calculate_cfd_score
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.annotator import annotate_genomic_locus, GenomicAnnotationIndex
from geneweaver.biology.delivery_sim import simulate_in_vivo_delivery
from geneweaver.biology.nucleases import (
    apply_nuclease_fidelity,
    evaluate_nuclease_compatibility,
    NucleaseProfile,
)
from geneweaver.cuda.router import EngineRouter


RESULT_COLUMNS = [
    "Chromosome", "Position", "Strand", "Bulge_Type", "Mismatches",
    "Hsu_Score", "CFD_Score", "Risk_Tier",
    "Gene_Symbol", "Genomic_Feature", "Clinical_Consequence",
    "Annotation_Source", "Is_Cancer_Hallmark", "Gene_Description", "Sequence"
]


def extract_guide_and_pam_for_cfd(
    hit_sequence: str,
    target_guide: str,
    pam_len: int,
    pam_orientation: str,
    bulge_type: str,
) -> Tuple[str, str]:
    """Extracts equal-length aligned guide sequence and PAM for CFD scoring (handles bulges)."""
    req_len = len(target_guide)
    if bulge_type == "NONE":
        if pam_orientation == "5_PRIME":
            return hit_sequence[pam_len:pam_len + req_len], hit_sequence[:pam_len]
        return hit_sequence[:req_len], (
            hit_sequence[req_len:req_len + pam_len] if len(hit_sequence) >= req_len + pam_len else "NGG"
        )

    if pam_orientation == "5_PRIME":
        cand_pam = hit_sequence[:pam_len]
        raw_guide = hit_sequence[pam_len:]
    else:
        cand_pam = hit_sequence[-pam_len:]
        raw_guide = hit_sequence[:-pam_len]

    _, aligned_seq = _find_best_1nt_bulge(target_guide, raw_guide, bulge_type, max_mismatches=6)
    if not aligned_seq:
        aligned_seq = (raw_guide + "A" * req_len)[:req_len]
    return aligned_seq, cand_pam


def build_scan_signature(
    raw_guide: str,
    raw_pam: str,
    nuclease_id: str,
    fasta_path: str,
    max_mismatches: int,
    min_score: float,
    cell_type: str,
    delivery: str,
    include_bulges: bool = False,
    annotation_tag: str = "",
) -> Tuple[Any, ...]:
    """Builds a lightweight tuple representing the current scan inputs."""
    return (
        raw_guide.upper().strip(),
        raw_pam.upper().strip(),
        nuclease_id,
        fasta_path,
        int(max_mismatches),
        round(float(min_score), 3),
        cell_type,
        delivery,
        bool(include_bulges),
        annotation_tag,
    )


def execute_alignment_scan(
    raw_guide: str,
    raw_pam: str,
    curr_nuc: NucleaseProfile,
    fasta_target_path: str,
    max_mismatches: int,
    min_score: float,
    cell_type: str,
    delivery_modality: str,
    disease_name: str,
    include_bulges: bool = False,
    custom_annotation_index: Optional[GenomicAnnotationIndex] = None,
    coord_offset: int = 0,
    annotation_tag: str = "",
    show_progress: bool = True,
) -> bool:
    """
    Validates inputs, streams the FASTA file through EngineRouter, scores candidate sites,
    and stores results + scan history in `st.session_state`.
    """
    req_len = curr_nuc.guide_length_nt

    try:
        clean_guide = validate_and_clean_guide(raw_guide, expected_length=req_len)
    except InvalidGuideError as exc:
        st.error(f"🚨 **Guide RNA Error:** {exc.message}\n\n💡 **Action:** {exc.remediation}")
        return False

    try:
        clean_pam = validate_and_clean_pam(raw_pam)
    except InvalidPamError as exc:
        st.error(f"🚨 **PAM Error:** {exc.message}\n\n💡 **Action:** {exc.remediation}")
        return False

    if not fasta_target_path:
        st.error("🚨 **FASTA Error:** Please select a preset sequence or upload a `.fasta` file before scanning.")
        return False

    try:
        validate_fasta_file(fasta_target_path)
    except FastaParseError as exc:
        st.error(f"🚨 **FASTA Error:** {exc.message}\n\n💡 **Action:** {exc.remediation}")
        return False

    progress_bar = None
    if show_progress:
        progress_bar = st.progress(15, text="Ingesting genomic stream via EngineRouter...")

    t_start = time.perf_counter()
    streamer = FastaStreamer(chunk_size=250_000, overlap_bp=max(24, req_len + len(clean_pam)))
    scan_res = EngineRouter.align_stream(
        streamer=streamer,
        fasta_path=fasta_target_path,
        target_guide=clean_guide,
        pam_motif=clean_pam,
        max_mismatches=max_mismatches,
        pam_orientation=curr_nuc.pam_orientation,
        scan_reverse_strand=True,
        include_bulges=include_bulges,
        nuclease_id=curr_nuc.id,
    )
    elapsed = time.perf_counter() - t_start
    raw_hits = scan_res.hits
    metrics = scan_res.metrics

    if progress_bar is not None:
        progress_bar.progress(72, text="Computing Doench '16, Hsu-Zhang, CFD & chromatin scores...")

    on_target_assessment = evaluate_on_target_efficiency(clean_guide, clean_pam)
    nuc_assessment = evaluate_nuclease_compatibility(curr_nuc.id, clean_guide, clean_pam)

    scored_records = []
    pam_len = len(clean_pam)
    for hit in raw_hits:
        cand_guide, cand_pam = extract_guide_and_pam_for_cfd(
            hit.sequence, clean_guide, pam_len, curr_nuc.pam_orientation, hit.bulge_type
        )
        raw_cfd = calculate_cfd_score(clean_guide, cand_guide, pam=cand_pam, nuclease_id=curr_nuc.id)
        if hit.bulge_type != "NONE":
            raw_cfd *= 0.45
        cfd = apply_nuclease_fidelity(raw_cfd, hit.mismatches, curr_nuc.id, hit.bulge_type)

        if hit.hsu_score >= min_score or cfd >= min_score:
            real_pos = hit.global_pos + int(coord_offset)
            ann = annotate_genomic_locus(hit.chrom_name, real_pos, custom_index=custom_annotation_index)
            scored_records.append({
                "Chromosome": hit.chrom_name,
                "Position": real_pos,
                "Strand": hit.strand,
                "Bulge_Type": hit.bulge_type,
                "Mismatches": hit.mismatches,
                "Hsu_Score": round(hit.hsu_score, 4),
                "CFD_Score": round(cfd, 4),
                "Risk_Tier": hit.risk_tier,
                "Gene_Symbol": ann.gene_symbol,
                "Genomic_Feature": ann.feature_type,
                "Clinical_Consequence": ann.clinical_risk,
                "Annotation_Source": ann.annotation_source,
                "Is_Cancer_Hallmark": ann.is_cancer_hallmark,
                "Gene_Description": ann.gene_description,
                "Sequence": hit.sequence,
            })

    df_hits = pd.DataFrame(scored_records) if scored_records else pd.DataFrame(columns=RESULT_COLUMNS)
    high_risk_count = sum(1 for r in scored_records if r.get("Risk_Tier") == "HIGH_RISK")

    deliv_sim = simulate_in_vivo_delivery(
        cell_type_choice=cell_type,
        delivery_choice=delivery_modality,
        on_target_score=on_target_assessment.score,
        high_risk_off_target_count=high_risk_count,
    )

    scan_metrics: Dict[str, Any] = {
        "elapsed": elapsed,
        "total_bp": metrics.total_base_pairs,
        "throughput_mbp": (metrics.total_base_pairs / 1e6) / elapsed if elapsed > 0 else 0.0,
        "backend_name": scan_res.backend_name,
        "total_candidates": len(scored_records),
        "high_risk_count": high_risk_count,
        "plus_strand_count": sum(1 for r in scored_records if r.get("Strand") == "(+)"),
        "minus_strand_count": sum(1 for r in scored_records if r.get("Strand") == "(-)"),
        "bulge_hits_count": sum(1 for r in scored_records if r.get("Bulge_Type", "NONE") != "NONE"),
        "include_bulges": include_bulges,
        "exonic_hits_count": sum(1 for r in scored_records if "Exon" in r.get("Genomic_Feature", "")),
        "cancer_hallmark_hits_count": sum(1 for r in scored_records if r.get("Is_Cancer_Hallmark", False)),
        "on_target_score": on_target_assessment.score,
        "on_target_tier": on_target_assessment.tier,
        "on_target_summary": on_target_assessment.summary,
        "on_target_penalties": on_target_assessment.penalties,
        "on_target_bonuses": on_target_assessment.bonuses,
        "nuclease_id": curr_nuc.id,
        "nuclease_name": curr_nuc.name,
        "nuclease_organism": curr_nuc.organism,
        "nuclease_cut": curr_nuc.cut_geometry,
        "nuclease_cleavage_desc": curr_nuc.cleavage_description,
        "nuclease_aav": curr_nuc.aav_packageable,
        "nuclease_pam_orient": curr_nuc.pam_orientation,
        "nuclease_seed_range": curr_nuc.seed_region_range,
        "nuclease_advantages": nuc_assessment.advantages,
        "nuclease_warnings": nuc_assessment.warnings,
        "cell_type": cell_type,
        "delivery_modality": delivery_modality,
        "fda_feasibility": deliv_sim.fda_ind_feasibility_score,
        "feasibility_tier": deliv_sim.feasibility_tier,
        "transduction_eff": deliv_sim.transduction_efficiency_pct,
        "chromatin_access": deliv_sim.chromatin_accessibility_pct,
        "effective_in_vivo_cutting": deliv_sim.effective_in_vivo_cutting_pct,
        "cas9_duration": deliv_sim.cas9_exposure_duration,
        "deliv_advantages": deliv_sim.preclinical_advantages,
        "deliv_warnings": deliv_sim.preclinical_warnings,
        "deliv_recommendation": deliv_sim.regulatory_recommendation,
        "guide_used": clean_guide,
        "pam_used": clean_pam,
        "disease_name": disease_name,
        "fasta_target_path": fasta_target_path,
        "max_mismatches": max_mismatches,
        "timestamp": time.strftime("%H:%M:%S"),
    }

    st.session_state.df_hits = df_hits
    st.session_state.metrics = scan_metrics
    st.session_state.scan_completed = True
    st.session_state.last_scan_signature = build_scan_signature(
        raw_guide=clean_guide,
        raw_pam=clean_pam,
        nuclease_id=curr_nuc.id,
        fasta_path=fasta_target_path,
        max_mismatches=max_mismatches,
        min_score=min_score,
        cell_type=cell_type,
        delivery=delivery_modality,
        include_bulges=include_bulges,
        annotation_tag=annotation_tag,
    )

    history = st.session_state.get("scan_history", [])
    history_entry = {
        "time": scan_metrics["timestamp"],
        "target": disease_name,
        "guide": clean_guide,
        "nuclease": curr_nuc.name,
        "pam": clean_pam,
        "on_target": on_target_assessment.score,
        "candidates": len(scored_records),
        "high_risk": high_risk_count,
        "df_hits": df_hits,
        "metrics": scan_metrics,
        "signature": st.session_state.last_scan_signature,
    }
    history = [h for h in history if h.get("signature") != history_entry["signature"]]
    history.insert(0, history_entry)
    st.session_state.scan_history = history[:6]

    if progress_bar is not None:
        progress_bar.progress(100, text="Alignment complete!")
        time.sleep(0.1)
        progress_bar.empty()

    return True
