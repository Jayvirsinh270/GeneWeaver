"""
Batch Multi-Guide Genome Screening & Pareto Lead Ranking Engine.
Evaluates multiple candidate sgRNAs in a single pass against a genomic sequence or FASTA stream,
combining Doench '16 on-target efficiency, Hsu-Zhang & CFD off-target burden, exonic/oncogene
annotations, and 1-nt bulge sensitivity into a ranked clinical lead leaderboard.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional

from geneweaver.biology.annotator import GenomicAnnotationIndex, annotate_genomic_locus
from geneweaver.biology.cfd import score_hit_cfd
from geneweaver.biology.nucleases import get_supported_nucleases
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.cuda.router import EngineRouter
from geneweaver.exceptions import InvalidGuideError, InvalidPamError
from geneweaver.parser.fasta_streamer import FastaStreamer
from geneweaver.parser.validator import validate_and_clean_guide, validate_and_clean_pam


@dataclass
class BatchGuideResult:
    """Evaluated safety & efficacy telemetry for one candidate guide RNA."""
    rank: int
    guide_seq: str
    pam_motif: str
    nuclease_name: str
    on_target_score: float
    on_target_tier: str
    gc_pct: float
    melting_temp_c: float
    genome_specificity_index: float
    composite_lead_score: float
    exact_on_target_hits: int
    total_off_targets: int
    high_risk_off_targets: int
    moderate_risk_off_targets: int
    exonic_off_targets: int
    cancer_hallmark_off_targets: int
    bulge_off_targets: int
    cumulative_off_target_burden: float
    clinical_verdict: str


@dataclass
class BatchScreeningReport:
    """Complete ranked multi-guide screening dossier."""
    nuclease_id: str
    nuclease_name: str
    pam_motif: str
    total_bp_scanned: int
    elapsed_seconds: float
    backend_used: str
    results: List[BatchGuideResult]
    top_lead: Optional[BatchGuideResult]
    rejected_guides: Dict[str, str] = field(default_factory=dict)
    executive_summary: str = ""


def _compute_specificity_index(
    off_target_burden: float,
    high_risk_off_targets: int,
    cancer_hallmark_off_targets: int,
) -> float:
    """
    Maps cumulative off-target cleavage burden into a 0-100 Genome Specificity Index.
    100.0 indicates zero predicted off-target cleavage; scores decay smoothly with
    aggregate Hsu/CFD hazard and penalize high-risk or oncogene/tumor-suppressor hits.
    """
    if off_target_burden <= 0.0 and high_risk_off_targets == 0:
        return 100.0
    penalty = (
        (1.0 - math.exp(-0.55 * off_target_burden)) * 65.0
        + min(25.0, high_risk_off_targets * 12.0)
        + min(10.0, cancer_hallmark_off_targets * 5.0)
    )
    return round(max(1.0, min(100.0, 100.0 - penalty)), 1)


def _classify_lead_verdict(
    on_target: float,
    specificity: float,
    high_risk_off: int,
    cancer_off: int,
) -> str:
    """Generates a concise clinical lead classification string."""
    if high_risk_off == 0 and cancer_off == 0 and on_target >= 70.0 and specificity >= 85.0:
        return "TIER 1 LEAD (High Potency & Clean)"
    if high_risk_off == 0 and specificity >= 75.0:
        return "TIER 2 CANDIDATE (Low Off-Target Risk)"
    if cancer_off > 0 or high_risk_off >= 2:
        return "CAUTION (Elevated Off-Target Hazard)"
    return "MODERATE (Optimize or Pair w/ HiFi)"


def screen_guides_batch(
    guides: List[str],
    sequence: Optional[str] = None,
    fasta_path: Optional[str] = None,
    pam_motif: Optional[str] = None,
    max_mismatches: int = 4,
    min_score: float = 0.01,
    nuclease_id: str = "sp_cas9",
    scan_reverse_strand: bool = True,
    include_bulges: bool = False,
    custom_annotation_index: Optional[GenomicAnnotationIndex] = None,
    coord_offset: int = 0,
    chrom_name: str = "chr1",
) -> BatchScreeningReport:
    """
    Screens a list of candidate guide spacers against either an in-memory DNA `sequence`
    or a FASTA file at `fasta_path`, returning a ranked `BatchScreeningReport`.
    """
    if sequence is None and not fasta_path:
        raise ValueError("Either `sequence` or `fasta_path` must be provided.")

    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(nuclease_id, nuc_dict["sp_cas9"])
    raw_pam = pam_motif or nuc.canonical_pam
    try:
        clean_pam = validate_and_clean_pam(raw_pam)
    except InvalidPamError as exc:
        raise ValueError(exc.message) from exc

    # Deduplicate while preserving user input order
    seen = set()
    valid_guides: List[str] = []
    rejected: Dict[str, str] = {}
    for raw_g in guides:
        stripped = (raw_g or "").strip().upper()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        try:
            clean_g = validate_and_clean_guide(stripped, expected_length=nuc.guide_length_nt)
            valid_guides.append(clean_g)
        except InvalidGuideError as exc:
            rejected[stripped] = exc.message

    t0 = time.perf_counter()
    results: List[BatchGuideResult] = []
    total_bp = len(sequence) if sequence is not None else 0
    backend_used = EngineRouter.select_backend(
        nuc.guide_length_nt, clean_pam, nuc.pam_orientation, include_bulges
    )
    pam_len = len(clean_pam)

    streamer = (
        FastaStreamer(chunk_size=250_000, overlap_bp=max(24, nuc.guide_length_nt + pam_len))
        if fasta_path and sequence is None
        else None
    )

    for guide in valid_guides:
        if sequence is not None:
            raw_hits, backend_used = EngineRouter.align_sequence(
                sequence=sequence,
                target_guide=guide,
                pam_motif=clean_pam,
                max_mismatches=max_mismatches,
                pam_orientation=nuc.pam_orientation,
                scan_reverse_strand=scan_reverse_strand,
                include_bulges=include_bulges,
                nuclease_id=nuc.id,
                chrom_name=chrom_name,
                start_offset=0,
            )
            total_bp = len(sequence)
        else:
            scan_res = EngineRouter.align_stream(
                streamer=streamer,
                fasta_path=fasta_path,
                target_guide=guide,
                pam_motif=clean_pam,
                max_mismatches=max_mismatches,
                pam_orientation=nuc.pam_orientation,
                scan_reverse_strand=scan_reverse_strand,
                include_bulges=include_bulges,
                nuclease_id=nuc.id,
            )
            raw_hits = scan_res.hits
            total_bp = scan_res.metrics.total_base_pairs
            backend_used = scan_res.backend_name

        on_target = evaluate_on_target_efficiency(guide, clean_pam, nuclease_id=nuc.id)
        gc_pct = calculate_gc_content(guide)
        tm_c = estimate_melting_temp(guide)

        exact_hits = 0
        off_targets = 0
        high_off = 0
        mod_off = 0
        exonic_off = 0
        cancer_off = 0
        bulge_off = 0
        burden = 0.0

        for hit in raw_hits:
            cfd = score_hit_cfd(
                target_guide=guide,
                hit_sequence=hit.sequence,
                pam_len=pam_len,
                mismatches=hit.mismatches,
                nuclease_id=nuc.id,
                pam_orientation=nuc.pam_orientation,
                bulge_type=hit.bulge_type,
            )
            if hit.hsu_score < min_score and cfd < min_score:
                continue

            is_exact = (hit.mismatches == 0 and hit.bulge_type == "NONE")
            if is_exact:
                exact_hits += 1
                continue

            off_targets += 1
            if hit.bulge_type != "NONE":
                bulge_off += 1

            peak_risk = max(hit.hsu_score, cfd)
            burden += peak_risk
            if hit.risk_tier == "HIGH_RISK" or cfd >= 0.50:
                high_off += 1
            elif hit.risk_tier == "MODERATE_RISK" or cfd >= 0.10:
                mod_off += 1

            real_pos = hit.global_pos + int(coord_offset)
            ann = annotate_genomic_locus(hit.chrom_name, real_pos, custom_index=custom_annotation_index)
            if "Exon" in ann.feature_type:
                exonic_off += 1
            if ann.is_cancer_hallmark:
                cancer_off += 1

        spec_idx = _compute_specificity_index(burden, high_off, cancer_off)
        gc_bonus = 3.0 if 40.0 <= gc_pct <= 60.0 else 0.0
        comp_score = round(
            min(100.0, (0.50 * on_target.score) + (0.50 * spec_idx) + gc_bonus),
            1,
        )
        verdict = _classify_lead_verdict(on_target.score, spec_idx, high_off, cancer_off)

        results.append(
            BatchGuideResult(
                rank=0,
                guide_seq=guide,
                pam_motif=clean_pam,
                nuclease_name=nuc.name,
                on_target_score=on_target.score,
                on_target_tier=on_target.tier,
                gc_pct=gc_pct,
                melting_temp_c=tm_c,
                genome_specificity_index=spec_idx,
                composite_lead_score=comp_score,
                exact_on_target_hits=exact_hits,
                total_off_targets=off_targets,
                high_risk_off_targets=high_off,
                moderate_risk_off_targets=mod_off,
                exonic_off_targets=exonic_off,
                cancer_hallmark_off_targets=cancer_off,
                bulge_off_targets=bulge_off,
                cumulative_off_target_burden=round(burden, 4),
                clinical_verdict=verdict,
            )
        )

    results.sort(
        key=lambda r: (r.composite_lead_score, r.genome_specificity_index, r.on_target_score),
        reverse=True,
    )
    for idx, res in enumerate(results):
        res.rank = idx + 1

    elapsed = round(time.perf_counter() - t0, 4)
    top_lead = results[0] if results else None
    if top_lead:
        summary = (
            f"Screened {len(results)} valid guide(s) across {total_bp:,} bp via {backend_used} in {elapsed:.3f}s. "
            f"Top Lead: {top_lead.guide_seq} (Composite {top_lead.composite_lead_score}/100, "
            f"Specificity {top_lead.genome_specificity_index}/100, On-Target {top_lead.on_target_score}/100, "
            f"{top_lead.high_risk_off_targets} high-risk off-targets)."
        )
    else:
        summary = "No valid guide sequences passed validation for batch screening."

    return BatchScreeningReport(
        nuclease_id=nuc.id,
        nuclease_name=nuc.name,
        pam_motif=clean_pam,
        total_bp_scanned=total_bp,
        elapsed_seconds=elapsed,
        backend_used=backend_used,
        results=results,
        top_lead=top_lead,
        rejected_guides=rejected,
        executive_summary=summary,
    )
