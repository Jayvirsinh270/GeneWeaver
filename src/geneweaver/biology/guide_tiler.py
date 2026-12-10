"""
Whole-Gene sgRNA Library Tiler & Multi-Factor Therapeutic Guide Designer.
Tiles both (+) and (-) DNA strands across a gene, exon, or locus sequence for all
nuclease-compatible PAMs, integrating:
1. Doench '16 Rule Set 2 on-target cleavage efficiency.
2. Post-cut NHEJ/MMEJ frameshift knockout probability (`predict_repair_outcomes`).
3. Golden Gate cloning vector compatibility (BsmBI, BsaI, and U6 poly-T terminators).
4. CDS position percentile (avoiding 5' alternative start & 3' NMD-escape zones).
5. Local locus off-target specificity via `EngineRouter`.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from geneweaver.baseline.cpu_aligner import matches_pam
from geneweaver.biology.gene_search import TargetGeneEntry
from geneweaver.biology.indel_predictor import (
    predict_repair_outcomes,
    resolve_locus_repair_context,
)
from geneweaver.biology.nucleases import get_supported_nucleases
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.cuda.router import EngineRouter
from geneweaver.exceptions import InvalidPamError
from geneweaver.parser.bit_encoder import get_reverse_complement
from geneweaver.parser.validator import validate_and_clean_pam


# Golden Gate & Pol-III cloning incompatibility motifs
CLONING_HAZARD_MOTIFS = {
    "TTTT": "Pol-III U6 premature terminator (TTTT)",
    "CGTCTC": "BsmBI site (breaks lentiCRISPRv2 Golden Gate cloning)",
    "GAGACG": "BsmBI reverse site (breaks lentiCRISPRv2 Golden Gate cloning)",
    "GGTCTC": "BsaI site (breaks pX330/Golden Gate cloning)",
    "GAGACC": "BsaI reverse site (breaks pX330/Golden Gate cloning)",
}


@dataclass
class TiledGuideCandidate:
    """Single PAM-anchored sgRNA candidate discovered during gene tiling."""
    rank: int
    guide_seq: str
    pam: str
    strand: str                  # '(+)' or '(-)'
    cut_pos: int                 # 0-indexed cleavage position on forward strand
    cds_position_pct: float      # 0.0 to 100.0 along tiled sequence
    on_target_score: float
    on_target_tier: str
    frameshift_pct: float
    mmej_share_pct: float
    gc_pct: float
    melting_temp_c: float
    cloning_compatible: bool
    cloning_hazards: List[str] = field(default_factory=list)
    local_off_targets: int = 0
    therapeutic_score: float = 0.0
    design_notes: List[str] = field(default_factory=list)


@dataclass
class GeneTilingReport:
    """Complete ranked whole-gene sgRNA library tiling report."""
    target_name: str
    sequence_length_bp: int
    nuclease_id: str
    nuclease_name: str
    pam_motif: str
    total_pams_found: int
    cloning_clean_count: int
    candidates: List[TiledGuideCandidate]
    top_lead: Optional[TiledGuideCandidate]
    executive_summary: str = ""


def _inspect_cloning_hazards(guide_seq: str) -> List[str]:
    """Detects U6 poly-T terminators and Golden Gate restriction sites inside a spacer."""
    g_u = guide_seq.upper()
    hazards: List[str] = []
    for motif, desc in CLONING_HAZARD_MOTIFS.items():
        if motif in g_u:
            hazards.append(desc)
    return hazards


def _score_tiled_guide(
    on_target_score: float,
    frameshift_pct: float,
    cloning_compatible: bool,
    local_off_targets: int,
    cds_pct: float,
    gc_pct: float,
) -> float:
    """Computes composite 0-100 Therapeutic Design Score across efficacy, KO, cloning & specificity."""
    score = (
        (0.45 * on_target_score)
        + (0.35 * frameshift_pct)
        + (10.0 if cloning_compatible else 0.0)
        + max(0.0, 10.0 - (local_off_targets * 3.5))
    )
    if cds_pct > 90.0:
        score -= 8.0
    elif cds_pct < 5.0:
        score -= 4.0
    if not (30.0 <= gc_pct <= 75.0):
        score -= 10.0
    return round(max(1.0, min(99.9, score)), 1)


def tile_sequence_sgrnas(
    sequence: str,
    target_name: str = "Target Locus",
    nuclease_id: str = "sp_cas9",
    pam_motif: Optional[str] = None,
    max_candidates: int = 40,
    require_cloning_clean: bool = False,
    check_local_specificity: bool = True,
) -> GeneTilingReport:
    """
    Tiles both (+) and (-) strands of `sequence` for all PAMs matching `nuclease_id`,
    scoring every candidate across Doench '16, NHEJ/MMEJ frameshift%, Golden Gate cloning QC,
    CDS percentile, and local locus off-targets.
    """
    seq_fwd = "".join(c for c in sequence.upper() if c in ("A", "C", "G", "T", "N"))
    seq_len = len(seq_fwd)
    if seq_len < 24:
        raise ValueError("Sequence must be at least 24 nucleotides to tile CRISPR guides.")

    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(nuclease_id, nuc_dict["sp_cas9"])
    raw_pam = pam_motif or nuc.canonical_pam
    try:
        clean_pam = validate_and_clean_pam(raw_pam)
    except InvalidPamError as exc:
        raise ValueError(exc.message) from exc

    g_len = nuc.guide_length_nt
    p_len = len(clean_pam)
    w_len = g_len + p_len
    is_5prime = (nuc.pam_orientation.upper() == "5_PRIME")
    seq_rev = get_reverse_complement(seq_fwd)

    raw_candidates: List[TiledGuideCandidate] = []
    seen_guides = set()
    total_pams = 0

    for strand_lbl, strand_seq in [("(+)", seq_fwd), ("(-)", seq_rev)]:
        for i in range(0, len(strand_seq) - w_len + 1):
            win = strand_seq[i:i + w_len]
            if is_5prime:
                cand_pam = win[:p_len]
                guide_seq = win[p_len:]
                rel_cut_in_win = p_len + min(g_len - 3, 18)
            else:
                guide_seq = win[:g_len]
                cand_pam = win[g_len:]
                rel_cut_in_win = max(4, g_len - 3)

            if not matches_pam(cand_pam, clean_pam):
                continue
            total_pams += 1

            if "N" in guide_seq or len(guide_seq) != g_len:
                continue
            if guide_seq in seen_guides:
                continue

            cloning_hazards = _inspect_cloning_hazards(guide_seq)
            is_clean = (len(cloning_hazards) == 0)
            if require_cloning_clean and not is_clean:
                continue

            seen_guides.add(guide_seq)

            # Compute 0-indexed cut coordinate on forward reference
            if strand_lbl == "(+)":
                fwd_cut_pos = i + rel_cut_in_win
            else:
                fwd_cut_pos = max(0, seq_len - 1 - (i + rel_cut_in_win))
            cds_pct = round((fwd_cut_pos / max(1, seq_len - 1)) * 100.0, 1)

            # Evaluate Doench '16 (using canonical 20-nt anchor for non-20nt nucleases)
            eval_seq = guide_seq[:20] if g_len >= 20 else guide_seq.ljust(20, "A")
            ot_eval = evaluate_on_target_efficiency(eval_seq, cand_pam)
            gc_pct = calculate_gc_content(guide_seq)
            tm_c = estimate_melting_temp(guide_seq)

            # Evaluate NHEJ / MMEJ Frameshift Knockout % on local context window
            ctx_start = max(0, (i + rel_cut_in_win) - 24)
            ctx_end = min(len(strand_seq), (i + rel_cut_in_win) + 24)
            local_ctx = strand_seq[ctx_start:ctx_end]
            local_cut_idx = (i + rel_cut_in_win) - ctx_start
            if len(local_ctx) >= 24 and 8 <= local_cut_idx <= len(local_ctx) - 8 and "N" not in local_ctx:
                ctx_use, cut_use = local_ctx, local_cut_idx
            else:
                ctx_use, cut_use, _ = resolve_locus_repair_context(
                    guide_seq=guide_seq,
                    pam_seq=cand_pam,
                    cut_geometry=nuc.cut_geometry,
                    pam_orientation=nuc.pam_orientation,
                )

            repair_pred = predict_repair_outcomes(
                target_context_dna=ctx_use,
                cut_index=cut_use,
                cut_geometry=nuc.cut_geometry,
                top_k=5,
            )

            notes: List[str] = []
            if cds_pct > 90.0:
                notes.append("Cuts in terminal 10% of sequence (risk of NMD escape).")
            elif 10.0 <= cds_pct <= 70.0:
                notes.append("Optimal early/mid-coding cut zone for complete protein knockout.")
            if not is_clean:
                notes.append(f"Cloning caution: {cloning_hazards[0]}")
            if repair_pred.frameshift_pct >= 72.0:
                notes.append(f"High frameshift propensity ({repair_pred.frameshift_pct:.1f}%).")

            raw_candidates.append(
                TiledGuideCandidate(
                    rank=0,
                    guide_seq=guide_seq,
                    pam=cand_pam,
                    strand=strand_lbl,
                    cut_pos=fwd_cut_pos,
                    cds_position_pct=cds_pct,
                    on_target_score=ot_eval.score,
                    on_target_tier=ot_eval.tier,
                    frameshift_pct=repair_pred.frameshift_pct,
                    mmej_share_pct=repair_pred.mmej_share_pct,
                    gc_pct=gc_pct,
                    melting_temp_c=tm_c,
                    cloning_compatible=is_clean,
                    cloning_hazards=cloning_hazards,
                    local_off_targets=0,
                    therapeutic_score=_score_tiled_guide(
                        ot_eval.score,
                        repair_pred.frameshift_pct,
                        is_clean,
                        0,
                        cds_pct,
                        gc_pct,
                    ),
                    design_notes=notes,
                )
            )

    # Pre-sort before optional local specificity check to bound compute on huge sequences
    raw_candidates.sort(
        key=lambda c: (c.therapeutic_score, c.on_target_score, c.frameshift_pct),
        reverse=True,
    )

    if check_local_specificity and raw_candidates:
        check_pool = raw_candidates[: max(max_candidates, 30)]
        for cand in check_pool:
            hits, _ = EngineRouter.align_sequence(
                sequence=seq_fwd,
                target_guide=cand.guide_seq,
                pam_motif=clean_pam,
                max_mismatches=3,
                pam_orientation=nuc.pam_orientation,
                scan_reverse_strand=True,
                include_bulges=False,
                nuclease_id=nuc.id,
            )
            off_hits = sum(1 for h in hits if h.mismatches > 0)
            cand.local_off_targets = off_hits
            cand.therapeutic_score = _score_tiled_guide(
                cand.on_target_score,
                cand.frameshift_pct,
                cand.cloning_compatible,
                off_hits,
                cand.cds_position_pct,
                cand.gc_pct,
            )

    raw_candidates.sort(
        key=lambda c: (c.therapeutic_score, c.on_target_score, c.frameshift_pct),
        reverse=True,
    )
    final_list = raw_candidates[:max_candidates]
    for idx, cand in enumerate(final_list):
        cand.rank = idx + 1

    cloning_clean_n = sum(1 for c in final_list if c.cloning_compatible)
    top_lead = final_list[0] if final_list else None
    if top_lead:
        summary = (
            f"Tiled {seq_len:,} bp of {target_name} ({nuc.name}, {clean_pam}): "
            f"found {total_pams} PAM sites ({len(final_list)} ranked guides, {cloning_clean_n} Golden-Gate clean). "
            f"Top Lead {top_lead.guide_seq} ({top_lead.strand}) scores {top_lead.therapeutic_score}/100 "
            f"(Doench '16: {top_lead.on_target_score}%, Frameshift KO: {top_lead.frameshift_pct}%)."
        )
    else:
        summary = f"No compatible PAM sites found in {target_name} for {nuc.name} ({clean_pam})."

    return GeneTilingReport(
        target_name=target_name,
        sequence_length_bp=seq_len,
        nuclease_id=nuc.id,
        nuclease_name=nuc.name,
        pam_motif=clean_pam,
        total_pams_found=total_pams,
        cloning_clean_count=cloning_clean_n,
        candidates=final_list,
        top_lead=top_lead,
        executive_summary=summary,
    )


def tile_gene_entry(
    gene_entry: TargetGeneEntry,
    nuclease_id: str = "sp_cas9",
    max_candidates: int = 25,
    require_cloning_clean: bool = False,
) -> GeneTilingReport:
    """Convenience wrapper to tile an entire `TargetGeneEntry` exon sequence."""
    return tile_sequence_sgrnas(
        sequence=gene_entry.target_exon_sequence,
        target_name=f"{gene_entry.gene_symbol} ({gene_entry.chromosome})",
        nuclease_id=nuclease_id,
        max_candidates=max_candidates,
        require_cloning_clean=require_cloning_clean,
    )
