"""
Multiplex CRISPR Guide Compatibility, Interference & Chromosomal Translocation Analyzer.
Evaluates simultaneous multi-locus editing cocktails (e.g., allogeneic CAR-T TRAC + B2M + PDCD1,
dual HbF reactivation, or cis-linked exon excision) for:
1. Inter-chromosomal reciprocal translocation risk across concurrent DSBs.
2. Intra-chromosomal steric Cas9 footprint collision (<60 bp) and cis-rearrangement risk.
3. Spacer-to-spacer heterodimer complementarity and R-loop interference.
4. Cocktail thermodynamic uniformity (Tm dispersion, GC balance) & AAV cargo capacity.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from geneweaver.biology.nucleases import get_supported_nucleases
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.exceptions import InvalidGuideError
from geneweaver.parser.bit_encoder import get_reverse_complement
from geneweaver.parser.validator import validate_and_clean_guide


@dataclass
class MultiplexTargetInput:
    """Single guide specification within a multiplex CRISPR cocktail."""
    label: str
    guide_seq: str
    chromosome: str = "chr1"
    cut_pos: int = 1_000_000
    pam_motif: str = "NGG"


@dataclass
class PairwiseMultiplexRisk:
    """Pairwise interaction & chromosomal rearrangement risk between two guides."""
    pair_label: str
    guide_a_label: str
    guide_b_label: str
    interaction_type: str       # 'INTER_TRANSLOCATION', 'STERIC_COLLISION', 'CIS_REARRANGEMENT', 'HETERODIMER_ONLY'
    translocation_risk_score: float  # 0.0 to 100.0
    dimer_complementarity_bp: int
    steric_distance_bp: Optional[int]
    risk_tier: str              # 'HIGH_RISK', 'MODERATE_RISK', 'LOW_RISK'
    rationale: str


@dataclass
class MultiplexAnalysisReport:
    """Complete multiplex compatibility, translocation, and packaging dossier."""
    nuclease_id: str
    nuclease_name: str
    is_dsb_nuclease: bool
    guide_count: int
    overall_safety_score: float          # 0.0 to 100.0 (higher = safer cocktail)
    overall_risk_tier: str               # 'SAFE_COCKTAIL', 'MODERATE_MONITORING', 'HIGH_TRANSLOCATION_RISK'
    translocation_risk_index: float      # 0.0 to 100.0 (higher = more hazard)
    tm_spread_c: float
    gc_mean_pct: float
    estimated_payload_kb: float
    aav_packaging_feasible: bool
    pairwise_labels: List[str]
    pairwise_matrix: List[List[float]]   # NxN symmetric matrix of pairwise hazard scores
    pairwise_risks: List[PairwiseMultiplexRisk]
    mitigation_recommendations: List[str] = field(default_factory=list)
    executive_summary: str = ""


MULTIPLEX_CLINICAL_COCKTAILS: Dict[str, Dict[str, Any]] = {
    "cart_triple_ko": {
        "title": "Allogeneic CAR-T Triple Knockout (TRAC + B2M + PDCD1)",
        "clinical_context": "Universal off-the-shelf CAR-T cell manufacturing eliminating TCR, MHC-I, and PD-1 exhaustion.",
        "nuclease_id": "hifi_cas9",
        "targets": [
            {"label": "TRAC (TCR-alpha)", "guide_seq": "AGAGTCTCTCAGCTGGTACA", "chromosome": "chr14", "cut_pos": 22547540, "pam_motif": "NGG"},
            {"label": "B2M (MHC Class I)", "guide_seq": "GGCCACGGAGCGAGACATCT", "chromosome": "chr15", "cut_pos": 44711560, "pam_motif": "NGG"},
            {"label": "PDCD1 (PD-1)", "guide_seq": "CGACTGGCCAGGGCGCCTGT", "chromosome": "chr2", "cut_pos": 241852780, "pam_motif": "NGG"},
        ],
    },
    "hbf_dual_reactivation": {
        "title": "Sickle Cell Dual HbF Reactivation (BCL11A + HBG1)",
        "clinical_context": "Synergistic derepression of fetal gamma-globin via BCL11A enhancer disruption and HBG1 promoter editing.",
        "nuclease_id": "sp_cas9",
        "targets": [
            {"label": "BCL11A Enhancer", "guide_seq": "CTAACAGTTGCTTTTATCAC", "chromosome": "chr2", "cut_pos": 60495250, "pam_motif": "AGG"},
            {"label": "HBG1 Promoter", "guide_seq": "CTTGACCAATAGCCTTGACA", "chromosome": "chr11", "cut_pos": 5249850, "pam_motif": "AGG"},
        ],
    },
    "cis_steric_hbb": {
        "title": "Cis-Linked Dual Cut Proximity Audit (HBB Exon 1)",
        "clinical_context": "Evaluates steric footprint collision when two guides target the same exon within 40 bp.",
        "nuclease_id": "sp_cas9",
        "targets": [
            {"label": "HBB Site 1", "guide_seq": "GTGCATCTGACTCCTGAGGA", "chromosome": "chr11", "cut_pos": 5226995, "pam_motif": "NGG"},
            {"label": "HBB Site 2", "guide_seq": "CTTGCCCCACAGGGCAGTAA", "chromosome": "chr11", "cut_pos": 5227025, "pam_motif": "NGG"},
        ],
    },
}


def get_multiplex_clinical_cocktails() -> Dict[str, Dict[str, Any]]:
    """Returns curated clinical multiplex CRISPR cocktails."""
    return MULTIPLEX_CLINICAL_COCKTAILS


def _longest_rc_overlap(seq_a: str, seq_b: str) -> int:
    """Computes longest contiguous Watson-Crick complementary k-mer between two spacers."""
    rc_b = get_reverse_complement(seq_b.upper())
    a_u = seq_a.upper()
    max_k = min(len(a_u), len(rc_b))
    for k in range(max_k, 3, -1):
        for i in range(0, len(a_u) - k + 1):
            sub = a_u[i:i + k]
            if sub in rc_b:
                return k
    return 0


def _norm_chrom(chrom: str) -> str:
    c = (chrom or "chr1").strip().lower()
    return c if c.startswith("chr") else f"chr{c}"


def analyze_multiplex_panel(
    targets: List[MultiplexTargetInput],
    nuclease_id: str = "sp_cas9",
    is_dsb_nuclease: bool = True,
) -> MultiplexAnalysisReport:
    """
    Evaluates a multiplex CRISPR guide cocktail (2 to 8 guides) for chromosomal translocation
    risk, cis steric collision, spacer heterodimer interference, thermodynamic spread,
    and single-AAV vector payload feasibility.
    """
    if len(targets) < 2:
        raise ValueError("Multiplex analysis requires at least 2 target guides.")
    if len(targets) > 10:
        raise ValueError("Multiplex analysis supports at most 10 simultaneous guides per cocktail.")

    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(nuclease_id, nuc_dict["sp_cas9"])

    cleaned_targets: List[MultiplexTargetInput] = []
    tms: List[float] = []
    gcs: List[float] = []

    for idx, t in enumerate(targets):
        try:
            clean_g = validate_and_clean_guide(t.guide_seq, expected_length=nuc.guide_length_nt)
        except InvalidGuideError as exc:
            raise ValueError(f"Guide '{t.label or idx + 1}': {exc.message}") from exc

        lbl = (t.label or f"Guide-{idx + 1}").strip()
        cleaned_targets.append(
            MultiplexTargetInput(
                label=lbl,
                guide_seq=clean_g,
                chromosome=_norm_chrom(t.chromosome),
                cut_pos=int(t.cut_pos),
                pam_motif=(t.pam_motif or nuc.canonical_pam).upper().strip(),
            )
        )
        tms.append(estimate_melting_temp(clean_g))
        gcs.append(calculate_gc_content(clean_g))

    n = len(cleaned_targets)
    labels = [t.label for t in cleaned_targets]
    matrix: List[List[float]] = [[0.0 for _ in range(n)] for _ in range(n)]
    pairwise_risks: List[PairwiseMultiplexRisk] = []

    dsb_factor = 1.0 if is_dsb_nuclease else 0.18
    max_pair_risk = 0.0
    steric_collisions = 0
    inter_translocations = 0
    high_dimers = 0

    for i in range(n):
        for j in range(i + 1, n):
            ta = cleaned_targets[i]
            tb = cleaned_targets[j]
            dimer_bp = _longest_rc_overlap(ta.guide_seq, tb.guide_seq)
            same_chrom = (ta.chromosome == tb.chromosome)
            steric_dist = abs(ta.cut_pos - tb.cut_pos) if same_chrom else None

            if same_chrom and steric_dist is not None and steric_dist < 60:
                interaction = "STERIC_COLLISION"
                base_risk = 82.0 if steric_dist < 30 else 68.0
                steric_collisions += 1
                rationale = (
                    f"Both guides target {ta.chromosome} only {steric_dist} bp apart (<60 bp RNP footprint). "
                    "Simultaneous Cas9 binding causes steric interference or unpredictable microdeletions."
                )
            elif same_chrom and steric_dist is not None and steric_dist < 50_000:
                interaction = "CIS_REARRANGEMENT"
                base_risk = (58.0 * dsb_factor) + (6.0 if dimer_bp >= 6 else 0.0)
                rationale = (
                    f"Cis-linked breaks on {ta.chromosome} separated by {steric_dist:,} bp risk "
                    "unintended segmental deletion or chromosomal inversion."
                )
            elif not same_chrom:
                interaction = "INTER_TRANSLOCATION"
                base_risk = (64.0 if is_dsb_nuclease else 11.5)
                if is_dsb_nuclease:
                    inter_translocations += 1
                rationale = (
                    f"Concurrent breaks on {ta.chromosome} and {tb.chromosome} "
                    + (
                        "can fuse via NHEJ to produce balanced or dicentric chromosomal translocations."
                        if is_dsb_nuclease
                        else "exhibit minimal translocation risk under DSB-free nickase/base-editing mode."
                    )
                )
            else:
                interaction = "DISTANT_CIS_BREAK"
                base_risk = 34.0 * dsb_factor
                rationale = (
                    f"Distant loci on {ta.chromosome} ({steric_dist:,} bp apart); low steric interference, "
                    "moderate megabase rearrangement potential under persistent DSB expression."
                )

            if dimer_bp >= 7:
                base_risk += 18.0
                high_dimers += 1
                rationale += f" Strong {dimer_bp}-bp spacer heterodimer complementarity detected."
            elif dimer_bp >= 5:
                base_risk += 8.0
                rationale += f" Mild {dimer_bp}-bp spacer complementarity."

            pair_score = round(min(99.0, max(1.0, base_risk)), 1)
            matrix[i][j] = pair_score
            matrix[j][i] = pair_score
            max_pair_risk = max(max_pair_risk, pair_score)

            if pair_score >= 60.0:
                tier = "HIGH_RISK"
            elif pair_score >= 30.0:
                tier = "MODERATE_RISK"
            else:
                tier = "LOW_RISK"

            pairwise_risks.append(
                PairwiseMultiplexRisk(
                    pair_label=f"{ta.label} × {tb.label}",
                    guide_a_label=ta.label,
                    guide_b_label=tb.label,
                    interaction_type=interaction,
                    translocation_risk_score=pair_score,
                    dimer_complementarity_bp=dimer_bp,
                    steric_distance_bp=steric_dist,
                    risk_tier=tier,
                    rationale=rationale,
                )
            )

    pairwise_risks.sort(key=lambda r: r.translocation_risk_score, reverse=True)

    tm_spread = round(max(tms) - min(tms), 1)
    gc_mean = round(sum(gcs) / len(gcs), 1)

    # Approximate single-AAV construct size: nuclease coding + promoter/polyA (0.8kb) + U6+sgRNA cassettes (0.38kb each)
    estimated_kb = round((nuc.protein_size_aa * 3.0 / 1000.0) + 0.8 + (n * 0.38), 2)
    aav_ok = estimated_kb <= 4.7

    # Overall translocation hazard increases with pair count under DSB mode
    avg_pair = sum(r.translocation_risk_score for r in pairwise_risks) / len(pairwise_risks)
    complexity_penalty = min(15.0, max(0, n - 2) * (4.5 if is_dsb_nuclease else 1.2))
    translocation_idx = round(min(99.0, (0.65 * max_pair_risk) + (0.35 * avg_pair) + complexity_penalty), 1)

    tm_penalty = max(0.0, (tm_spread - 8.0) * 1.2)
    safety_score = round(max(5.0, min(99.0, 100.0 - (0.78 * translocation_idx) - tm_penalty)), 1)

    if translocation_idx >= 60.0:
        overall_tier = "HIGH_TRANSLOCATION_RISK"
    elif translocation_idx >= 30.0:
        overall_tier = "MODERATE_MONITORING"
    else:
        overall_tier = "SAFE_COCKTAIL"

    mitigations: List[str] = []
    if is_dsb_nuclease and inter_translocations > 0:
        mitigations.append(
            "Switch from double-strand-break Cas9 to Base Editors (ABE8e/BE4max) or Prime Editing, "
            "or stagger sequential RNP electroporation (48h apart) to suppress inter-chromosomal translocations by >85%."
        )
    if steric_collisions > 0:
        mitigations.append(
            "Separate overlapping guide binding footprints by >=60 bp so adjacent Cas9 ribonucleoproteins do not sterically collide."
        )
    if high_dimers > 0:
        mitigations.append(
            "Replace spacer(s) sharing >=7 nt reverse complementarity to prevent sgRNA duplex annealing during RNP pooling."
        )
    if tm_spread > 10.0:
        mitigations.append(
            f"Cocktail Tm spread is {tm_spread}°C (>10°C). Re-balance GC-rich/AT-rich spacers for uniform R-loop kinetics."
        )
    if not aav_ok:
        mitigations.append(
            f"Estimated all-in-one cassette ({estimated_kb} kb) exceeds 4.7 kb AAV ceiling; use transient LNP mRNA or RNP electroporation"
            + (" or switch to CasMINI/SaCas9." if not nuc.aav_packageable else ".")
        )
    if not mitigations:
        mitigations.append("Multiplex cocktail exhibits balanced thermodynamics and low rearrangement risk.")

    summary = (
        f"Evaluated {n}-guide multiplex panel with {nuc.name} ({'DSB Mode' if is_dsb_nuclease else 'DSB-Free / Nickase Mode'}). "
        f"Translocation Hazard Index: {translocation_idx}/100 | Cocktail Safety Score: {safety_score}/100 ({overall_tier})."
    )

    return MultiplexAnalysisReport(
        nuclease_id=nuc.id,
        nuclease_name=nuc.name,
        is_dsb_nuclease=is_dsb_nuclease,
        guide_count=n,
        overall_safety_score=safety_score,
        overall_risk_tier=overall_tier,
        translocation_risk_index=translocation_idx,
        tm_spread_c=tm_spread,
        gc_mean_pct=gc_mean,
        estimated_payload_kb=estimated_kb,
        aav_packaging_feasible=aav_ok,
        pairwise_labels=labels,
        pairwise_matrix=matrix,
        pairwise_risks=pairwise_risks,
        mitigation_recommendations=mitigations,
        executive_summary=summary,
    )
