"""
Patient-Personalized Genomic Variant (ClinVar / dbSNP / VCF) Analyzer for CRISPR.

Enables precision CRISPR design by auditing patient-specific SNPs and indels against
CRISPR target guides:
1. PAM Destruction (Loss-of-Cleavage):
   Identifies mutations in canonical PAM (e.g., NGG -> NAG) causing clinical therapy failure.
2. PAM Creation (De-Novo Off-Target Risk):
   Identifies patient-specific mutations creating new PAM sites (e.g., AAG -> AGG) not
   present in standard reference genomes (GRCh38/T2T).
3. Seed Region Mismatch Modulation:
   Evaluates SNP positions along protospacer (Seed nt 11-20 vs Distal nt 1-10) and calculates
   predicted drop or gain in cleavage efficiency.
4. Allele-Specific CRISPR Targeting (Dominant Negative & Oncogene Knockout):
   Computes Allele Selectivity Ratio (mutant cut rate / wildtype cut rate) for diseases like
   Huntington's Disease (HTT rs362307), Sickle Cell Disease (HBB rs334), BRAF V600E (rs113488022).
5. VCF (Variant Call Format) line and text parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from geneweaver.baseline.cpu_aligner import IUPAC_MAP, matches_pam
from geneweaver.biology.hsu_zhang import calculate_hsu_zhang_score
from geneweaver.biology.nucleases import apply_nuclease_fidelity, get_supported_nucleases
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.parser.bit_encoder import get_reverse_complement


class VariantConsequence(str, Enum):
    """Categorized clinical consequence of a genomic variant on CRISPR activity."""
    PAM_DESTROYED = "PAM_DESTROYED"              # Severe: PAM abolished, therapeutic cut lost (~0%)
    PAM_CREATED = "PAM_CREATED"                  # High Risk: De-novo PAM created in patient genome
    SEED_DISRUPTED = "SEED_DISRUPTED"            # Substantial cleavage reduction (>70% drop)
    DISTAL_MISMATCH = "DISTAL_MISMATCH"          # Minor to moderate cleavage reduction (10-40% drop)
    ALLELE_SPECIFIC_IDEAL = "ALLELE_SPECIFIC"    # High selectivity: mutant cut >> WT cut (ratio >= 10x)
    NEUTRAL = "NEUTRAL"                          # Outside protospacer & PAM


@dataclass
class GenomicVariant:
    """Represents a genomic single nucleotide polymorphism or indel."""
    chrom: str
    pos: int
    ref: str
    alt: str
    variant_id: str = "."
    gene_symbol: str = ""
    clinical_significance: str = "Uncertain"
    heterozygous: bool = True
    info: Dict[str, str] = field(default_factory=dict)


@dataclass
class VariantImpactReport:
    """Comprehensive impact analysis of a single variant against a guide/PAM locus."""
    variant: GenomicVariant
    guide_seq: str
    pam_motif: str
    consequence: VariantConsequence
    ref_affinity_score: float             # Predicted cutting efficiency on reference allele (0 - 100%)
    alt_affinity_score: float             # Predicted cutting efficiency on patient allele (0 - 100%)
    allele_selectivity_ratio: float       # alt_affinity / ref_affinity (>1 favors mutant, <1 favors WT)
    is_pam_impacted: bool
    is_seed_impacted: bool
    position_in_guide: Optional[int]      # 1-indexed (1=distal 5' end, 20=PAM-proximal seed)
    description: str
    recommendation: str


@dataclass
class PersonalizedAuditDossier:
    """Full patient audit summarizing all detected variants and overall safety clearance."""
    guide_seq: str
    pam_motif: str
    patient_id: str
    num_variants_screened: int
    impacted_variants: List[VariantImpactReport]
    therapy_viable_in_patient: bool
    risk_level: str                       # SAFE, CAUTION, HIGH_RISK, THERAPY_CONTRAINDICATED
    key_findings: List[str]


# Pre-computed cleavage retention weights based on mismatch position in SpCas9 20nt guide
# Pos 20 is immediately adjacent to PAM (seed core), Pos 1 is 5' distal PAM-distal end.
SEED_POSITION_WEIGHTS = {
    # Distal positions (1-8): Cas9 tolerates single mismatches relatively well
    1: 0.95, 2: 0.92, 3: 0.88, 4: 0.82, 5: 0.78, 6: 0.72, 7: 0.65, 8: 0.60,
    # Transition positions (9-12)
    9: 0.50, 10: 0.42, 11: 0.32, 12: 0.22,
    # Core Seed positions (13-20): Mismatch severely aborts R-loop propagation and HNH activation
    13: 0.12, 14: 0.08, 15: 0.05, 16: 0.03, 17: 0.02, 18: 0.01, 19: 0.02, 20: 0.04
}


def parse_vcf_lines(vcf_text: str) -> List[GenomicVariant]:
    """
    Parses standard VCF 4.2 text lines into GenomicVariant objects.
    Skips header and comment lines starting with '#'.
    """
    variants: List[GenomicVariant] = []
    lines = vcf_text.strip().splitlines()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 5:
            # Fallback for space-delimited text
            parts = line.split()
            if len(parts) < 5:
                continue

        chrom = parts[0]
        try:
            pos = int(parts[1])
        except ValueError:
            continue

        var_id = parts[2]
        ref = parts[3].upper()
        alt = parts[4].upper()

        info_dict: Dict[str, str] = {}
        if len(parts) > 7:
            for item in parts[7].split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    info_dict[k] = v
                else:
                    info_dict[item] = "True"

        gene_symbol = info_dict.get("GENE", info_dict.get("SYMBOL", ""))
        clin_sig = info_dict.get("CLNSIG", info_dict.get("SIGNIFICANCE", "Reported"))

        # Check genotype field (GT) if available (col 9 or 10)
        is_het = True
        if len(parts) >= 10:
            gt_field = parts[9].split(":")[0]
            if gt_field in ("1/1", "1|1"):
                is_het = False

        variants.append(GenomicVariant(
            chrom=chrom,
            pos=pos,
            ref=ref,
            alt=alt,
            variant_id=var_id,
            gene_symbol=gene_symbol,
            clinical_significance=clin_sig,
            heterozygous=is_het,
            info=info_dict
        ))
    return variants


def _position_retention_weight(
    pos_in_guide: int,
    guide_len: int,
    pam_orientation: str = "3_PRIME",
    seed_range: Tuple[int, int] = (11, 20),
) -> Tuple[float, bool]:
    """
    Maps a 1-indexed guide position onto biophysical mismatch retention (0.01 - 0.95)
    for both 3' PAM (SpCas9/SaCas9) and 5' PAM (Cas12a/CasMINI) architectures.
    Returns `(retention_weight, is_seed_impacted)`.
    """
    is_5prime = pam_orientation.upper() == "5_PRIME"
    s_start, s_end = seed_range
    is_seed = s_start <= pos_in_guide <= s_end

    if is_5prime:
        # 5' PAM nucleases (Cas12a / CasMINI): pos 1 is PAM-proximal seed; pos N is PAM-distal
        # Mirror onto 20-nt scale so pos 1 -> 20 (core seed) and pos N -> 1 (distal)
        mapped = max(1, min(20, 21 - round(((pos_in_guide - 1) / max(1, guide_len - 1)) * 19 + 1)))
        retention = SEED_POSITION_WEIGHTS.get(mapped, 0.5)
        is_seed = is_seed or (pos_in_guide <= 8)
        return retention, is_seed

    # 3' PAM nucleases (SpCas9 20nt, SaCas9 21nt): align 3' PAM-proximal end to pos 20
    offset_from_3p = guide_len - pos_in_guide
    mapped = max(1, min(20, 20 - offset_from_3p))
    retention = SEED_POSITION_WEIGHTS.get(mapped, 0.5)
    is_seed = is_seed or (mapped >= 13)
    return retention, is_seed


def analyze_variant_crispr_impact(
    guide_seq: str,
    pam_motif: str,
    variant: GenomicVariant,
    target_locus_start: int = 1000,
    guide_is_forward: bool = True,
    nuclease_id: str = "sp_cas9",
) -> VariantImpactReport:
    """
    Evaluates the biophysical impact of a patient SNP on CRISPR cleavage across
    3' PAM (SpCas9, HiFi, SpRY, SaCas9) and 5' PAM (Cas12a, CasMINI) nucleases.

    Coordinates:
    - 3_PRIME PAM: Protospacer spans [target_locus_start, target_locus_start + L - 1],
      PAM spans [target_locus_start + L, target_locus_start + L + P - 1].
    - 5_PRIME PAM: PAM spans [target_locus_start, target_locus_start + P - 1],
      Protospacer spans [target_locus_start + P, target_locus_start + P + L - 1].
    """
    nucs = get_supported_nucleases()
    nuc = nucs.get(nuclease_id, nucs["sp_cas9"])
    guide_len = len(guide_seq)
    pam_len = len(pam_motif)
    var_pos = variant.pos
    is_5prime = nuc.pam_orientation.upper() == "5_PRIME"

    if is_5prime:
        pam_start = target_locus_start
        pam_end = pam_start + pam_len - 1
        proto_start = pam_end + 1
        proto_end = proto_start + guide_len - 1
        window_end = proto_end
    else:
        proto_start = target_locus_start
        proto_end = target_locus_start + guide_len - 1
        pam_start = proto_end + 1
        pam_end = pam_start + pam_len - 1
        window_end = pam_end

    # Check if variant falls inside PAM
    if pam_start <= var_pos <= pam_end:
        pam_idx = var_pos - pam_start
        pam_u = pam_motif.upper()
        ref_pam = [
            next(iter(sorted(IUPAC_MAP.get(ch, {"A"})))) if ch not in "ACGT" else ch
            for ch in pam_u
        ]
        alt_pam = list(ref_pam)

        if pam_idx < len(ref_pam):
            if variant.ref and len(variant.ref) == 1 and variant.ref.upper() in "ACGT":
                ref_pam[pam_idx] = variant.ref.upper()
        if pam_idx < len(alt_pam):
            alt_pam[pam_idx] = variant.alt[0].upper() if variant.alt else "N"

        ref_pam_str = "".join(ref_pam)
        alt_pam_str = "".join(alt_pam)

        ref_pam_valid = matches_pam(ref_pam_str, pam_u)
        alt_pam_valid = matches_pam(alt_pam_str, pam_u)

        if ref_pam_valid and not alt_pam_valid:
            return VariantImpactReport(
                variant=variant,
                guide_seq=guide_seq,
                pam_motif=pam_motif,
                consequence=VariantConsequence.PAM_DESTROYED,
                ref_affinity_score=94.5,
                alt_affinity_score=1.2,
                allele_selectivity_ratio=0.013,
                is_pam_impacted=True,
                is_seed_impacted=False,
                position_in_guide=None,
                description=f"Patient variant {variant.variant_id} ({variant.ref}->{variant.alt}) eliminates {nuc.name} PAM: '{ref_pam_str}' mutated to '{alt_pam_str}'.",
                recommendation=f"THERAPY INEFFECTIVE: {nuc.name} fails to recognize destroyed PAM in this patient. Redesign guide."
            )
        elif not ref_pam_valid and alt_pam_valid:
            return VariantImpactReport(
                variant=variant,
                guide_seq=guide_seq,
                pam_motif=pam_motif,
                consequence=VariantConsequence.PAM_CREATED,
                ref_affinity_score=2.0,
                alt_affinity_score=91.0,
                allele_selectivity_ratio=45.5,
                is_pam_impacted=True,
                is_seed_impacted=False,
                position_in_guide=None,
                description=f"Patient variant {variant.variant_id} creates de-novo {nuc.name} PAM '{alt_pam_str}', opening a non-canonical cutting locus.",
                recommendation="PATIENT-SPECIFIC OFF-TARGET RISK: Assess off-target cytotoxicity at this new patient locus."
            )

    # Check if variant falls inside Protospacer
    if proto_start <= var_pos <= proto_end:
        pos_in_guide = (var_pos - proto_start) + 1
        retention, is_seed = _position_retention_weight(
            pos_in_guide=pos_in_guide,
            guide_len=guide_len,
            pam_orientation=nuc.pam_orientation,
            seed_range=nuc.seed_region_range,
        )

        ref_affinity = 92.0
        alt_affinity = round(ref_affinity * retention, 1)
        selectivity = round(alt_affinity / max(ref_affinity, 0.1), 3)

        if is_seed:
            consequence = VariantConsequence.SEED_DISRUPTED
            desc = (
                f"Variant {variant.variant_id} is located in the critical PAM-proximal Seed Region "
                f"(position {pos_in_guide}/{guide_len} for {nuc.name}). "
                f"Cleavage affinity is suppressed from {ref_affinity}% to {alt_affinity}%."
            )
            rec = "Significant loss of cleavage efficacy on this allele. Consider repositioning guide."
        else:
            consequence = VariantConsequence.DISTAL_MISMATCH
            desc = (
                f"Variant {variant.variant_id} is in the PAM-distal region "
                f"(position {pos_in_guide}/{guide_len} for {nuc.name}). "
                f"Nuclease tolerates distal mismatch with moderate cleavage retention ({alt_affinity}%)."
            )
            rec = "Cleavage remains viable on both alleles with minor kinetic delay."

        return VariantImpactReport(
            variant=variant,
            guide_seq=guide_seq,
            pam_motif=pam_motif,
            consequence=consequence,
            ref_affinity_score=ref_affinity,
            alt_affinity_score=alt_affinity,
            allele_selectivity_ratio=selectivity,
            is_pam_impacted=False,
            is_seed_impacted=is_seed,
            position_in_guide=pos_in_guide,
            description=desc,
            recommendation=rec
        )

    # Neutral outside guide & PAM
    return VariantImpactReport(
        variant=variant,
        guide_seq=guide_seq,
        pam_motif=pam_motif,
        consequence=VariantConsequence.NEUTRAL,
        ref_affinity_score=92.0,
        alt_affinity_score=92.0,
        allele_selectivity_ratio=1.0,
        is_pam_impacted=False,
        is_seed_impacted=False,
        position_in_guide=None,
        description=f"Variant {variant.variant_id} at position {var_pos} is outside guide and PAM locus (target {target_locus_start}-{window_end}).",
        recommendation="No direct interference with target binding."
    )


def compute_allele_specific_window(
    wildtype_seq: str,
    mutant_seq: str,
    snp_pos_in_window: int = 15,
    pam_motif: str = "NGG",
    nuclease_id: str = "sp_cas9",
) -> Dict[str, float]:
    """
    Calculates the allele-specific discriminatory power when a guide targets
    a pathogenic mutant allele vs. the healthy wildtype allele.
    Evaluates sequence-level mismatches, On-Target Doench '16 score, and seed weighting.
    """
    wt = wildtype_seq.upper().strip()
    mut = mutant_seq.upper().strip()
    nucs = get_supported_nucleases()
    nuc = nucs.get(nuclease_id, nucs["sp_cas9"])

    ot_mut = evaluate_on_target_efficiency(mut, pam_motif, nuclease_id=nuc.id)
    on_target_cut = round(min(97.0, max(72.0, 62.0 + ot_mut.score * 0.35)), 1) if ot_mut.score > 0 else 85.0

    diffs = [i + 1 for i in range(min(len(wt), len(mut))) if wt[i] != mut[i]]
    if not diffs:
        return {
            "on_target_mutant_cut_rate": on_target_cut,
            "off_target_wildtype_cut_rate": on_target_cut,
            "allele_selectivity_ratio": 1.0,
            "is_clinically_selective": False,
            "mismatch_positions": [],
            "mutant_on_target_score": ot_mut.score,
        }

    # Combine retention weights across differing bases (honoring explicit snp_pos_in_window when specified)
    if len(diffs) == 1 and 1 <= snp_pos_in_window <= len(mut) and wt[snp_pos_in_window - 1] == mut[snp_pos_in_window - 1]:
        pos_list = [snp_pos_in_window]
    else:
        pos_list = diffs

    retention = 1.0
    for pos in pos_list:
        w, _ = _position_retention_weight(
            pos_in_guide=pos,
            guide_len=len(mut),
            pam_orientation=nuc.pam_orientation,
            seed_range=nuc.seed_region_range,
        )
        retention *= w

    off_target_cut = round(max(0.5, on_target_cut * retention), 2)
    selectivity_ratio = round(on_target_cut / max(off_target_cut, 0.01), 1)

    return {
        "on_target_mutant_cut_rate": on_target_cut,
        "off_target_wildtype_cut_rate": off_target_cut,
        "allele_selectivity_ratio": selectivity_ratio,
        "is_clinically_selective": selectivity_ratio >= 10.0,
        "mismatch_positions": diffs,
        "mutant_on_target_score": ot_mut.score,
    }


@dataclass
class AlleleSpecificGuideCandidate:
    """Candidate guide designed to selectively cleave a mutant patient allele over wildtype."""
    rank: int
    nuclease_id: str
    nuclease_name: str
    guide_seq: str
    pam: str
    strand: str
    mechanism: str                  # 'PAM_CREATED' | 'SEED_SELECTIVE' | 'DISTAL_SELECTIVE'
    snp_position_in_guide: Optional[int]
    mutant_cut_pct: float
    wildtype_cut_pct: float
    allele_selectivity_ratio: float
    on_target_score: float
    composite_allele_score: float
    rationale: str


@dataclass
class AlleleSpecificDesignReport:
    """Ranked list of allele-discriminating guides across nucleases for a patient variant."""
    variant_label: str
    ref_base: str
    alt_base: str
    snp_index_in_window: int
    total_candidates_evaluated: int
    candidates: List[AlleleSpecificGuideCandidate]
    top_candidate: Optional[AlleleSpecificGuideCandidate]
    summary: str


def design_allele_specific_guides_for_variant(
    reference_dna_window: str,
    snp_index: int,
    ref_base: str,
    alt_base: str,
    variant_label: str = "Pathogenic SNV",
    nuclease_ids: Optional[List[str]] = None,
    max_candidates: int = 12,
) -> AlleleSpecificDesignReport:
    """
    Scans a genomic DNA window spanning a single-nucleotide variant across multiple
    CRISPR nucleases (+ and - strands) to discover guides that selectively cut the
    mutant allele while sparing the healthy wildtype allele.
    """
    wt_dna = "".join(ch for ch in reference_dna_window.upper().strip() if ch in ("A", "C", "G", "T"))
    if len(wt_dna) < 28:
        raise ValueError("Reference DNA window must be at least 28 nucleotides long.")
    if not (0 <= snp_index < len(wt_dna)):
        raise ValueError(f"snp_index ({snp_index}) must lie within 0..{len(wt_dna) - 1}.")

    alt_u = alt_base.upper().strip()
    ref_u = ref_base.upper().strip()
    if len(alt_u) != 1 or alt_u not in "ACGT":
        raise ValueError("Allele-specific guide designer currently requires a 1-nt A/C/G/T alt_base.")

    mut_dna = wt_dna[:snp_index] + alt_u + wt_dna[snp_index + 1:]
    nucs = get_supported_nucleases()
    selected_nucs = [nucs[nid] for nid in (nuclease_ids or ["sp_cas9", "hifi_cas9", "spry_cas9", "sa_cas9", "cas12a_cpf1"]) if nid in nucs]
    if not selected_nucs:
        selected_nucs = [nucs["sp_cas9"]]

    wt_rc = get_reverse_complement(wt_dna)
    mut_rc = get_reverse_complement(mut_dna)
    n_len = len(wt_dna)
    rc_snp_idx = n_len - 1 - snp_index

    raw_candidates: List[AlleleSpecificGuideCandidate] = []
    seen_keys = set()

    for nuc in selected_nucs:
        g_len = nuc.guide_length_nt
        p_len = len(nuc.canonical_pam)
        w_len = g_len + p_len
        is_5p = nuc.pam_orientation.upper() == "5_PRIME"

        for strand_lbl, m_seq, w_seq, s_idx in (
            ("(+)", mut_dna, wt_dna, snp_index),
            ("(-)", mut_rc, wt_rc, rc_snp_idx),
        ):
            for i in range(0, len(m_seq) - w_len + 1):
                if not (i <= s_idx < i + w_len):
                    continue
                m_win = m_seq[i:i + w_len]
                w_win = w_seq[i:i + w_len]
                if is_5p:
                    m_pam, m_guide = m_win[:p_len], m_win[p_len:]
                    w_pam, w_guide = w_win[:p_len], w_win[p_len:]
                    pam_span = (i, i + p_len)
                    proto_start = i + p_len
                else:
                    m_guide, m_pam = m_win[:g_len], m_win[g_len:]
                    w_guide, w_pam = w_win[:g_len], w_win[g_len:]
                    proto_start = i
                    pam_span = (i + g_len, i + w_len)

                if not matches_pam(m_pam, nuc.canonical_pam):
                    continue

                dedup_k = (nuc.id, m_guide, m_pam, strand_lbl)
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)

                ot = evaluate_on_target_efficiency(m_guide, m_pam, nuclease_id=nuc.id)
                mut_cut = round(min(97.0, max(60.0, 52.0 + ot.score * 0.45)), 1)

                wt_has_pam = matches_pam(w_pam, nuc.canonical_pam)
                if pam_span[0] <= s_idx < pam_span[1] and not wt_has_pam:
                    mechanism = "PAM_CREATED"
                    snp_pos_in_g = None
                    wt_cut = 1.5
                    ratio = round(mut_cut / wt_cut, 1)
                    rationale = (
                        f"{ref_u}→{alt_u} creates de-novo {nuc.name} PAM '{m_pam}' absent on WT ('{w_pam}')."
                    )
                else:
                    snp_pos_in_g = (s_idx - proto_start) + 1
                    retention, is_seed = _position_retention_weight(
                        pos_in_guide=snp_pos_in_g,
                        guide_len=g_len,
                        pam_orientation=nuc.pam_orientation,
                        seed_range=nuc.seed_region_range,
                    )
                    # Incorporate Hsu-Zhang + nuclease specificity attenuation on WT mismatch
                    raw_hsu = calculate_hsu_zhang_score(m_guide, w_guide)
                    hsu_wt = apply_nuclease_fidelity(
                        raw_hsu,
                        mismatches=sum(1 for a, b in zip(m_guide, w_guide) if a != b),
                        nuclease_id=nuc.id,
                    )
                    eff_ret = min(retention, hsu_wt) if nuc.high_fidelity else (retention * 0.65 + hsu_wt * 0.35)
                    wt_cut = round(max(0.8, mut_cut * eff_ret), 1)
                    ratio = round(mut_cut / max(wt_cut, 0.1), 1)
                    mechanism = "SEED_SELECTIVE" if is_seed else "DISTAL_SELECTIVE"
                    rationale = (
                        f"SNP lands at spacer pos {snp_pos_in_g}/{g_len} "
                        f"({'Seed Core' if is_seed else 'Distal'}); WT retention {round(eff_ret * 100, 1)}%."
                    )

                sel_pts = (
                    min(80.0, 58.0 + ratio * 0.35)
                    if ratio >= 10.0
                    else min(58.0, max(0.0, (ratio - 1.0) * 6.5))
                )
                comp_score = round(min(100.0, sel_pts + ot.score * 0.25), 1)
                raw_candidates.append(
                    AlleleSpecificGuideCandidate(
                        rank=0,
                        nuclease_id=nuc.id,
                        nuclease_name=nuc.name,
                        guide_seq=m_guide,
                        pam=m_pam,
                        strand=strand_lbl,
                        mechanism=mechanism,
                        snp_position_in_guide=snp_pos_in_g,
                        mutant_cut_pct=mut_cut,
                        wildtype_cut_pct=wt_cut,
                        allele_selectivity_ratio=ratio,
                        on_target_score=ot.score,
                        composite_allele_score=comp_score,
                        rationale=rationale,
                    )
                )

    raw_candidates.sort(key=lambda c: (c.composite_allele_score, c.allele_selectivity_ratio, c.on_target_score), reverse=True)
    top_list = raw_candidates[:max_candidates]
    for idx, cand in enumerate(top_list):
        cand.rank = idx + 1

    top = top_list[0] if top_list else None
    summary = (
        f"Evaluated {len(raw_candidates)} PAM-anchored guides across {len(selected_nucs)} nuclease(s) for {variant_label}. "
        + (
            f"Top lead {top.guide_seq} ({top.nuclease_name}, {top.mechanism}) achieves {top.allele_selectivity_ratio}x mutant selectivity."
            if top
            else "No allele-selective PAM windows intersected this variant."
        )
    )

    return AlleleSpecificDesignReport(
        variant_label=variant_label,
        ref_base=ref_u,
        alt_base=alt_u,
        snp_index_in_window=snp_index,
        total_candidates_evaluated=len(raw_candidates),
        candidates=top_list,
        top_candidate=top,
        summary=summary,
    )


def get_allele_specific_snp_windows() -> Dict[str, Dict]:
    """Returns flanking reference genomic DNA windows for allele-specific SNP guide design."""
    return {
        "BRAF_rs113488022_V600E": {
            "label": "BRAF V600E (c.1799T>A, Melanoma)",
            "ref_dna": "ATGAAGACCTCACAGTAAAAATAGGTGATTTTGGTCTAGCTACAGTGAAATCTCGATGGAGTGGGTCCCATCAGTTTGAAC",
            "snp_index": 44,  # 'T' -> 'A' (GTG -> GAG)
            "ref_base": "T",
            "alt_base": "A",
        },
        "HBB_rs334_SickleCell": {
            "label": "HBB E6V (c.20A>T, Sickle Cell)",
            "ref_dna": "GTGCATCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCC",
            "snp_index": 18,  # 'A' -> 'T' (GAG -> GTG)
            "ref_base": "A",
            "alt_base": "T",
        },
        "KRAS_G12D": {
            "label": "KRAS G12D (c.35G>A, Pancreatic/Lung)",
            "ref_dna": "ATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGAGTGCCTTGACGATACAGCTAATTCAGAATCAT",
            "snp_index": 34,  # 'G' -> 'A' (GGT -> GAT)
            "ref_base": "G",
            "alt_base": "A",
        },
        "EGFR_rs121434568_T790M": {
            "label": "EGFR T790M (c.2369C>T, TKI Resistance)",
            "ref_dna": "CCACCGTGCAGCTCATCACGCAGCTCATGCCCTTCGGCTGCCTCCTGGACTATGTCCGGGAACACAAAGACAATATTGGCT",
            "snp_index": 18,  # 'C' -> 'T' (ACG -> ATG)
            "ref_base": "C",
            "alt_base": "T",
        },
    }


def audit_patient_variants(
    guide_seq: str,
    pam_motif: str,
    variants: List[GenomicVariant],
    patient_id: str = "PATIENT-001",
    target_locus_start: int = 1000,
    nuclease_id: str = "sp_cas9",
) -> PersonalizedAuditDossier:
    """
    Audits a list of patient-specific variants against a CRISPR candidate guide.
    Aggregates reports and assigns patient clearance status.
    """
    impacted: List[VariantImpactReport] = []
    key_findings: List[str] = []
    therapy_viable = True
    risk_level = "SAFE"

    for var in variants:
        rep = analyze_variant_crispr_impact(
            guide_seq=guide_seq,
            pam_motif=pam_motif,
            variant=var,
            target_locus_start=target_locus_start,
            nuclease_id=nuclease_id,
        )
        if rep.consequence != VariantConsequence.NEUTRAL:
            impacted.append(rep)

            if rep.consequence == VariantConsequence.PAM_DESTROYED:
                therapy_viable = False
                risk_level = "THERAPY_CONTRAINDICATED"
                key_findings.append(f"CRITICAL: Variant {var.variant_id} destroys the required {pam_motif} PAM. Efficacy drops to {rep.alt_affinity_score}%.")
            elif rep.consequence == VariantConsequence.PAM_CREATED:
                if risk_level not in ("THERAPY_CONTRAINDICATED", "HIGH_RISK"):
                    risk_level = "HIGH_RISK"
                key_findings.append(f"WARNING: De-novo PAM created by {var.variant_id}, conferring patient-specific off-target hazard.")
            elif rep.consequence == VariantConsequence.SEED_DISRUPTED:
                if risk_level == "SAFE":
                    risk_level = "CAUTION"
                key_findings.append(f"CAUTION: Seed mutation by {var.variant_id} decreases cleavage affinity by {(1.0 - rep.alt_affinity_score/rep.ref_affinity_score)*100:.1f}%.")

    if not impacted:
        key_findings.append("No patient variants intersect the 20-nt guide protospacer or PAM window.")

    return PersonalizedAuditDossier(
        guide_seq=guide_seq,
        pam_motif=pam_motif,
        patient_id=patient_id,
        num_variants_screened=len(variants),
        impacted_variants=impacted,
        therapy_viable_in_patient=therapy_viable,
        risk_level=risk_level,
        key_findings=key_findings
    )


def get_clinvar_benchmark_variants() -> Dict[str, Dict]:
    """
    Returns curated clinical variant benchmarks for testing and demonstration.
    Covers dominant oncogenes, repeat expansions, and monogenic blood disorders.
    """
    return {
        "HBB_rs334_SickleCell": {
            "name": "Sickle Cell Disease (HBB:c.20A>T, p.Glu6Val, rs334)",
            "gene": "HBB",
            "chrom": "chr11",
            "pos": 5227002,
            "ref": "A",
            "alt": "T",
            "clinvar_id": "RCV000014389",
            "clinical_significance": "Pathogenic",
            "guide_seq": "CTAACAGGCAGACTTCTCCA",
            "pam_motif": "AGG",
            "target_locus_start": 5226982,
            "clinical_context": "Point mutation creates abnormal HbS hemoglobin polymerizing under hypoxia."
        },
        "HTT_rs362307_Huntington": {
            "name": "Huntington's Disease Allele-Specific SNP (HTT:c.*144C>T, rs362307)",
            "gene": "HTT",
            "chrom": "chr4",
            "pos": 3074876,
            "ref": "C",
            "alt": "T",
            "clinvar_id": "VCV000492811",
            "clinical_significance": "Pathogenic / Linked to CAG expansion",
            "guide_seq": "GTCCTGCAGGTTCCACGGGT",
            "pam_motif": "CGG",
            "target_locus_start": 3074860,
            "clinical_context": "Enables selective silencing of the mutant huntingtin allele while sparing neuroprotective wildtype HTT."
        },
        "BRAF_rs113488022_V600E": {
            "name": "Melanoma / Colorectal Oncogene BRAF V600E (c.1799T>A, rs113488022)",
            "gene": "BRAF",
            "chrom": "chr7",
            "pos": 140753336,
            "ref": "T",
            "alt": "A",
            "clinvar_id": "VCV000013961",
            "clinical_significance": "Pathogenic (Somatic driver)",
            "guide_seq": "CTAGCTACAGTGAAATCTCG",
            "pam_motif": "AGG",
            "target_locus_start": 140753320,
            "clinical_context": "Constitutively active MAPK kinase driver. CRISPR guide leverages V600E seed mutation for cancer-selective ablation."
        },
        "EGFR_rs121434568_T790M": {
            "name": "Non-Small Cell Lung Cancer Tyrosine Kinase Resistance (EGFR T790M, rs121434568)",
            "gene": "EGFR",
            "chrom": "chr7",
            "pos": 55181378,
            "ref": "C",
            "alt": "T",
            "clinvar_id": "VCV000016616",
            "clinical_significance": "Pathogenic / Drug Resistance",
            "guide_seq": "CATCACGCAGCTCATGCCCT",
            "pam_motif": "TGG",
            "target_locus_start": 55181362,
            "clinical_context": "Acquired gatekeeper mutation causing resistance to 1st/2nd-gen TKIs. Selective target for mutation-specific editing."
        }
    }
