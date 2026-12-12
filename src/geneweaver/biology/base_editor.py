"""
Base Editing (CBE / ABE) & Prime Editing (pegRNA / epegRNA / PE3) Biophysical Simulation Engine.
Implements deamination activity windows, narrow-window editor recommendation,
codon/amino-acid impact prediction, and automated PE2/PE3/PE3b/PE4/PE5 pegRNA
+ 3' epegRNA structural stabilization architecture for DSB-free precision genome editing.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from geneweaver.biology.hdr_designer import CODON_TABLE
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.parser.bit_encoder import get_reverse_complement


@dataclass
class BaseEditorProfile:
    """Biophysical definition of a base editing fusion enzyme."""
    id: str
    name: str
    editor_type: str            # 'CBE' (Cytosine) or 'ABE' (Adenine)
    target_base: str            # 'C' or 'A'
    product_base: str           # 'T' or 'G'
    deamination_window: Tuple[int, int]  # (start, end) 1-indexed protospacer positions
    peak_positions: List[int]   # Positions with highest catalytic rate
    nickase_architecture: str   # e.g., 'Cas9n (D10A)'
    description: str
    clinical_use_case: str
    rna_off_target_tier: str = "LOW"


@dataclass
class BystanderEdit:
    """Information on an unintended bystander deamination inside the editing window."""
    position: int               # 1-indexed position in protospacer
    original_base: str
    mutated_base: str
    distance_from_target: int
    predicted_edit_rate_pct: float
    risk_level: str             # 'HIGH_BYSTANDER', 'MODERATE', 'LOW'


@dataclass
class CodonImpactSummary:
    """Predicted coding consequence of a base edit in a user-specified reading frame."""
    allele_label: str
    codon_index: int
    wt_codon: str
    edited_codon: str
    wt_aa: str
    edited_aa: str
    consequence: str            # 'SYNONYMOUS', 'MISSENSE', 'NONSENSE_STOP'


@dataclass
class BaseEditingOutcome:
    """Complete simulation result for base editing of a protospacer."""
    editor_id: str
    editor_name: str
    editor_type: str
    original_protospacer: str
    target_position: int
    target_base: str
    converted_base: str
    edited_protospacer: str
    is_target_in_window: bool
    window_range: Tuple[int, int]
    window_sequence: str
    bystanders_found: List[BystanderEdit]
    bystander_count: int
    bystander_risk_tier: str    # 'CLEAN_EDIT_NO_BYSTANDERS', 'MODERATE_BYSTANDER_RISK', 'HIGH_BYSTANDER_RISK'
    predicted_on_target_efficiency_pct: float
    product_purity_score_pct: float
    all_possible_alleles: List[str]
    biophysical_verdict: str
    remediation_guidance: str
    codon_impacts: List[CodonImpactSummary] = field(default_factory=list)


@dataclass
class BaseEditorComparisonRow:
    """Ranked comparison entry for a candidate base editor on a target position."""
    rank: int
    editor_id: str
    editor_name: str
    editor_type: str
    window_range: Tuple[int, int]
    in_window: bool
    on_target_efficiency_pct: float
    product_purity_pct: float
    bystander_count: int
    composite_rank_score: float
    verdict_tag: str


@dataclass
class BaseEditorRecommendation:
    """Automated comparison and optimal enzyme recommendation for a base-edit target."""
    target_base: str
    target_position: int
    required_modality: str
    best_editor_id: Optional[str]
    best_editor_name: str
    comparisons: List[BaseEditorComparisonRow] = field(default_factory=list)
    summary: str = ""


@dataclass
class NickingGuideCandidate:
    """Secondary nicking sgRNA (ngRNA) for PE3 / PE3b Prime Editing."""
    spacer_seq: str
    pam: str
    strand: str
    nick_offset_from_primary_bp: int
    strategy_tag: str           # 'PE3 (Opposite Strand)' or 'PE3b (Edit-Specific)'
    gc_pct: float
    quality_note: str


@dataclass
class PegRNADesign:
    """Biophysical specification for a Prime Editing guide RNA (pegRNA / epegRNA)."""
    spacer_seq_20nt: str
    scaffold_seq: str
    rtt_seq: str                # Reverse Transcription Template
    pbs_seq: str                # Primer Binding Site
    composite_pegrna_seq: str   # Spacer + Scaffold + RTT + PBS (+ optional linker + 3' epegRNA motif)
    intended_mutation: str      # e.g., 'SUBSTITUTION: T at offset +4 bp'
    pbs_length_nt: int
    pbs_tm_celsius: float
    pbs_gc_pct: float
    rtt_length_nt: int
    rtt_gc_pct: float
    nick_to_edit_distance_bp: int
    feasibility_score: float    # 0.0 to 100.0
    feasibility_tier: str       # 'OPTIMAL', 'MODERATE', 'CHALLENGING'
    recommendations: List[str]
    pe_system: str = "PE2"
    epeg_motif: str = "NONE"
    epeg_linker_seq: str = ""
    epeg_motif_seq: str = ""
    nicking_sgrnas: List[NickingGuideCandidate] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# Clinical & Bioinformatic Base Editor Registry
BASE_EDITOR_REGISTRY: Dict[str, BaseEditorProfile] = {
    "be4max": BaseEditorProfile(
        id="be4max",
        name="BE4max (Cytosine Base Editor)",
        editor_type="CBE",
        target_base="C",
        product_base="T",
        deamination_window=(4, 8),
        peak_positions=[5, 6],
        nickase_architecture="SpCas9n (D10A) + rAPOBEC1 + 2x UGI",
        description="High-efficiency cytosine base editor optimized with mammalian codons and dual uracil glycosylase inhibitors.",
        clinical_use_case="Targeted transition of C·G to T·A to introduce premature stop codons (iSTOP) or correct pathogenic mutations without DSBs.",
        rna_off_target_tier="MODERATE",
    ),
    "ancbe4max": BaseEditorProfile(
        id="ancbe4max",
        name="AncBE4max (Ancestral CBE)",
        editor_type="CBE",
        target_base="C",
        product_base="T",
        deamination_window=(4, 7),
        peak_positions=[5],
        nickase_architecture="SpCas9n (D10A) + Anc687 Deaminase",
        description="Narrower deamination window designed to minimize bystander cytosine mutations.",
        clinical_use_case="Precision correction of single cytosine disease variants located near bystander cytosines.",
        rna_off_target_tier="MODERATE",
    ),
    "ye1_be4max": BaseEditorProfile(
        id="ye1_be4max",
        name="YE1-BE4max (Ultra-Narrow CBE)",
        editor_type="CBE",
        target_base="C",
        product_base="T",
        deamination_window=(5, 6),
        peak_positions=[5, 6],
        nickase_architecture="SpCas9n (D10A) + rAPOBEC1 (W90Y/R126E) + 2x UGI",
        description="Double-mutant rAPOBEC1 (YE1) restricting cytosine deamination to a tight 2-nt window (nt 5–6) with minimal DNA/RNA off-targets.",
        clinical_use_case="High-purity single-nucleotide C→T editing when adjacent bystander cytosines sit at positions 4, 7, or 8.",
        rna_off_target_tier="NEGLIGIBLE",
    ),
    "abe8e": BaseEditorProfile(
        id="abe8e",
        name="ABE8e (Adenine Base Editor - Ultra Fast)",
        editor_type="ABE",
        target_base="A",
        product_base="G",
        deamination_window=(3, 9),
        peak_positions=[5, 6, 7],
        nickase_architecture="SpCas9n (D10A) + TadA-8e Deaminase",
        description="Ultra-high-activity adenine base editor with accelerated deamination kinetics (>1000-fold faster than ABE7.10).",
        clinical_use_case="High-potency in-vivo correction of pathogenic G·C to A·T mutations (e.g. Verve PCSK9 clinical trial).",
        rna_off_target_tier="MODERATE",
    ),
    "abe8e_v106w": BaseEditorProfile(
        id="abe8e_v106w",
        name="ABE8e-V106W (High-Specificity ABE)",
        editor_type="ABE",
        target_base="A",
        product_base="G",
        deamination_window=(4, 8),
        peak_positions=[5, 6],
        nickase_architecture="SpCas9n (D10A) + TadA-8e (V106W)",
        description="TadA-8e V106W variant preserving rapid A→G editing while suppressing transcriptome-wide RNA deamination and narrowing the window.",
        clinical_use_case="Clinical ex-vivo and LNP in-vivo A→G therapy requiring stringent RNA off-target safety.",
        rna_off_target_tier="LOW",
    ),
    "abe7_10": BaseEditorProfile(
        id="abe7_10",
        name="ABE7.10 (Standard ABE)",
        editor_type="ABE",
        target_base="A",
        product_base="G",
        deamination_window=(4, 7),
        peak_positions=[5, 6],
        nickase_architecture="SpCas9n (D10A) + TadA*7.10",
        description="Canonical high-fidelity adenine base editor with tight editing window and negligible off-target RNA deamination.",
        clinical_use_case="Ex-vivo hematopoietic cell therapy and selective point mutation repair.",
        rna_off_target_tier="NEGLIGIBLE",
    ),
}

STANDARD_SGRNA_SCAFFOLD = (
    "GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC"
)

# Engineered pegRNA 3' pseudoknot motifs (Nelson et al., Nature Biotechnology 2022)
EPEG_MOTIFS: Dict[str, Dict[str, object]] = {
    "NONE": {
        "label": "Standard pegRNA (Unmodified 3' Tail)",
        "motif_seq": "",
        "linker_seq": "",
        "stability_bonus": 0.0,
        "notes": "Canonical pegRNA without 3' exonuclease protection.",
    },
    "EVOPREQ1": {
        "label": "epegRNA + evopreQ1 Pseudoknot (Nelson '22)",
        "motif_seq": "CGCGGTTCTATCTAGTTACGCGTTAAACCAACTAGAA",
        "linker_seq": "ACTGACTG",
        "stability_bonus": 8.0,
        "notes": "37-nt modified prequeuosine1-1 riboswitch aptamer preventing 3' PBS exonuclease degradation (2-4x higher PE efficiency).",
    },
    "TMPKNOT": {
        "label": "epegRNA + tmpknot Pseudoknot (Compact)",
        "motif_seq": "GGGTCAGGAGCCCCCCCCAGTTGACCTTTTTCTG",
        "linker_seq": "AACCGTCA",
        "stability_bonus": 7.0,
        "notes": "34-nt trimmed MMLV frameshift pseudoknot stabilizing the 3' PBS extension.",
    },
}

PE_SYSTEMS: Dict[str, Dict[str, object]] = {
    "PE2": {"label": "PE2 (pegRNA Only — Zero Second Nick)", "bonus": 0.0, "needs_ngrna": False},
    "PE3": {"label": "PE3 (pegRNA + Opposite-Strand ngRNA +40–90 bp)", "bonus": 6.0, "needs_ngrna": True},
    "PE3b": {"label": "PE3b (pegRNA + Edit-Specific ngRNA, Ultra-Low Indels)", "bonus": 8.0, "needs_ngrna": True},
    "PE4max": {"label": "PE4max (PE2 + MLH1dn MMR Inhibition)", "bonus": 9.0, "needs_ngrna": False},
    "PE5max": {"label": "PE5max (PE3 + MLH1dn MMR Inhibition)", "bonus": 11.0, "needs_ngrna": True},
}


def get_supported_base_editors() -> Dict[str, BaseEditorProfile]:
    """Returns the dictionary of supported base editing enzyme systems."""
    return BASE_EDITOR_REGISTRY


def predict_base_edit_protein_impact(
    original_proto: str,
    edited_proto: str,
    bystanders: List[BystanderEdit],
    reading_frame_offset: Optional[int] = None,
) -> List[CodonImpactSummary]:
    """
    Translates codons covering the target and bystander edits when `reading_frame_offset`
    (0, 1, or 2) is provided, classifying SYNONYMOUS, MISSENSE, or NONSENSE_STOP consequences.
    """
    if reading_frame_offset is None or reading_frame_offset not in (0, 1, 2):
        return []

    orig_u = original_proto.upper()
    edit_u = edited_proto.upper()
    impacts: List[CodonImpactSummary] = []

    # Build combined bystander-inclusive allele if bystanders exist
    full_u = list(edit_u)
    for b in bystanders:
        if 0 <= b.position - 1 < len(full_u):
            full_u[b.position - 1] = b.mutated_base
    alleles = [("Clean Target Allele", edit_u)]
    if bystanders:
        alleles.append(("Co-Deaminated Bystander Allele", "".join(full_u)))

    for label, seq_var in alleles:
        for start in range(reading_frame_offset, len(orig_u) - 2, 3):
            wt_cod = orig_u[start:start + 3]
            mut_cod = seq_var[start:start + 3]
            if wt_cod == mut_cod:
                continue
            wt_aa = CODON_TABLE.get(wt_cod, "X")
            mut_aa = CODON_TABLE.get(mut_cod, "X")
            if mut_aa == "*" and wt_aa != "*":
                conseq = "NONSENSE_STOP"
            elif wt_aa == mut_aa:
                conseq = "SYNONYMOUS"
            else:
                conseq = "MISSENSE"
            impacts.append(
                CodonImpactSummary(
                    allele_label=label,
                    codon_index=(start - reading_frame_offset) // 3 + 1,
                    wt_codon=wt_cod,
                    edited_codon=mut_cod,
                    wt_aa=wt_aa,
                    edited_aa=mut_aa,
                    consequence=conseq,
                )
            )
    return impacts


def simulate_base_editing(
    protospacer_seq: str,
    target_pos: int,
    editor_id: str = "be4max",
    reading_frame_offset: Optional[int] = None,
) -> BaseEditingOutcome:
    """
    Simulates base editing, deamination window activity, bystander mutations,
    and optional coding-frame amino acid consequences.
    """
    proto = protospacer_seq.upper().strip()
    editor = BASE_EDITOR_REGISTRY.get(editor_id, BASE_EDITOR_REGISTRY["be4max"])
    w_start, w_end = editor.deamination_window

    if target_pos < 1 or target_pos > len(proto):
        raise ValueError(f"Target position {target_pos} is outside protospacer bounds (1–{len(proto)}).")

    intended_base = proto[target_pos - 1]
    is_in_window = (w_start <= target_pos <= w_end)
    w_seq = proto[w_start - 1:w_end]

    if intended_base != editor.target_base:
        on_target_rate = 0.0
    elif is_in_window:
        if target_pos in editor.peak_positions:
            on_target_rate = 88.0 if editor.id in ("abe8e", "abe8e_v106w") else (74.0 if editor.id == "ye1_be4max" else 78.0)
        else:
            on_target_rate = 62.0 if editor.id != "ye1_be4max" else 54.0
    else:
        on_target_rate = 8.0

    bystanders: List[BystanderEdit] = []
    for pos_idx in range(w_start, w_end + 1):
        if pos_idx == target_pos:
            continue
        base_at_pos = proto[pos_idx - 1]
        if base_at_pos == editor.target_base:
            dist = abs(pos_idx - target_pos)
            if pos_idx in editor.peak_positions:
                bystander_rate = 75.0 if editor.id in ("abe8e", "abe8e_v106w") else 65.0
                r_level = "HIGH_BYSTANDER"
            else:
                bystander_rate = 38.0
                r_level = "MODERATE"

            bystanders.append(BystanderEdit(
                position=pos_idx,
                original_base=base_at_pos,
                mutated_base=editor.product_base,
                distance_from_target=dist,
                predicted_edit_rate_pct=bystander_rate,
                risk_level=r_level,
            ))

    b_count = len(bystanders)
    if intended_base != editor.target_base:
        risk_tier = "INCOMPATIBLE_TARGET_BASE"
        purity = 0.0
        verdict = (
            f"Target base at position {target_pos} is '{intended_base}', whereas {editor.name} "
            f"only deaminates '{editor.target_base}' -> '{editor.product_base}'."
        )
        guidance = (
            "Switch to an ABE enzyme for 'A' targets, a CBE enzyme for 'C' targets, "
            "or target the opposite DNA strand / use Prime Editing (pegRNA)."
        )
    elif b_count == 0:
        risk_tier = "CLEAN_EDIT_NO_BYSTANDERS"
        purity = 96.0
        verdict = f"Pure single-base conversion: Only the target {editor.target_base} at position {target_pos} is present in the deamination window."
        guidance = "Excellent candidate for clinical translation. Zero bystander amino acid or splicing alterations expected."
    elif b_count == 1:
        risk_tier = "MODERATE_BYSTANDER_RISK"
        purity = round(max(35.0, 100.0 - (bystanders[0].predicted_edit_rate_pct * 0.7)), 1)
        verdict = f"1 bystander {editor.target_base} detected at position {bystanders[0].position} ({bystanders[0].predicted_edit_rate_pct}% estimated co-deamination rate)."
        guidance = "Consider using YE1-BE4max (CBE), ABE7.10 (ABE), or shifting the protospacer window to exclude the bystander."
    else:
        risk_tier = "HIGH_BYSTANDER_RISK"
        purity = round(max(15.0, 100.0 - sum(b.predicted_edit_rate_pct for b in bystanders) * 0.45), 1)
        verdict = f"High bystander heterogeneity: {b_count} bystander {editor.target_base} bases detected inside window {w_start}–{w_end}."
        guidance = "High risk of mixed codon missense alleles. Recommend YE1-BE4max, guide window shifting, or Prime Editing (pegRNA)."

    edited_list = list(proto)
    if intended_base == editor.target_base:
        edited_list[target_pos - 1] = editor.product_base
    clean_edited_seq = "".join(edited_list)

    all_alleles = [clean_edited_seq]
    if b_count > 0:
        full_mut = list(edited_list)
        for b in bystanders:
            full_mut[b.position - 1] = editor.product_base
        all_alleles.append("".join(full_mut))

    codon_impacts = predict_base_edit_protein_impact(
        proto, clean_edited_seq, bystanders, reading_frame_offset=reading_frame_offset
    )

    return BaseEditingOutcome(
        editor_id=editor.id,
        editor_name=editor.name,
        editor_type=editor.editor_type,
        original_protospacer=proto,
        target_position=target_pos,
        target_base=intended_base,
        converted_base=editor.product_base if intended_base == editor.target_base else intended_base,
        edited_protospacer=clean_edited_seq,
        is_target_in_window=is_in_window,
        window_range=editor.deamination_window,
        window_sequence=w_seq,
        bystanders_found=bystanders,
        bystander_count=b_count,
        bystander_risk_tier=risk_tier,
        predicted_on_target_efficiency_pct=on_target_rate,
        product_purity_score_pct=purity,
        all_possible_alleles=all_alleles,
        biophysical_verdict=verdict,
        remediation_guidance=guidance,
        codon_impacts=codon_impacts,
    )


def recommend_best_base_editor(
    protospacer_seq: str,
    target_pos: int,
    reading_frame_offset: Optional[int] = None,
) -> BaseEditorRecommendation:
    """
    Screens all compatible Base Editors (CBEs for 'C', ABEs for 'A') at `target_pos`
    and ranks them by on-target potency, product purity, and bystander minimization.
    """
    proto = protospacer_seq.upper().strip()
    if target_pos < 1 or target_pos > len(proto):
        raise ValueError(f"Target position {target_pos} is outside protospacer bounds (1–{len(proto)}).")

    target_base = proto[target_pos - 1]
    if target_base == "C":
        req_modality = "CBE (C·G -> T·A)"
        candidates = [e for e in BASE_EDITOR_REGISTRY.values() if e.editor_type == "CBE"]
    elif target_base == "A":
        req_modality = "ABE (A·T -> G·C)"
        candidates = [e for e in BASE_EDITOR_REGISTRY.values() if e.editor_type == "ABE"]
    else:
        return BaseEditorRecommendation(
            target_base=target_base,
            target_position=target_pos,
            required_modality="Prime Editing / Opposite-Strand CBE or ABE",
            best_editor_id=None,
            best_editor_name="None (Use Prime Editing or Antisense Strand)",
            comparisons=[],
            summary=(
                f"Position {target_pos} is '{target_base}'. Standard CBE/ABE editors only act directly on C or A; "
                f"target the antisense strand ({'C' if target_base == 'G' else 'A'}) or use Prime Editing."
            ),
        )

    rows: List[BaseEditorComparisonRow] = []
    for ed in candidates:
        res = simulate_base_editing(proto, target_pos, ed.id, reading_frame_offset=reading_frame_offset)
        rna_bonus = 2.0 if ed.rna_off_target_tier == "NEGLIGIBLE" else (1.0 if ed.rna_off_target_tier == "LOW" else 0.0)
        composite = round(
            (0.55 * res.predicted_on_target_efficiency_pct)
            + (0.45 * res.product_purity_score_pct)
            + rna_bonus
            + (4.0 if res.is_target_in_window else -25.0),
            1,
        )
        tag = (
            "Clean Window"
            if res.bystander_count == 0 and res.is_target_in_window
            else (f"{res.bystander_count} Bystander(s)" if res.is_target_in_window else "Out of Window")
        )
        rows.append(
            BaseEditorComparisonRow(
                rank=0,
                editor_id=ed.id,
                editor_name=ed.name,
                editor_type=ed.editor_type,
                window_range=ed.deamination_window,
                in_window=res.is_target_in_window,
                on_target_efficiency_pct=res.predicted_on_target_efficiency_pct,
                product_purity_pct=res.product_purity_score_pct,
                bystander_count=res.bystander_count,
                composite_rank_score=max(0.0, min(100.0, composite)),
                verdict_tag=tag,
            )
        )

    rows.sort(key=lambda r: (r.in_window, r.composite_rank_score, -r.bystander_count), reverse=True)
    for idx, r in enumerate(rows):
        r.rank = idx + 1

    best = rows[0]
    summary = (
        f"Recommended {best.editor_name} for {target_base} at nt {target_pos}: "
        f"{best.on_target_efficiency_pct}% efficiency, {best.product_purity_pct}% purity ({best.verdict_tag})."
    )
    return BaseEditorRecommendation(
        target_base=target_base,
        target_position=target_pos,
        required_modality=req_modality,
        best_editor_id=best.editor_id,
        best_editor_name=best.editor_name,
        comparisons=rows,
        summary=summary,
    )


def _scan_pe3_nicking_guides(
    downstream_dna: str,
    edit_offset_from_nick: int,
    desired_sequence: str,
    pe_system: str,
) -> List[NickingGuideCandidate]:
    """
    Scans downstream antisense strand ('CCN' PAM on forward strand -> 'NGG' on reverse)
    for secondary nicking sgRNA (ngRNA) candidates 30–100 bp downstream for PE3 / PE3b.
    """
    seq = "".join(ch for ch in downstream_dna.upper() if ch in "ACGT")
    cands: List[NickingGuideCandidate] = []
    if len(seq) < 26:
        return cands

    # On forward strand, reverse-strand 3'-NGG PAM appears as 5'-CCN followed by 20 nt
    for i in range(0, len(seq) - 23 + 1):
        if seq[i:i + 2] == "CC":
            pam_fwd = seq[i:i + 3]
            protospacer_fwd = seq[i + 3:i + 23]
            spacer_rev = get_reverse_complement(protospacer_fwd)
            pam_rev = get_reverse_complement(pam_fwd)
            # Nick on opposite strand occurs 3 bp upstream of PAM (i + 5 on forward coords)
            nick_offset = i + 6
            if 20 <= nick_offset <= 105 and "TTTT" not in spacer_rev:
                gc = calculate_gc_content(spacer_rev)
                is_pe3b = pe_system == "PE3b" and nick_offset <= max(35, edit_offset_from_nick + 24)
                cands.append(
                    NickingGuideCandidate(
                        spacer_seq=spacer_rev,
                        pam=pam_rev,
                        strand="(-)",
                        nick_offset_from_primary_bp=nick_offset,
                        strategy_tag="PE3b (Edit-Proximal)" if is_pe3b else "PE3 (Opposite Strand)",
                        gc_pct=gc,
                        quality_note="Balanced GC (40-65%)" if 40.0 <= gc <= 65.0 else f"GC {gc}%",
                    )
                )
    cands.sort(key=lambda c: (abs(c.nick_offset_from_primary_bp - 55), abs(c.gc_pct - 50.0)))
    return cands[:4]


def design_pegrna(
    target_guide: str,
    edit_type: str,
    edit_offset_from_nick: int,
    desired_sequence: str,
    flanking_downstream_dna: str = "GACGTACTGACGTACGTACTGGATCGATCGACTAGCTAGCATGCCATGGCTAGCTAGCATCGATCGTAGCATCGATCGACTAGCTAG",
    pbs_length: int = 13,
    pe_system: str = "PE2",
    epeg_motif: str = "NONE",
) -> PegRNADesign:
    """
    Designs a Prime Editing guide RNA (pegRNA or 3'-stabilized epegRNA) comprising:
    Spacer + sgRNA Scaffold + RT Template + PBS (+ optional linker + evopreQ1/tmpknot motif),
    plus secondary nicking sgRNA discovery for PE3 / PE3b / PE5max.
    """
    spacer = target_guide.upper().strip()
    edit_type_u = edit_type.upper().strip()
    desired_u = "".join(ch for ch in desired_sequence.upper().strip() if ch in "ACGT")
    down_u = "".join(ch for ch in (flanking_downstream_dna or "").upper() if ch in "ACGT")
    if len(down_u) < 20:
        down_u = (down_u + "GACGTACTGACGTACGTACTGGATCGATCGACTAGCTAGCATGCCATGGCTAGCTAG")[:40]

    # 1. Design Primer Binding Site (PBS) upstream of nick (nt 17/18)
    nick_idx = min(17, len(spacer))
    start_pbs = max(0, nick_idx - pbs_length)
    pbs_candidate = spacer[start_pbs:nick_idx]
    pbs_seq = get_reverse_complement(pbs_candidate)
    pbs_tm = estimate_melting_temp(pbs_seq)
    pbs_gc = calculate_gc_content(pbs_seq)

    # 2. Design Reverse Transcription Template (RTT) on the RT-synthesized strand
    # Includes pre-edit bridge (from nick to edit) + edit + 12 nt post-edit homology arm
    bridge_len = max(0, min(len(down_u), edit_offset_from_nick))
    pre_edit = down_u[:bridge_len]
    post_start = bridge_len + (1 if edit_type_u == "SUBSTITUTION" else (max(1, len(desired_u)) if edit_type_u == "DELETION" else 0))
    homology_arm = down_u[post_start:post_start + 12]
    if len(homology_arm) < 10:
        homology_arm = (homology_arm + "GACGTACGTACT")[:12]

    if edit_type_u == "DELETION":
        rtt_sense = f"{pre_edit}{homology_arm}"
        intended_str = f"DELETION: {max(1, len(desired_u))} bp at offset +{edit_offset_from_nick} bp"
    else:
        rtt_sense = f"{pre_edit}{desired_u}{homology_arm}"
        intended_str = f"{edit_type_u}: '{desired_u}' at offset +{edit_offset_from_nick} bp"

    # RTT in the pegRNA is reverse-complemented relative to the PAM-containing sense strand
    rtt_seq = get_reverse_complement(rtt_sense)
    rtt_gc = calculate_gc_content(rtt_seq)

    # 3. Resolve PE system & 3' epegRNA motif
    pe_sys = pe_system if pe_system in PE_SYSTEMS else "PE2"
    motif_key = epeg_motif.upper().strip() if epeg_motif.upper().strip() in EPEG_MOTIFS else "NONE"
    motif_info = EPEG_MOTIFS[motif_key]
    linker_seq = str(motif_info["linker_seq"])
    motif_seq = str(motif_info["motif_seq"])
    composite = f"{spacer}{STANDARD_SGRNA_SCAFFOLD}{rtt_seq}{pbs_seq}{linker_seq}{motif_seq}"

    # 4. Biophysical Feasibility Scoring & QC Warnings
    recs: List[str] = []
    warnings: List[str] = []
    score = 86.0 + float(motif_info["stability_bonus"]) + float(PE_SYSTEMS[pe_sys]["bonus"])

    if 28.0 <= pbs_tm <= 38.0:
        recs.append(f"PBS melting temperature ({pbs_tm}°C) is in optimal flap hybridization window (30–38°C).")
    else:
        score -= 14.0
        recs.append(f"PBS melting temperature ({pbs_tm}°C) is outside ideal range; adjust PBS length to 12–14 nt.")

    if abs(edit_offset_from_nick) <= 10:
        recs.append(f"Nick-to-edit distance (+{edit_offset_from_nick} bp) yields high prime editing efficiency.")
    else:
        score -= 14.0
        recs.append(f"Large distance from nick (+{edit_offset_from_nick} bp) may attenuate RT extension rate.")

    if 40.0 <= rtt_gc <= 65.0:
        recs.append(f"RTT GC content ({rtt_gc}%) prevents secondary structure interference.")
    else:
        score -= 8.0
        recs.append(f"RTT GC content ({rtt_gc}%) may cause flap secondary structure.")

    if rtt_seq.startswith("C"):
        score -= 6.0
        warnings.append("First base of RTT (3' end of RT product) is 'C' — can reduce prime editing efficiency (Anzalone '19). Adjust homology arm length by ±1 nt.")
    if "TTTT" in f"{rtt_seq}{pbs_seq}":
        score -= 12.0
        warnings.append("Internal 'TTTT' motif in RTT/PBS causes premature Pol-III U6 transcription termination.")
    if motif_key != "NONE":
        recs.append(f"3' epegRNA protection ({motif_key}) shields PBS from exonuclease degradation (+{motif_info['stability_bonus']:.0f} pts).")

    nicking_cands = (
        _scan_pe3_nicking_guides(down_u, edit_offset_from_nick, desired_u, pe_sys)
        if PE_SYSTEMS[pe_sys]["needs_ngrna"]
        else []
    )
    if PE_SYSTEMS[pe_sys]["needs_ngrna"] and not nicking_cands:
        warnings.append(f"{pe_sys} selected, but no downstream NGG nicking sgRNA was found in the provided flanking window.")

    score = max(20.0, min(99.0, score))
    tier = "OPTIMAL" if score >= 80 else ("MODERATE" if score >= 60 else "CHALLENGING")

    return PegRNADesign(
        spacer_seq_20nt=spacer,
        scaffold_seq=STANDARD_SGRNA_SCAFFOLD,
        rtt_seq=rtt_seq,
        pbs_seq=pbs_seq,
        composite_pegrna_seq=composite,
        intended_mutation=intended_str,
        pbs_length_nt=len(pbs_seq),
        pbs_tm_celsius=pbs_tm,
        pbs_gc_pct=pbs_gc,
        rtt_length_nt=len(rtt_seq),
        rtt_gc_pct=rtt_gc,
        nick_to_edit_distance_bp=edit_offset_from_nick,
        feasibility_score=round(score, 1),
        feasibility_tier=tier,
        recommendations=recs,
        pe_system=pe_sys,
        epeg_motif=motif_key,
        epeg_linker_seq=linker_seq,
        epeg_motif_seq=motif_seq,
        nicking_sgrnas=nicking_cands,
        warnings=warnings,
    )
