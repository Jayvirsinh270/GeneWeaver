"""
Homology-Directed Repair (HDR) Knock-In Donor Template & Silent PAM-Shield Designer.

Designs ssODN (asymmetric Richardson et al. 2016 and symmetric) and dsDNA cassette
HDR donor templates around CRISPR double-strand breaks. Automatically:
1. Inserts substitutions, insertions (e.g., FLAG/HiBiT/EcoRI tags), or precise deletions.
2. Evaluates whether the target PAM or seed remains intact after editing (re-cutting hazard)
   and proposes synonymous (silent) PAM-blocking or seed-shielding mutations.
3. Screens for diagnostic RFLP restriction enzyme gain/loss for wet-lab gel genotyping.
4. Scores predicted HDR knock-in efficiency vs. NHEJ competition based on cut-to-edit
   distance, homology arm GC stability, secondary hairpin risk, and synthesis tier.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from geneweaver.biology.presets import calculate_gc_content
from geneweaver.parser.bit_encoder import get_reverse_complement


# Standard NCBI Translation Table 1 (DNA codons -> 1-letter amino acid)
CODON_TABLE: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

DIAGNOSTIC_RESTRICTION_ENZYMES: Dict[str, str] = {
    "EcoRI": "GAATTC",
    "BamHI": "GGATCC",
    "HindIII": "AAGCTT",
    "XhoI": "CTCGAG",
    "NheI": "GCTAGC",
    "AgeI": "ACCGGT",
    "SalI": "GTCGAC",
    "NotI": "GCGGCCGC",
}

HDR_DONOR_FORMATS: Dict[str, Dict[str, object]] = {
    "ASYMMETRIC_SSODN": {
        "label": "Asymmetric ssODN (36 nt / 91 nt — Richardson '16)",
        "left_arm_bp": 36,
        "right_arm_bp": 91,
        "strand_note": "Non-target strand ssODN with 36 nt PAM-distal / 91 nt PAM-proximal arms",
    },
    "SYMMETRIC_SSODN": {
        "label": "Symmetric ssODN (60 nt / 60 nt)",
        "left_arm_bp": 60,
        "right_arm_bp": 60,
        "strand_note": "Balanced 60 nt homology arms (standard Ultramer oligo <= 200 nt)",
    },
    "DSDNA_CASSETTE": {
        "label": "dsDNA PCR / Plasmid Donor (100+ bp arms)",
        "left_arm_bp": 100,
        "right_arm_bp": 100,
        "strand_note": "Double-stranded homology repair template for larger tag/cassette knock-ins",
    },
}


@dataclass
class SilentMutationOption:
    """Synonymous or non-coding PAM/seed blocking mutation preventing Cas9 re-cleavage."""
    applied: bool
    position_in_context: int
    original_base: str
    mutated_base: str
    original_codon: str = ""
    mutated_codon: str = ""
    amino_acid: str = ""
    mechanism: str = ""


@dataclass
class RestrictionDiagnosticSite:
    """Diagnostic restriction site gained or lost in the HDR-edited allele."""
    enzyme: str
    recognition_seq: str
    change_type: str  # "GAINED" or "LOST"
    wt_count: int
    hdr_count: int


@dataclass
class HDRDonorResult:
    """Complete HDR donor design dossier with homology arms, silent shield & RFLP QC."""
    donor_format: str
    edit_type: str
    target_context_dna: str
    cut_index: int
    edit_distance_from_cut_bp: int
    left_arm_seq: str
    payload_seq: str
    right_arm_seq: str
    full_donor_seq: str
    antisense_donor_seq: str
    total_donor_length_bp: int
    left_arm_gc_pct: float
    right_arm_gc_pct: float
    predicted_hdr_efficiency_pct: float
    hdr_quality_tier: str
    re_cut_risk_prevented: bool
    silent_mutation: SilentMutationOption
    diagnostic_enzymes: List[RestrictionDiagnosticSite] = field(default_factory=list)
    synthesis_modality: str = ""
    biophysical_notes: List[str] = field(default_factory=list)
    clinical_guidance: str = ""


def get_clinical_hdr_benchmarks() -> Dict[str, Dict[str, object]]:
    """Returns curated clinical HDR knock-in and correction benchmarks."""
    return {
        "hbb_sickle_correction": {
            "name": "HBB Sickle Cell E6V -> E6 Correction (rs334)",
            "context_dna": (
                "ACATTTGCTTCTGACACAACTGTGTTCACTAGCAACCTCAAACAGACACCATGGTGCATCTGACTCCTGTG"
                "GAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAGG"
                "TTGGTATCAAGGTTACAAGACAGGTTTAAGGAGACCAATAGAAACTGGGCATGTGGAGACAGAGAAGACTCT"
            ),
            "cut_index": 74,
            "edit_type": "SUBSTITUTION",
            "edit_offset": -4,
            "desired_seq": "A",
            "delete_length": 1,
            "donor_format": "ASYMMETRIC_SSODN",
            "reading_frame_offset": 0,
            "summary": "Reverts pathogenic GAG->GTG (Glu6Val) sickle transversion with silent PAM shield.",
        },
        "ecori_rflp_tag": {
            "name": "EcoRI Diagnostic RFLP Knock-In (6-bp Insertion)",
            "context_dna": (
                "CGTACGATCGTAGCATCGATCGATCGACTAGCTAGCATGCATGCTAGCTAGCATCGATCGTAGCTAGCGAGTCCGAGCAGAAGAAGAA"
                "AGGTTACGATCGTAGCTAGCATCGATCGATCGTAGCTAGCTAGCATGCATGCATCGTAGCTAGCATCGATCGTAGCATCGATCGTAGC"
            ),
            "cut_index": 83,
            "edit_type": "INSERTION",
            "edit_offset": 0,
            "desired_seq": "GAATTC",
            "delete_length": 0,
            "donor_format": "ASYMMETRIC_SSODN",
            "reading_frame_offset": 0,
            "summary": "Inserts a 6-bp EcoRI restriction tag directly at the Cas9 DSB for RFLP genotyping.",
        },
        "hibit_epitope_tag": {
            "name": "HiBiT 33-bp C-Terminal Luminescent Tag Knock-In",
            "context_dna": (
                "ATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGAGTGCCTTGACGATACAGCTAATTCAGAATCATTTTGTGG"
                "ACGAATATGATCCAACAATAGAGGATTCCTACAGGAAGCAAGTAGTAATTGATGGAGAAACCTGTCTCTTGGATATTCTCGACACAGC"
            ),
            "cut_index": 85,
            "edit_type": "INSERTION",
            "edit_offset": 0,
            "desired_seq": "GTGAGCGGCTGGCGGCTGTTCAAGAAGATTAGC",
            "delete_length": 0,
            "donor_format": "SYMMETRIC_SSODN",
            "reading_frame_offset": 0,
            "summary": "Knocks in an 11-aa HiBiT reporter tag (VSGWRLFKKIS) for live protein quantification.",
        },
    }


def _clean_dna(seq: str) -> str:
    """Normalizes sequence to uppercase A/C/G/T."""
    return "".join(ch for ch in (seq or "").upper().replace("U", "T") if ch in ("A", "C", "G", "T"))


def _attempt_silent_pam_shield(
    edited_dna: List[str],
    pam_start_in_edited: int,
    pam_motif: str,
    pam_orientation: str,
    reading_frame_offset: Optional[int],
    protected_positions: set,
) -> SilentMutationOption:
    """
    Mutates a PAM base (e.g., G in NGG or T in TTTV) to break Cas9/Cas12a recognition
    while preserving the encoded amino acid when `reading_frame_offset` is provided.
    """
    pam_u = pam_motif.upper()
    n_len = len(edited_dna)
    if pam_start_in_edited < 0 or pam_start_in_edited + len(pam_u) > n_len:
        return SilentMutationOption(False, -1, "", "", mechanism="PAM window outside template bounds.")

    # Candidate positions inside the PAM that strongly abolish nuclease binding
    if pam_orientation == "5_PRIME":
        candidate_offsets = [1, 2, 0]
    else:
        candidate_offsets = [2, 1]

    for off in candidate_offsets:
        pos = pam_start_in_edited + off
        if pos < 0 or pos >= n_len or pos in protected_positions:
            continue
        orig_base = edited_dna[pos]

        # Choose alternative bases that disrupt canonical PAM
        alt_bases = [b for b in ("C", "T", "A", "G") if b != orig_base]
        if pam_orientation != "5_PRIME" and off in (1, 2):
            # Prefer breaking NGG -> NCG / NGA / NGT
            alt_bases = [b for b in ("C", "T", "A") if b != orig_base]
        elif pam_orientation == "5_PRIME":
            # Prefer breaking TTTV -> TCTV / TTCV / TATV
            alt_bases = [b for b in ("C", "G", "A") if b != orig_base]

        if reading_frame_offset is None:
            new_b = alt_bases[0]
            edited_dna[pos] = new_b
            return SilentMutationOption(
                applied=True,
                position_in_context=pos,
                original_base=orig_base,
                mutated_base=new_b,
                mechanism=f"PAM-disrupting substitution ({orig_base}->{new_b} at context pos {pos}) prevents Cas9 re-cleavage.",
            )

        # Preserve amino acid translation in the active reading frame
        frame_pos = (pos - reading_frame_offset) % 3
        codon_start = pos - frame_pos
        if codon_start < 0 or codon_start + 3 > n_len:
            continue
        orig_codon = "".join(edited_dna[codon_start:codon_start + 3])
        orig_aa = CODON_TABLE.get(orig_codon, "")
        if not orig_aa:
            continue

        for new_b in alt_bases:
            cand_codon_list = list(orig_codon)
            cand_codon_list[frame_pos] = new_b
            cand_codon = "".join(cand_codon_list)
            if CODON_TABLE.get(cand_codon) == orig_aa:
                edited_dna[pos] = new_b
                return SilentMutationOption(
                    applied=True,
                    position_in_context=pos,
                    original_base=orig_base,
                    mutated_base=new_b,
                    original_codon=orig_codon,
                    mutated_codon=cand_codon,
                    amino_acid=orig_aa,
                    mechanism=(
                        f"Synonymous silent PAM shield: {orig_codon}->{cand_codon} "
                        f"(preserves p.{orig_aa}, abolishes PAM re-cutting)."
                    ),
                )

    return SilentMutationOption(
        applied=False,
        position_in_context=-1,
        original_base="",
        mutated_base="",
        mechanism="No synonymous PAM mutation available in current frame; rely on edit-induced seed disruption.",
    )


def _scan_restriction_changes(wt_seq: str, hdr_seq: str) -> List[RestrictionDiagnosticSite]:
    """Identifies diagnostic restriction enzyme sites gained or lost between WT and HDR alleles."""
    sites: List[RestrictionDiagnosticSite] = []
    for enzyme, motif in DIAGNOSTIC_RESTRICTION_ENZYMES.items():
        wt_n = wt_seq.count(motif)
        hdr_n = hdr_seq.count(motif)
        if hdr_n > wt_n:
            sites.append(RestrictionDiagnosticSite(enzyme, motif, "GAINED", wt_n, hdr_n))
        elif hdr_n < wt_n:
            sites.append(RestrictionDiagnosticSite(enzyme, motif, "LOST", wt_n, hdr_n))
    return sites


def _has_strong_hairpin(seq: str) -> bool:
    """Checks for >=6 bp internal inverted repeat stem indicative of donor folding."""
    if len(seq) < 16:
        return False
    for i in range(0, len(seq) - 12, 2):
        kmer = seq[i:i + 6]
        rc = get_reverse_complement(kmer)
        if rc in seq[i + 8:]:
            return True
    return False


def design_hdr_donor(
    target_context_dna: str,
    cut_index: int,
    edit_type: str = "SUBSTITUTION",
    desired_sequence: str = "A",
    edit_offset_from_cut: int = 0,
    delete_length: int = 1,
    donor_format: str = "ASYMMETRIC_SSODN",
    pam_motif: str = "NGG",
    pam_orientation: str = "3_PRIME",
    silent_pam_block: bool = True,
    reading_frame_offset: Optional[int] = 0,
) -> HDRDonorResult:
    """
    Designs an HDR donor template with optional synonymous PAM-blocking shield,
    diagnostic RFLP enzyme check, and cut-to-edit distance efficiency scoring.
    """
    ctx = _clean_dna(target_context_dna)
    if len(ctx) < 40:
        raise ValueError("Target context DNA must contain at least 40 valid nucleotides (A/C/G/T).")

    if not (10 <= cut_index <= len(ctx) - 10):
        raise ValueError(f"cut_index ({cut_index}) must lie within [10, {len(ctx) - 10}].")

    edit_type_u = edit_type.upper().strip()
    if edit_type_u not in ("SUBSTITUTION", "INSERTION", "DELETION"):
        raise ValueError("edit_type must be SUBSTITUTION, INSERTION, or DELETION.")

    fmt_u = donor_format.upper().strip()
    if fmt_u not in HDR_DONOR_FORMATS:
        raise ValueError(f"Unsupported donor_format '{donor_format}'.")

    desired_u = _clean_dna(desired_sequence)
    if edit_type_u in ("SUBSTITUTION", "INSERTION") and not desired_u:
        raise ValueError("desired_sequence must contain valid A/C/G/T bases for SUBSTITUTION or INSERTION.")

    fmt_cfg = HDR_DONOR_FORMATS[fmt_u]
    req_left_bp = int(fmt_cfg["left_arm_bp"])
    req_right_bp = int(fmt_cfg["right_arm_bp"])

    edit_start = max(2, min(len(ctx) - 2, cut_index + int(edit_offset_from_cut)))
    dist_from_cut = abs(edit_start - cut_index)

    # Apply requested genetic edit on mutable sequence
    if edit_type_u == "INSERTION":
        edited_chars = list(ctx[:edit_start] + desired_u + ctx[edit_start:])
        payload_start = edit_start
        payload_end = edit_start + len(desired_u)
        delta_len = len(desired_u)
    elif edit_type_u == "DELETION":
        del_len = max(1, int(delete_length))
        del_end = min(len(ctx) - 2, edit_start + del_len)
        edited_chars = list(ctx[:edit_start] + ctx[del_end:])
        payload_start = edit_start
        payload_end = edit_start
        delta_len = -(del_end - edit_start)
    else:  # SUBSTITUTION
        sub_end = min(len(ctx) - 2, edit_start + len(desired_u))
        actual_sub = desired_u[:sub_end - edit_start]
        edited_chars = list(ctx[:edit_start] + actual_sub + ctx[sub_end:])
        payload_start = edit_start
        payload_end = edit_start + len(actual_sub)
        delta_len = len(actual_sub) - (sub_end - edit_start)

    # Locate canonical PAM position relative to cut_index (Cas9 cuts 3 bp 5' of 3'-PAM; Cas12a cuts ~18-23 bp 3' of 5'-PAM)
    if pam_orientation.upper() == "5_PRIME":
        pam_start_wt = cut_index - 22
    else:
        pam_start_wt = cut_index + 3

    pam_start_edited = pam_start_wt + (delta_len if pam_start_wt >= edit_start else 0)
    protected = set(range(payload_start, payload_end))

    # Check if the edit itself already overlaps and disrupts the PAM
    edit_already_breaks_pam = any(
        pam_start_edited <= p < pam_start_edited + len(pam_motif)
        for p in range(payload_start, max(payload_start + 1, payload_end))
    )

    if not silent_pam_block:
        silent_opt = SilentMutationOption(
            applied=False,
            position_in_context=-1,
            original_base="",
            mutated_base="",
            mechanism="Silent PAM shielding disabled by user.",
        )
        recut_prevented = edit_already_breaks_pam
    elif edit_already_breaks_pam:
        silent_opt = SilentMutationOption(
            applied=False,
            position_in_context=-1,
            original_base="",
            mutated_base="",
            mechanism="Intended edit directly disrupts the PAM motif — no extra silent mutation required.",
        )
        recut_prevented = True
    else:
        silent_opt = _attempt_silent_pam_shield(
            edited_dna=edited_chars,
            pam_start_in_edited=pam_start_edited,
            pam_motif=pam_motif,
            pam_orientation=pam_orientation.upper(),
            reading_frame_offset=reading_frame_offset,
            protected_positions=protected,
        )
        recut_prevented = silent_opt.applied or (dist_from_cut <= 5)

    edited_full = "".join(edited_chars)
    arm_left_start = max(0, payload_start - req_left_bp)
    arm_right_end = min(len(edited_full), payload_end + req_right_bp)

    left_arm = edited_full[arm_left_start:payload_start]
    payload_seq = edited_full[payload_start:payload_end]
    right_arm = edited_full[payload_end:arm_right_end]
    full_donor = left_arm + payload_seq + right_arm
    antisense_donor = get_reverse_complement(full_donor)

    left_gc = calculate_gc_content(left_arm)
    right_gc = calculate_gc_content(right_arm)

    # Biophysical HDR efficiency scoring (0 - 95%)
    # Peaks when edit is <= 3 bp from DSB and drops smoothly with distance
    eff = 48.0 if fmt_u == "ASYMMETRIC_SSODN" else (42.0 if fmt_u == "SYMMETRIC_SSODN" else 34.0)
    eff -= dist_from_cut * 2.1
    if recut_prevented:
        eff += 14.0
    else:
        eff -= 12.0

    notes: List[str] = []
    if len(left_arm) < req_left_bp or len(right_arm) < req_right_bp:
        notes.append(
            f"Context window truncated homology arms to {len(left_arm)} nt / {len(right_arm)} nt "
            f"(target: {req_left_bp} / {req_right_bp} nt). Load a FASTA locus >= 240 bp for full arms."
        )
        eff -= 6.0

    if 35.0 <= left_gc <= 65.0 and 35.0 <= right_gc <= 65.0:
        eff += 6.0
        notes.append(f"Balanced homology arm GC ({left_gc}% / {right_gc}%) supports stable Rad51 strand invasion.")
    else:
        eff -= 7.0
        notes.append(f"Extreme homology arm GC ({left_gc}% / {right_gc}%) may slow annealing kinetics.")

    if _has_strong_hairpin(full_donor):
        eff -= 8.0
        notes.append("Internal >=6 bp inverted repeat detected in donor; consider Alt-R end-modified oligo.")

    if dist_from_cut > 10:
        notes.append(
            f"Edit lies {dist_from_cut} bp from the DSB (>10 bp). Expect lower HDR conversion; "
            "consider selecting a closer PAM or Prime Editing."
        )
    else:
        notes.append(f"Edit lies {dist_from_cut} bp from DSB — optimal conversion zone (<=10 bp).")

    final_eff = round(max(5.0, min(88.0, eff)), 1)
    if final_eff >= 50.0:
        tier = "HIGH_HDR"
    elif final_eff >= 30.0:
        tier = "MODERATE_HDR"
    else:
        tier = "LOW_HDR"

    wt_slice = ctx[max(0, payload_start - req_left_bp):min(len(ctx), payload_start + (payload_end - payload_start - delta_len) + req_right_bp)]
    rflp_sites = _scan_restriction_changes(wt_slice, full_donor)

    donor_len = len(full_donor)
    if fmt_u == "DSDNA_CASSETTE" or donor_len > 200:
        synth_mod = f"dsDNA Gene Fragment / Plasmid ({donor_len} bp)"
    else:
        synth_mod = f"PAGE/HPLC-Purified Phosphorothioate ssODN ({donor_len} nt)"

    guidance = (
        f"Co-deliver {synth_mod} with Cas9 RNP + NHEJ inhibitor (e.g., AZD7648 DNA-PKcs) "
        f"for {final_eff}% predicted knock-in."
        if recut_prevented
        else "WARNING: Intact PAM post-HDR permits Cas9 re-cleavage. Enable silent PAM shielding or shift cut site."
    )

    return HDRDonorResult(
        donor_format=fmt_u,
        edit_type=edit_type_u,
        target_context_dna=ctx,
        cut_index=cut_index,
        edit_distance_from_cut_bp=dist_from_cut,
        left_arm_seq=left_arm,
        payload_seq=payload_seq,
        right_arm_seq=right_arm,
        full_donor_seq=full_donor,
        antisense_donor_seq=antisense_donor,
        total_donor_length_bp=donor_len,
        left_arm_gc_pct=left_gc,
        right_arm_gc_pct=right_gc,
        predicted_hdr_efficiency_pct=final_eff,
        hdr_quality_tier=tier,
        re_cut_risk_prevented=recut_prevented,
        silent_mutation=silent_opt,
        diagnostic_enzymes=rflp_sites,
        synthesis_modality=synth_mod,
        biophysical_notes=notes,
        clinical_guidance=guidance,
    )
