"""
Cutting Frequency Determination (CFD) Scoring Engine.
Reference: Doench et al., Nature Biotechnology (2016).
Computes off-target cleavage efficiency based on position-specific RNA:DNA base mismatch
and non-canonical PAM interaction affinities, including SpRY NRN/NYN PAMs.
"""

from typing import Dict, Tuple

# Empirically measured PAM activity scores for SpCas9
PAM_WEIGHTS: Dict[str, float] = {
    "NGG": 1.000, "AGG": 1.000, "CGG": 1.000, "GGG": 1.000, "TGG": 1.000,
    "NAG": 0.259, "AAG": 0.259, "CAG": 0.259, "GAG": 0.259, "TAG": 0.259,
    "NGA": 0.069, "AGA": 0.069, "CGA": 0.069, "GGA": 0.069, "TGA": 0.069,
    "NGC": 0.022, "AGC": 0.022, "CGC": 0.022, "GGC": 0.022, "TGC": 0.022,
    "NGT": 0.017, "AGT": 0.017, "CGT": 0.017, "GGT": 0.017, "TGT": 0.017,
    "NNG": 0.005,
}

# Position-dependent average penalties for mismatches (positions 1 to 20, 1-indexed)
DEFAULT_POSITION_PENALTY = [
    0.0,
    0.95, 0.94, 0.91, 0.92, 0.90,  # Pos 1-5 (Distal: High tolerance ~0.9)
    0.85, 0.82, 0.84, 0.78, 0.75,  # Pos 6-10
    0.68, 0.62, 0.55, 0.42, 0.38,  # Pos 11-15 (Seed transition)
    0.30, 0.25, 0.20, 0.15, 0.10,  # Pos 16-20 (Seed proximal: Very low tolerance ~0.10)
]

# Base-specific mismatch multipliers (rGuide:dTarget)
BASE_PAIR_WEIGHTS: Dict[Tuple[str, str], float] = {
    ('A', 'G'): 0.85, ('G', 'A'): 0.85,
    ('C', 'T'): 0.80, ('T', 'C'): 0.80,
    ('A', 'C'): 0.55, ('C', 'A'): 0.55,
    ('G', 'T'): 0.60, ('T', 'G'): 0.60,
    ('A', 'T'): 0.50, ('T', 'A'): 0.50,
    ('C', 'G'): 0.45, ('G', 'C'): 0.45,
}


def calculate_cfd_score(
    target_guide: str,
    off_target_seq: str,
    pam: str = "NGG",
    nuclease_id: str = "sp_cas9",
) -> float:
    """
    Computes the CFD score between guide and off-target sequence.
    Multiplies base-mismatch penalties with the PAM motif affinity score.
    Supports SpCas9, SpCas9-HF1, HiFi Cas9, SpRY, SaCas9, Cas12a, and CasMINI.
    """
    if len(target_guide) != len(off_target_seq):
        raise ValueError(f"Sequences must be equal length, got {len(target_guide)} and {len(off_target_seq)}")

    pam_upper = pam.upper()
    if nuclease_id == "spry_cas9" and len(pam_upper) >= 3:
        if pam_upper[1:3] == "GG":
            pam_score = 1.0
        elif pam_upper[1] in ("A", "G", "R"):
            pam_score = 0.85
        else:
            pam_score = 0.45
    else:
        pam_score = PAM_WEIGHTS.get(pam_upper, 0.0)
        if pam_score == 0.0 and len(pam_upper) >= 3:
            pam_tail = "N" + pam_upper[1:3]
            pam_score = PAM_WEIGHTS.get(pam_tail, 0.0)

        # Alternate nuclease PAM handling
        if pam_score == 0.0:
            if pam_upper.startswith("TTT") or pam_upper.endswith("RRT") or pam_upper.endswith(("GAT", "GGT", "AAT", "AGT")):
                pam_score = 1.0

    if pam_score == 0.0:
        return 0.0

    cfd_score = pam_score
    guide_u = target_guide.upper()
    off_u = off_target_seq.upper()

    seq_len = len(guide_u)
    eval_len = min(seq_len, len(DEFAULT_POSITION_PENALTY) - 1)

    for i in range(eval_len):
        pos = i + 1
        r_base = guide_u[i]
        d_base = off_u[i]
        if r_base != d_base:
            bp_multiplier = BASE_PAIR_WEIGHTS.get((r_base, d_base), 0.60)
            pos_weight = DEFAULT_POSITION_PENALTY[pos]
            cfd_score *= pos_weight * bp_multiplier

    for i in range(eval_len, seq_len):
        if guide_u[i] != off_u[i]:
            cfd_score *= 0.5

    return float(max(0.0, min(1.0, cfd_score)))


def extract_guide_and_pam_for_cfd(
    hit_sequence: str,
    target_guide: str,
    pam_len: int,
    pam_orientation: str = "3_PRIME",
    bulge_type: str = "NONE",
) -> Tuple[str, str]:
    """
    Extracts equal-length aligned guide sequence and PAM for CFD scoring.
    Handles 5' vs 3' PAM orientation as well as 1-nt DNA and RNA bulges.
    """
    req_len = len(target_guide)
    if bulge_type == "NONE":
        if pam_orientation == "5_PRIME":
            return hit_sequence[pam_len:pam_len + req_len], hit_sequence[:pam_len]
        return hit_sequence[:req_len], (
            hit_sequence[req_len:req_len + pam_len] if len(hit_sequence) >= req_len + pam_len else "NGG"
        )

    from geneweaver.baseline.cpu_aligner import _find_best_1nt_bulge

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


def score_hit_cfd(
    target_guide: str,
    hit_sequence: str,
    pam_len: int,
    mismatches: int,
    nuclease_id: str = "sp_cas9",
    pam_orientation: str = "3_PRIME",
    bulge_type: str = "NONE",
) -> float:
    """
    Computes nuclease-adjusted CFD score for a raw alignment hit window.
    Applies canonical bulge penalty (0.45x) and high-fidelity nuclease scaling.
    """
    from geneweaver.biology.nucleases import apply_nuclease_fidelity

    cand_guide, cand_pam = extract_guide_and_pam_for_cfd(
        hit_sequence=hit_sequence,
        target_guide=target_guide,
        pam_len=pam_len,
        pam_orientation=pam_orientation,
        bulge_type=bulge_type,
    )
    raw_cfd = calculate_cfd_score(target_guide, cand_guide, pam=cand_pam, nuclease_id=nuclease_id)
    if bulge_type != "NONE":
        raw_cfd *= 0.45
    return apply_nuclease_fidelity(raw_cfd, mismatches, nuclease_id, bulge_type)


def classify_cfd_risk(score: float) -> str:
    """Classifies CFD cutting score into risk categories."""
    if score >= 0.50:
        return "HIGH_RISK"
    elif score >= 0.10:
        return "MODERATE_RISK"
    elif score >= 0.01:
        return "LOW_RISK"
    else:
        return "BENIGN"
