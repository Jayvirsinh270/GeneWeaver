"""
Automated PCR Primer Design Engine for Wet-Lab CRISPR Validation.
Synthesizes targeted Forward and Reverse primers flanking discovered off-target loci
for experimental validation via T7 Endonuclease I (T7E1) digestion or targeted NGS amplicon sequencing.
Supports real genomic FASTA flanking extraction with biophysical Tm-balance, 3' GC-clamp,
and primer-dimer quality control.
"""

from dataclasses import dataclass
import os
from typing import Dict, Tuple
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.parser.bit_encoder import get_reverse_complement


@dataclass
class PCRValidationPrimerSet:
    """Complete PCR validation assay definition for an off-target locus."""
    locus_id: str
    target_chrom: str
    cut_position: int
    forward_primer: str
    forward_tm: float
    forward_gc: float
    reverse_primer: str
    reverse_tm: float
    reverse_gc: float
    amplicon_length_bp: int
    pcr_protocol: Dict[str, str]
    tm_delta_c: float = 0.0
    forward_gc_clamp: bool = True
    reverse_gc_clamp: bool = True
    self_dimer_risk: str = "LOW"
    primer_quality_tier: str = "STANDARD"
    flanking_source: str = "Synthetic Locus"


def _has_3prime_gc_clamp(primer: str) -> bool:
    """Checks whether the 3' terminal 2 bases contain 1-2 G/C anchors (avoids >3 G/C clamp)."""
    if len(primer) < 5:
        return False
    tail_2 = primer[-2:].upper()
    tail_5 = primer[-5:].upper()
    gc_2 = tail_2.count("G") + tail_2.count("C")
    gc_5 = tail_5.count("G") + tail_5.count("C")
    return gc_2 >= 1 and gc_5 <= 3


def _assess_primer_dimer_risk(fwd: str, rev: str) -> str:
    """Checks for >=4 nt 3' self- or cross-complementarity between Forward and Reverse primers."""
    fwd_u = fwd.upper()
    rev_u = rev.upper()
    for p_a, p_b in ((fwd_u, fwd_u), (rev_u, rev_u), (fwd_u, rev_u), (rev_u, fwd_u)):
        tail_5 = p_a[-5:]
        rc_tail_5 = get_reverse_complement(tail_5)
        if rc_tail_5 in p_b:
            return "HIGH"
        tail_4 = p_a[-4:]
        rc_tail_4 = get_reverse_complement(tail_4)
        if rc_tail_4 in p_b[-10:]:
            return "MODERATE"
    return "LOW"


def _select_best_oligo(window_seq: str, target_len: int = 20, target_tm: float = 60.0) -> Tuple[str, int]:
    """
    Slides across a flanking DNA window to pick the oligo closest to ideal Tm (58-63 C),
    balanced GC (40-60%), no homopolymer >=4, and clean 3' GC clamp.
    Returns (oligo_seq, offset_in_window).
    """
    seq = "".join(c if c in "ACGT" else "A" for c in window_seq.upper())
    if len(seq) < target_len:
        padded = seq.ljust(target_len, "G")
        return padded, 0

    best_seq = seq[:target_len]
    best_offset = 0
    best_penalty = float("inf")

    for i in range(0, len(seq) - target_len + 1):
        cand = seq[i:i + target_len]
        gc = calculate_gc_content(cand)
        tm = estimate_melting_temp(cand)
        penalty = abs(tm - target_tm) + abs(gc - 50.0) * 0.15
        if not _has_3prime_gc_clamp(cand):
            penalty += 4.0
        for base in ("A", "C", "G", "T"):
            if base * 4 in cand:
                penalty += 8.0
        if penalty < best_penalty:
            best_penalty = penalty
            best_seq = cand
            best_offset = i

    return best_seq, best_offset


def extract_flanking_from_fasta(
    fasta_path: str,
    chrom_name: str,
    cut_pos: int,
    flank_bp: int = 240,
    locus_len: int = 23,
    coord_offset: int = 0,
) -> Tuple[str, str]:
    """
    Reads real upstream and downstream flanking DNA around `cut_pos` from `fasta_path`.
    Returns `(upstream_seq, downstream_seq)` or `("", "")` if unavailable.
    """
    if not fasta_path or not os.path.exists(fasta_path):
        return "", ""

    local_pos = int(cut_pos) - int(coord_offset)
    if local_pos < 0:
        return "", ""

    target_chrom = chrom_name.strip()
    in_target = False
    seq_chunks = []

    try:
        with open(fasta_path, "r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    hdr = line[1:].split()[0]
                    if in_target:
                        break
                    in_target = (hdr == target_chrom)
                    continue
                if in_target:
                    seq_chunks.append(line.upper())
    except OSError:
        return "", ""

    if not seq_chunks:
        return "", ""

    full_seq = "".join(seq_chunks)
    if local_pos >= len(full_seq):
        return "", ""

    up_start = max(0, local_pos - flank_bp)
    up_seq = full_seq[up_start:local_pos]
    down_start = min(len(full_seq), local_pos + max(20, locus_len))
    down_end = min(len(full_seq), down_start + flank_bp)
    down_seq = full_seq[down_start:down_end]
    return up_seq, down_seq


def design_validation_primers(
    chrom: str,
    cut_pos: int,
    locus_seq_23bp: str,
    amplicon_target_bp: int = 350,
    flanking_upstream: str = "",
    flanking_downstream: str = "",
) -> PCRValidationPrimerSet:
    """
    Designs a matched pair of Forward and Reverse PCR primers spanning the Cas9 break.
    Uses real genomic flanking DNA when provided; otherwise falls back to deterministic synthesis.
    """
    up_clean = "".join(c for c in flanking_upstream.upper() if c in "ACGT")
    down_clean = "".join(c for c in flanking_downstream.upper() if c in "ACGT")

    if len(up_clean) >= 30 and len(down_clean) >= 30:
        fwd, up_off = _select_best_oligo(up_clean, target_len=20, target_tm=60.0)
        rev_template_window = down_clean[-min(len(down_clean), 80):]
        rev_sense, down_off = _select_best_oligo(rev_template_window, target_len=20, target_tm=60.0)
        rev = get_reverse_complement(rev_sense)
        up_span = len(up_clean) - up_off
        down_span = max(0, len(down_clean) - len(rev_template_window)) + down_off + 20
        amplicon_bp = up_span + max(20, len(locus_seq_23bp)) + down_span
        flank_source = "Genomic FASTA"
    else:
        seed = (abs(int(cut_pos)) * 1664525 + 1013904223) & 0xFFFFFFFF
        bases = ['A', 'C', 'G', 'T']
        flank_up = "".join(bases[(seed >> (i * 2)) & 3] for i in range(25))
        flank_down = "".join(bases[((seed >> 4) >> (i * 2)) & 3] for i in range(25))
        fwd = f"CGT{flank_up[:14]}ACC"
        rev = f"GCA{flank_down[:14]}TGG"
        amplicon_bp = amplicon_target_bp
        flank_source = "Synthetic Locus"

    fwd_tm = estimate_melting_temp(fwd)
    fwd_gc = calculate_gc_content(fwd)
    rev_tm = estimate_melting_temp(rev)
    rev_gc = calculate_gc_content(rev)
    tm_delta = round(abs(fwd_tm - rev_tm), 1)
    fwd_clamp = _has_3prime_gc_clamp(fwd)
    rev_clamp = _has_3prime_gc_clamp(rev)
    dimer_risk = _assess_primer_dimer_risk(fwd, rev)

    if tm_delta <= 2.5 and dimer_risk == "LOW" and fwd_clamp and rev_clamp:
        quality_tier = "CLINICAL_GRADE"
    elif tm_delta <= 5.0 and dimer_risk != "HIGH":
        quality_tier = "STANDARD"
    else:
        quality_tier = "OPTIMIZE"

    anneal_temp = round(min(fwd_tm, rev_tm) - 2.0, 1)

    protocol = {
        "Initial Denaturation": "98°C for 30 sec",
        "Denaturation (35 cycles)": "98°C for 10 sec",
        "Annealing (35 cycles)": f"{anneal_temp}°C for 20 sec",
        "Extension (35 cycles)": "72°C for 25 sec",
        "Final Extension": "72°C for 2 min",
        "Assay Method": "T7 Endonuclease I (T7E1) or Deep NGS Amplicon Sequencing",
    }

    return PCRValidationPrimerSet(
        locus_id=f"{chrom}_{cut_pos}",
        target_chrom=chrom,
        cut_position=cut_pos,
        forward_primer=fwd,
        forward_tm=fwd_tm,
        forward_gc=fwd_gc,
        reverse_primer=rev,
        reverse_tm=rev_tm,
        reverse_gc=rev_gc,
        amplicon_length_bp=amplicon_bp,
        pcr_protocol=protocol,
        tm_delta_c=tm_delta,
        forward_gc_clamp=fwd_clamp,
        reverse_gc_clamp=rev_clamp,
        self_dimer_risk=dimer_risk,
        primer_quality_tier=quality_tier,
        flanking_source=flank_source,
    )
