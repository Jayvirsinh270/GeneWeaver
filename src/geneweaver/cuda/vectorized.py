"""
Vectorized SIMD/NumPy Bidirectional CRISPR Alignment Engine.
Pre-filters genomic byte arrays via C-speed IUPAC PAM masks, evaluates guide
mismatches with vectorized uint8 array operations across (+) and (-) strands,
and optionally detects 1-nt DNA/RNA bulges.
"""

from typing import Dict, List, Set, Tuple
import numpy as np

from geneweaver.baseline.cpu_aligner import IUPAC_MAP, OffTargetHit, _find_best_1nt_bulge
from geneweaver.biology.hsu_zhang import calculate_hsu_zhang_score, classify_risk_tier
from geneweaver.biology.nucleases import apply_nuclease_fidelity
from geneweaver.parser.bit_encoder import get_reverse_complement


# Precompute 256-entry boolean lookup tables for every IUPAC symbol
_IUPAC_BYTE_MASKS: Dict[str, np.ndarray] = {}
for _sym, _bases in IUPAC_MAP.items():
    _mask = np.zeros(256, dtype=bool)
    for _b in _bases:
        _mask[ord(_b)] = True
        _mask[ord(_b.lower())] = True
    _IUPAC_BYTE_MASKS[_sym] = _mask

# Precompute reverse-complement IUPAC lookup tables
_COMP_CHAR = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 'N': 'N'}
_COMPLEMENT_BYTE = np.full(256, ord('N'), dtype=np.uint8)
for _src, _dst in _COMP_CHAR.items():
    _COMPLEMENT_BYTE[ord(_src)] = ord(_dst)
    _COMPLEMENT_BYTE[ord(_src.lower())] = ord(_dst)

_RC_IUPAC_MASKS: Dict[str, np.ndarray] = {}
for _sym, _bases in IUPAC_MAP.items():
    _rc_mask = np.zeros(256, dtype=bool)
    for _b in _bases:
        _cb = _COMP_CHAR.get(_b, 'N')
        _rc_mask[ord(_cb)] = True
        _rc_mask[ord(_cb.lower())] = True
    _RC_IUPAC_MASKS[_sym] = _rc_mask

# Uppercase normalization lookup table so lowercase FASTA bases match transparently
_UPPER_BYTE = np.arange(256, dtype=np.uint8)
for _ch in "acgtunrykmswbdhv":
    _UPPER_BYTE[ord(_ch)] = ord(_ch.upper())


def _pam_candidate_indices(
    seq_u8: np.ndarray,
    pam_motif: str,
    window_len: int,
    pam_start: int,
    reverse: bool,
) -> np.ndarray:
    """Returns 0-indexed window start positions whose PAM matches `pam_motif`."""
    n = len(seq_u8)
    n_win = n - window_len + 1
    if n_win <= 0:
        return np.empty(0, dtype=np.int64)

    p_len = len(pam_motif)
    mask = np.ones(n_win, dtype=bool)
    masks_map = _RC_IUPAC_MASKS if reverse else _IUPAC_BYTE_MASKS

    for k, p_char in enumerate(pam_motif):
        rel_pos = (window_len - 1 - (pam_start + k)) if reverse else (pam_start + k)
        char_mask = masks_map.get(p_char, masks_map['N'])
        mask &= char_mask[seq_u8[rel_pos:rel_pos + n_win]]
        if not mask.any():
            return np.empty(0, dtype=np.int64)

    return np.flatnonzero(mask)


def vectorized_align_bytes(
    genome_bytes: np.ndarray,
    target_guide: str,
    pam_motif: str = "NGG",
    max_mismatches: int = 4,
    pam_orientation: str = "3_PRIME",
    scan_reverse_strand: bool = True,
    include_bulges: bool = False,
    nuclease_id: str = "sp_cas9",
    chrom_name: str = "chr1",
    global_offset: int = 0,
) -> List[OffTargetHit]:
    """
    High-speed vectorized alignment across (+) and optional (-) strands.
    Returns OffTargetHit objects sorted by global_pos.
    """
    seq_u8 = _UPPER_BYTE[genome_bytes]
    n = len(seq_u8)
    guide = target_guide.upper()
    pam = pam_motif.upper()
    g_len = len(guide)
    p_len = len(pam)
    w_len = g_len + p_len
    is_5prime = (pam_orientation.upper() == "5_PRIME")

    hits: List[OffTargetHit] = []
    exact_coords: Set[Tuple[int, str]] = set()
    guide_bytes = np.frombuffer(guide.encode("ascii"), dtype=np.uint8)
    rc_guide_bytes = _COMPLEMENT_BYTE[guide_bytes]

    pam_start = 0 if is_5prime else g_len
    guide_start = p_len if is_5prime else 0

    # 1. Exact-length mismatch scan across (+) and (-) strands
    if n >= w_len:
        strand_configs = [("(+)", False, guide_bytes)]
        if scan_reverse_strand:
            strand_configs.append(("(-)", True, rc_guide_bytes))

        for strand_lbl, is_rev, cmp_guide_bytes in strand_configs:
            cand_idx = _pam_candidate_indices(seq_u8, pam, w_len, pam_start, reverse=is_rev)
            if len(cand_idx) == 0:
                continue

            if is_rev:
                offsets = (w_len - 1) - np.arange(guide_start, guide_start + g_len, dtype=np.int64)
            else:
                offsets = np.arange(guide_start, guide_start + g_len, dtype=np.int64)

            windows = seq_u8[cand_idx[:, None] + offsets[None, :]]
            mm_counts = np.count_nonzero(windows != cmp_guide_bytes[None, :], axis=1)
            valid_sel = np.flatnonzero(mm_counts <= max_mismatches)

            for sel_i in valid_sel:
                pos = int(cand_idx[sel_i])
                m = int(mm_counts[sel_i])
                raw_win = seq_u8[pos:pos + w_len].tobytes().decode("ascii")
                cand_win = get_reverse_complement(raw_win) if is_rev else raw_win
                cand_guide = cand_win[guide_start:guide_start + g_len]

                raw_hsu = calculate_hsu_zhang_score(guide, cand_guide)
                hsu = apply_nuclease_fidelity(raw_hsu, m, nuclease_id, "NONE")
                g_pos = global_offset + pos
                exact_coords.add((g_pos, strand_lbl))
                hits.append(OffTargetHit(
                    chrom_name=chrom_name,
                    global_pos=g_pos,
                    strand=strand_lbl,
                    mismatches=m,
                    sequence=cand_win,
                    hsu_score=hsu,
                    risk_tier=classify_risk_tier(hsu),
                    bulge_type="NONE",
                ))

    # 2. Optional 1-nt DNA / RNA Bulge Search (pre-filtered by vectorized PAM mask)
    if include_bulges and max_mismatches >= 1:
        strands = ["(+)"] + (["(-)"] if scan_reverse_strand else [])

        # 2a. 1-nt DNA bulge (window = w_len + 1)
        dna_w_len = w_len + 1
        dna_pam_start = 0 if is_5prime else (g_len + 1)
        dna_guide_start = p_len if is_5prime else 0
        if n >= dna_w_len:
            for strand_lbl in strands:
                is_rev = (strand_lbl == "(-)")
                cand_idx = _pam_candidate_indices(seq_u8, pam, dna_w_len, dna_pam_start, reverse=is_rev)
                for pos_np in cand_idx:
                    pos = int(pos_np)
                    g_pos = global_offset + pos
                    if (g_pos, strand_lbl) in exact_coords:
                        continue
                    raw_win = seq_u8[pos:pos + dna_w_len].tobytes().decode("ascii")
                    cand_win = get_reverse_complement(raw_win) if is_rev else raw_win
                    b_guide = cand_win[dna_guide_start:dna_guide_start + g_len + 1]
                    eff_m, aligned_seq = _find_best_1nt_bulge(guide, b_guide, "DNA_BULGE", max_mismatches)
                    if eff_m >= 0:
                        raw_hsu = calculate_hsu_zhang_score(guide, aligned_seq) * 0.45
                        hsu = apply_nuclease_fidelity(raw_hsu, eff_m, nuclease_id, "DNA_BULGE")
                        hits.append(OffTargetHit(
                            chrom_name=chrom_name,
                            global_pos=g_pos,
                            strand=strand_lbl,
                            mismatches=eff_m,
                            sequence=cand_win,
                            hsu_score=hsu,
                            risk_tier=classify_risk_tier(hsu),
                            bulge_type="DNA_BULGE",
                        ))

        # 2b. 1-nt RNA bulge (window = w_len - 1)
        rna_w_len = w_len - 1
        rna_pam_start = 0 if is_5prime else (g_len - 1)
        rna_guide_start = p_len if is_5prime else 0
        if w_len > p_len + 2 and n >= rna_w_len:
            for strand_lbl in strands:
                is_rev = (strand_lbl == "(-)")
                cand_idx = _pam_candidate_indices(seq_u8, pam, rna_w_len, rna_pam_start, reverse=is_rev)
                for pos_np in cand_idx:
                    pos = int(pos_np)
                    g_pos = global_offset + pos
                    if (g_pos, strand_lbl) in exact_coords:
                        continue
                    raw_win = seq_u8[pos:pos + rna_w_len].tobytes().decode("ascii")
                    cand_win = get_reverse_complement(raw_win) if is_rev else raw_win
                    b_guide = cand_win[rna_guide_start:rna_guide_start + g_len - 1]
                    eff_m, aligned_seq = _find_best_1nt_bulge(guide, b_guide, "RNA_BULGE", max_mismatches)
                    if eff_m >= 0:
                        raw_hsu = calculate_hsu_zhang_score(guide, aligned_seq) * 0.45
                        hsu = apply_nuclease_fidelity(raw_hsu, eff_m, nuclease_id, "RNA_BULGE")
                        hits.append(OffTargetHit(
                            chrom_name=chrom_name,
                            global_pos=g_pos,
                            strand=strand_lbl,
                            mismatches=eff_m,
                            sequence=cand_win,
                            hsu_score=hsu,
                            risk_tier=classify_risk_tier(hsu),
                            bulge_type="RNA_BULGE",
                        ))

    hits.sort(key=lambda h: (h.global_pos, h.strand))
    return hits
