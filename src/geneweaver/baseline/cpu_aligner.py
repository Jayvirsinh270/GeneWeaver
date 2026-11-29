"""
CPU Reference Alignment Engine (Pure Python Baseline).
Implements bidirectional (+ / -) strand sliding-window alignment with IUPAC PAM recognition,
substitution mismatch counting, and optional 1-nt DNA/RNA bulge detection.
"""

import time
from dataclasses import dataclass
from typing import List, Tuple
from geneweaver.biology.hsu_zhang import calculate_hsu_zhang_score, classify_risk_tier
from geneweaver.biology.nucleases import apply_nuclease_fidelity
from geneweaver.parser.bit_encoder import get_reverse_complement
from geneweaver.parser.fasta_streamer import FastaStreamer


@dataclass
class OffTargetHit:
    """Represents a validated off-target alignment."""
    chrom_name: str
    global_pos: int          # Global 0-indexed chromosome coordinate on (+) reference
    strand: str              # '(+)' or '(-)'
    mismatches: int          # Number of mismatching bases (0 to max_mismatches)
    sequence: str            # Target locus sequence in 5'->3' orientation of matched strand
    hsu_score: float         # Hsu-Zhang cutting probability (0.0 to 1.0)
    risk_tier: str           # 'HIGH_RISK', 'MODERATE_RISK', 'LOW_RISK', 'BENIGN'
    bulge_type: str = "NONE" # 'NONE', 'DNA_BULGE', or 'RNA_BULGE'


@dataclass
class AlignmentMetrics:
    """Captures empirical execution telemetry for benchmarking."""
    total_base_pairs: int
    elapsed_seconds: float
    throughput_bp_per_sec: float
    throughput_mbp_per_sec: float
    total_candidates_found: int
    high_risk_count: int


IUPAC_MAP = {
    'A': {'A'}, 'C': {'C'}, 'G': {'G'}, 'T': {'T'},
    'R': {'A', 'G'}, 'Y': {'C', 'T'}, 'S': {'G', 'C'}, 'W': {'A', 'T'},
    'K': {'G', 'T'}, 'M': {'A', 'C'}, 'B': {'C', 'G', 'T'}, 'D': {'A', 'G', 'T'},
    'H': {'A', 'C', 'T'}, 'V': {'A', 'C', 'G'}, 'N': {'A', 'C', 'G', 'T'},
}


def matches_pam(seq_pam: str, motif: str) -> bool:
    """Checks whether a sequence PAM matches an IUPAC degenerate motif."""
    if len(seq_pam) != len(motif):
        return False
    for s_char, m_char in zip(seq_pam.upper(), motif.upper()):
        allowed = IUPAC_MAP.get(m_char, {'A', 'C', 'G', 'T'})
        if s_char not in allowed:
            return False
    return True


def _find_best_1nt_bulge(guide: str, locus_guide: str, bulge_mode: str, max_mismatches: int) -> Tuple[int, str]:
    """
    Checks for a 1-nt DNA bulge (len(locus_guide) == len(guide) + 1)
    or 1-nt RNA bulge (len(locus_guide) == len(guide) - 1).
    Returns (best_mismatches, best_aligned_guide_len_seq) or (-1, "") if none <= max_mismatches.
    """
    g_len = len(guide)
    best_m = max_mismatches + 1
    best_seq = ""

    if bulge_mode == "DNA_BULGE" and len(locus_guide) == g_len + 1:
        for skip in range(1, g_len):
            collapsed = locus_guide[:skip] + locus_guide[skip + 1:]
            m = sum(1 for a, b in zip(guide, collapsed) if a != b)
            # Bulge itself adds 1 structural edit penalty against max_mismatches
            if m + 1 <= max_mismatches and m < best_m:
                best_m = m
                best_seq = collapsed
                if best_m == 0:
                    break
    elif bulge_mode == "RNA_BULGE" and len(locus_guide) == g_len - 1:
        for skip in range(1, g_len - 1):
            g_collapsed = guide[:skip] + guide[skip + 1:]
            m = sum(1 for a, b in zip(g_collapsed, locus_guide) if a != b)
            if m + 1 <= max_mismatches and m < best_m:
                best_m = m
                # Pad back to g_len at the bulged position with a mismatching placeholder for scoring
                pad_base = "A" if guide[skip] != "A" else "C"
                best_seq = locus_guide[:skip] + pad_base + locus_guide[skip:]
                if best_m == 0:
                    break

    if best_m <= max_mismatches and best_seq:
        return best_m + 1, best_seq
    return -1, ""


class CpuAligner:
    """
    Pure Python reference alignment engine implementing a bidirectional sliding window
    over genomic sequences with PAM recognition, mismatch counting, and optional bulge search.
    Supports SpCas9, SpCas9-HF1, HiFi Cas9, SpRY, SaCas9, Cas12a/Cpf1, and CasMINI.
    """
    def __init__(
        self,
        target_guide: str,
        pam_motif: str = "NGG",
        max_mismatches: int = 4,
        pam_orientation: str = "3_PRIME",
        scan_reverse_strand: bool = True,
        include_bulges: bool = False,
        nuclease_id: str = "sp_cas9",
    ):
        self.target_guide = target_guide.upper()
        self.pam_motif = pam_motif.upper()
        self.max_mismatches = max_mismatches
        self.pam_orientation = pam_orientation.upper()
        self.scan_reverse_strand = scan_reverse_strand
        self.include_bulges = include_bulges
        self.nuclease_id = nuclease_id
        self.guide_len = len(self.target_guide)
        self.pam_len = len(self.pam_motif)
        self.window_size = self.guide_len + self.pam_len

    def _pam_matches_fast(self, win_pam: str) -> bool:
        if self.pam_motif == "NGG":
            return len(win_pam) == 3 and win_pam[1] == 'G' and win_pam[2] == 'G'
        return matches_pam(win_pam, self.pam_motif)

    def _evaluate_window(
        self,
        window: str,
        chrom_name: str,
        global_pos: int,
        strand: str,
    ) -> List[OffTargetHit]:
        hits: List[OffTargetHit] = []
        guide = self.target_guide
        g_len = self.guide_len
        p_len = self.pam_len
        max_m = self.max_mismatches
        is_5prime = (self.pam_orientation == "5_PRIME")

        if is_5prime:
            win_pam = window[:p_len]
            win_guide = window[p_len:]
        else:
            win_guide = window[:g_len]
            win_pam = window[g_len:]

        if not self._pam_matches_fast(win_pam):
            return hits

        mismatches = 0
        for j in range(g_len):
            if win_guide[j] != guide[j]:
                mismatches += 1
                if mismatches > max_m:
                    break

        if mismatches <= max_m:
            raw_hsu = calculate_hsu_zhang_score(guide, win_guide)
            hsu_score = apply_nuclease_fidelity(raw_hsu, mismatches, self.nuclease_id, "NONE")
            hits.append(OffTargetHit(
                chrom_name=chrom_name,
                global_pos=global_pos,
                strand=strand,
                mismatches=mismatches,
                sequence=window,
                hsu_score=hsu_score,
                risk_tier=classify_risk_tier(hsu_score),
                bulge_type="NONE",
            ))
        return hits

    def align_sequence(self, sequence: str, chrom_name: str = "chr1", start_offset: int = 0) -> List[OffTargetHit]:
        """
        Scans a sequence string in pure Python across (+) and optionally (-) strands,
        checking substitution mismatches and optional 1-nt DNA/RNA bulges.
        """
        hits: List[OffTargetHit] = []
        seq = sequence.upper()
        n = len(seq)
        w_len = self.window_size
        g_len = self.guide_len
        p_len = self.pam_len
        max_m = self.max_mismatches
        is_5prime = (self.pam_orientation == "5_PRIME")

        exact_coords = set()

        for i in range(n - w_len + 1):
            window = seq[i:i + w_len]
            fwd_hits = self._evaluate_window(window, chrom_name, start_offset + i, "(+)")
            if fwd_hits:
                hits.extend(fwd_hits)
                exact_coords.add((start_offset + i, "(+)"))

            if self.scan_reverse_strand:
                rc_win = get_reverse_complement(window)
                rev_hits = self._evaluate_window(rc_win, chrom_name, start_offset + i, "(-)")
                if rev_hits:
                    hits.extend(rev_hits)
                    exact_coords.add((start_offset + i, "(-)"))

        # Optional 1-nt DNA/RNA Bulge Scan
        if self.include_bulges and max_m >= 1:
            # 1-nt DNA bulge (window = w_len + 1)
            if n >= w_len + 1:
                for i in range(n - w_len):
                    w_dna = seq[i:i + w_len + 1]
                    strands_to_check = [("(+) ", "(+)", w_dna)]
                    if self.scan_reverse_strand:
                        strands_to_check.append(("(-) ", "(-)", get_reverse_complement(w_dna)))
                    for _, strand_lbl, cand_w in strands_to_check:
                        if (start_offset + i, strand_lbl) in exact_coords:
                            continue
                        b_pam = cand_w[:p_len] if is_5prime else cand_w[g_len + 1:]
                        if not self._pam_matches_fast(b_pam):
                            continue
                        b_guide = cand_w[p_len:] if is_5prime else cand_w[:g_len + 1]
                        eff_m, aligned_seq = _find_best_1nt_bulge(self.target_guide, b_guide, "DNA_BULGE", max_m)
                        if eff_m >= 0:
                            raw_hsu = calculate_hsu_zhang_score(self.target_guide, aligned_seq) * 0.45
                            hsu = apply_nuclease_fidelity(raw_hsu, eff_m, self.nuclease_id, "DNA_BULGE")
                            hits.append(OffTargetHit(
                                chrom_name=chrom_name,
                                global_pos=start_offset + i,
                                strand=strand_lbl,
                                mismatches=eff_m,
                                sequence=cand_w,
                                hsu_score=hsu,
                                risk_tier=classify_risk_tier(hsu),
                                bulge_type="DNA_BULGE",
                            ))

            # 1-nt RNA bulge (window = w_len - 1)
            if w_len > p_len + 2 and n >= w_len - 1:
                for i in range(n - (w_len - 1) + 1):
                    w_rna = seq[i:i + w_len - 1]
                    strands_to_check = [("(+) ", "(+)", w_rna)]
                    if self.scan_reverse_strand:
                        strands_to_check.append(("(-) ", "(-)", get_reverse_complement(w_rna)))
                    for _, strand_lbl, cand_w in strands_to_check:
                        if (start_offset + i, strand_lbl) in exact_coords:
                            continue
                        b_pam = cand_w[:p_len] if is_5prime else cand_w[g_len - 1:]
                        if not self._pam_matches_fast(b_pam):
                            continue
                        b_guide = cand_w[p_len:] if is_5prime else cand_w[:g_len - 1]
                        eff_m, aligned_seq = _find_best_1nt_bulge(self.target_guide, b_guide, "RNA_BULGE", max_m)
                        if eff_m >= 0:
                            raw_hsu = calculate_hsu_zhang_score(self.target_guide, aligned_seq) * 0.45
                            hsu = apply_nuclease_fidelity(raw_hsu, eff_m, self.nuclease_id, "RNA_BULGE")
                            hits.append(OffTargetHit(
                                chrom_name=chrom_name,
                                global_pos=start_offset + i,
                                strand=strand_lbl,
                                mismatches=eff_m,
                                sequence=cand_w,
                                hsu_score=hsu,
                                risk_tier=classify_risk_tier(hsu),
                                bulge_type="RNA_BULGE",
                            ))

        return hits

    def benchmark_chunk_stream(self, streamer: FastaStreamer, fasta_path: str) -> Tuple[List[OffTargetHit], AlignmentMetrics]:
        """Executes a complete scan across a streaming FASTA file, recording execution time."""
        all_hits: List[OffTargetHit] = []
        total_bp = 0
        start_time = time.perf_counter()

        for chunk in streamer.stream_chunks(fasta_path):
            chunk_hits = self.align_sequence(
                sequence=chunk.sequence,
                chrom_name=chunk.chrom_name,
                start_offset=chunk.global_start,
            )

            if not chunk.is_last and chunk.overlap_len > 0:
                boundary = chunk.global_start + chunk.core_length
                chunk_hits = [h for h in chunk_hits if h.global_pos < boundary]

            all_hits.extend(chunk_hits)
            total_bp += chunk.core_length

        elapsed = time.perf_counter() - start_time
        throughput_bps = total_bp / elapsed if elapsed > 0 else 0.0
        throughput_mbps = (total_bp / 1_000_000.0) / elapsed if elapsed > 0 else 0.0
        high_risk = sum(1 for h in all_hits if h.risk_tier == "HIGH_RISK")

        metrics = AlignmentMetrics(
            total_base_pairs=total_bp,
            elapsed_seconds=elapsed,
            throughput_bp_per_sec=throughput_bps,
            throughput_mbp_per_sec=throughput_mbps,
            total_candidates_found=len(all_hits),
            high_risk_count=high_risk,
        )

        return all_hits, metrics
