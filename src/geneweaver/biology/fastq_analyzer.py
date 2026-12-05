"""
Wet-Lab Amplicon Sequencing Analyzer (.fastq / .fastq.gz) — Mini-CRISPResso2 Engine.

Parses Illumina / Nanopore amplicon sequencing reads (.fastq, .fastq.gz, .fq, .fq.gz, or FASTA),
performs Phred+33 QC filtering, automatic forward/reverse-complement orientation detection,
anchor-guided + sequence-matcher alignment around the CRISPR cleavage site, and classifies every
read into:
  - WT (Unmodified Reference)
  - DEL (NHEJ / MMEJ Deletion)
  - INS (Templated or Non-Templated Insertion)
  - HDR (Precise Homology-Directed Repair Donor Incorporation)
  - SUB (Substitution within quantification window)
  - UNALIGNED (Primer-dimer / non-target contaminant)

Also supports direct Pearson correlation against theoretical predictions from `indel_predictor.py`.
"""

from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import gzip
import math
import random
from typing import Dict, List, Optional, Tuple, Union

from geneweaver.parser.bit_encoder import get_reverse_complement
from geneweaver.biology.indel_predictor import IndelPredictionResult


@dataclass
class FastqReadRecord:
    """Single parsed sequencing read with mean Phred+33 base quality."""
    read_id: str
    sequence: str
    avg_phred: float


@dataclass
class ObservedAllele:
    """Aggregated unique sequencing allele around the cut window."""
    rank: int
    category: str                  # "WT", "DEL", "INS", "HDR", "SUB"
    indel_size: int                # 0 for WT/HDR/SUB, <0 for DEL, >0 for INS
    read_count: int
    pct_of_aligned: float
    pct_of_edited: float
    is_frameshift: bool
    aligned_preview: str           # Compact cut-window alignment preview
    representative_seq: str        # Unique read sequence snippet around cut window


@dataclass
class FastqAnalysisResult:
    """Complete amplicon sequencing QC & editing outcome report."""
    total_reads: int
    passed_qc_reads: int
    low_quality_reads: int
    aligned_reads: int
    unaligned_reads: int
    wt_reads: int
    modified_reads: int
    deletion_reads: int
    insertion_reads: int
    hdr_reads: int
    substitution_reads: int
    editing_efficiency_pct: float  # % of aligned reads carrying any modification (INS+DEL+HDR+SUB)
    indel_pct: float               # % of aligned reads with INDELs (INS+DEL)
    hdr_pct: float                 # % of aligned reads matching HDR template
    wt_pct: float                  # % of aligned reads unmodified
    frameshift_pct: float          # % of INDEL reads that are out-of-frame (abs(size)%3 != 0)
    in_frame_pct: float            # % of INDEL reads that are in-frame
    mean_phred_quality: float
    min_avg_phred_threshold: float
    quant_window_bp: int
    cut_position_in_ref: int
    indel_histogram_edited_pct: Dict[int, float] = field(default_factory=dict)
    indel_histogram_aligned_pct: Dict[int, float] = field(default_factory=dict)
    top_alleles: List[ObservedAllele] = field(default_factory=list)
    predicted_vs_observed_r: Optional[float] = None
    qc_notes: List[str] = field(default_factory=list)


def _clean_seq(seq: str) -> str:
    trans = str.maketrans({"U": "T", "u": "T"})
    return "".join(c for c in seq.upper().translate(trans) if c in ("A", "C", "G", "T", "N"))


def _compute_mean_phred(qual_str: str) -> float:
    if not qual_str:
        return 30.0
    total = sum(ord(ch) - 33 for ch in qual_str)
    return total / len(qual_str)


def parse_fastq_records(
    raw_data: Union[bytes, str],
    filename: str = "",
    max_reads: int = 50_000,
) -> List[FastqReadRecord]:
    """
    Parses FASTQ, gzipped FASTQ (.fastq.gz / .fq.gz), FASTA, or raw newline sequences.
    Automatically detects gzip compression by magic header (`\\x1f\\x8b`) or `.gz` suffix.
    """
    if isinstance(raw_data, bytes):
        if raw_data[:2] == b"\x1f\x8b" or filename.lower().endswith(".gz"):
            text = gzip.decompress(raw_data).decode("utf-8", errors="replace")
        else:
            text = raw_data.decode("utf-8", errors="replace")
    else:
        text = raw_data

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    records: List[FastqReadRecord] = []
    first = lines[0]

    # Standard 4-line FASTQ format
    if first.startswith("@"):
        idx = 0
        n = len(lines)
        while idx + 3 < n and len(records) < max_reads:
            hdr = lines[idx]
            if not hdr.startswith("@"):
                idx += 1
                continue
            seq = _clean_seq(lines[idx + 1])
            plus = lines[idx + 2]
            qual = lines[idx + 3]
            if not plus.startswith("+"):
                idx += 1
                continue
            avg_q = _compute_mean_phred(qual[:len(seq)] if len(qual) >= len(seq) else qual)
            if seq:
                records.append(FastqReadRecord(read_id=hdr[1:].split()[0] or f"read_{len(records)+1}", sequence=seq, avg_phred=round(avg_q, 2)))
            idx += 4
        return records

    # FASTA fallback (>header)
    if first.startswith(">"):
        cur_id = "fasta_1"
        seq_parts: List[str] = []
        for ln in lines:
            if ln.startswith(">"):
                if seq_parts and len(records) < max_reads:
                    records.append(FastqReadRecord(read_id=cur_id, sequence=_clean_seq("".join(seq_parts)), avg_phred=35.0))
                cur_id = ln[1:].split()[0] or f"fasta_{len(records)+1}"
                seq_parts = []
            else:
                seq_parts.append(ln)
        if seq_parts and len(records) < max_reads:
            records.append(FastqReadRecord(read_id=cur_id, sequence=_clean_seq("".join(seq_parts)), avg_phred=35.0))
        return records

    # Raw read sequence list fallback
    for i, ln in enumerate(lines):
        if len(records) >= max_reads:
            break
        clean = _clean_seq(ln)
        if len(clean) >= 12:
            records.append(FastqReadRecord(read_id=f"raw_read_{i+1}", sequence=clean, avg_phred=35.0))
    return records


def _is_unique_substring(haystack: str, needle: str) -> int:
    """Returns exact index if `needle` appears once (no overlapping repeats), else -1."""
    first = haystack.find(needle)
    if first == -1:
        return -1
    if haystack.find(needle, first + 1) != -1:
        return -1
    return first


def _extract_anchor_candidates(
    reference: str,
    cut_pos: int,
    quant_window: int,
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """
    Extracts strictly unique 11-bp flanking anchors upstream and downstream of the
    quantification window around `cut_pos` (scanning outward across each flank).
    """
    ref_len = len(reference)
    k = 11 if ref_len >= 48 else 8

    w_left = max(k, cut_pos - quant_window)
    w_right = min(ref_len - k, cut_pos + quant_window)

    left_anchors: List[Tuple[int, str]] = []
    pos = max(0, w_left - k)
    while pos >= 0 and len(left_anchors) < 5:
        anc = reference[pos:pos + k]
        if len(anc) == k and "N" not in anc and _is_unique_substring(reference, anc) == pos:
            left_anchors.append((pos, anc))
        pos -= 4

    right_anchors: List[Tuple[int, str]] = []
    pos = w_right
    while pos + k <= ref_len and len(right_anchors) < 5:
        anc = reference[pos:pos + k]
        if len(anc) == k and "N" not in anc and _is_unique_substring(reference, anc) == pos:
            right_anchors.append((pos, anc))
        pos += 4

    return left_anchors, right_anchors


def _orient_read(
    seq: str,
    reference: str,
    left_anchors: List[Tuple[int, str]],
    right_anchors: List[Tuple[int, str]],
) -> str:
    """Returns forward-strand read orientation relative to `reference`."""
    if seq in reference or reference in seq:
        return seq

    rc = get_reverse_complement(seq)
    if rc in reference or reference in rc:
        return rc

    fwd_hits = sum(1 for _, anc in left_anchors + right_anchors if anc in seq)
    rev_hits = sum(1 for _, anc in left_anchors + right_anchors if anc in rc)
    if rev_hits > fwd_hits:
        return rc
    if fwd_hits > rev_hits:
        return seq

    # Short read or heavy mutation fallback: compare quick SequenceMatcher ratio
    ref_mid = reference[max(0, len(reference) // 2 - 40):min(len(reference), len(reference) // 2 + 40)]
    if SequenceMatcher(None, ref_mid, rc[:len(ref_mid) + 20]).quick_ratio() > SequenceMatcher(None, ref_mid, seq[:len(ref_mid) + 20]).quick_ratio() + 0.08:
        return rc
    return seq


def _format_window_alignment(ref_win: str, read_win: str) -> Tuple[str, int, int, int]:
    """
    Aligns local reference vs read quantification window using difflib opcodes.
    Returns (visual_preview, net_indel_size, del_bases, ins_bases).
    """
    sm = SequenceMatcher(None, ref_win, read_win, autojunk=False)
    opcodes = sm.get_opcodes()
    preview_parts: List[str] = []
    total_del = 0
    total_ins = 0
    subs = 0

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            preview_parts.append(read_win[j1:j2])
        elif tag == "delete":
            d_len = i2 - i1
            total_del += d_len
            preview_parts.append("-" * d_len)
        elif tag == "insert":
            ins_str = read_win[j1:j2]
            total_ins += len(ins_str)
            preview_parts.append(f"[+{ins_str}]")
        elif tag == "replace":
            r_len = i2 - i1
            q_len = j2 - j1
            if q_len == r_len:
                subs += r_len
                preview_parts.append(read_win[j1:j2].lower())
            elif q_len < r_len:
                total_del += (r_len - q_len)
                preview_parts.append(read_win[j1:j2] + ("-" * (r_len - q_len)))
            else:
                extra = q_len - r_len
                total_ins += extra
                preview_parts.append(read_win[j1:j1 + r_len] + f"[+{read_win[j1 + r_len:j2]}]")

    net_size = total_ins - total_del
    return "".join(preview_parts), net_size, total_del, total_ins


def _classify_unique_sequence(
    seq: str,
    reference: str,
    cut_pos: int,
    quant_window: int,
    left_anchors: List[Tuple[int, str]],
    right_anchors: List[Tuple[int, str]],
    hdr_core: str,
    hdr_donor_full: str,
) -> Tuple[str, int, str, str]:
    """
    Classifies one unique oriented read into:
    (category, indel_size, aligned_preview, cut_window_seq).
    """
    ref_len = len(reference)
    w_start = max(0, cut_pos - quant_window)
    w_end = min(ref_len, cut_pos + quant_window)
    wt_window = reference[w_start:w_end]

    # Fast exact HDR donor check
    if hdr_donor_full and (hdr_donor_full in seq or seq in hdr_donor_full):
        if seq != reference and wt_window not in seq:
            return "HDR", 0, f"[HDR PRECISE] {seq[max(0, w_start):min(len(seq), w_end)]}", seq[w_start:w_end]
    if hdr_core and hdr_core in seq and hdr_core not in reference:
        idx_h = seq.find(hdr_core)
        snip = seq[max(0, idx_h - 6):min(len(seq), idx_h + len(hdr_core) + 6)]
        return "HDR", 0, f"[HDR] {snip}", snip

    # Fast exact WT window match
    if wt_window in seq:
        return "WT", 0, wt_window, wt_window

    # Anchor-guided extraction (fast + exact indel coordinates when unique anchors exist)
    left_match: Optional[Tuple[int, int]] = None   # (ref_pos, read_pos)
    for r_pos, anc in left_anchors:
        idx = _is_unique_substring(seq, anc)
        if idx != -1:
            left_match = (r_pos, idx)
            break

    right_match: Optional[Tuple[int, int]] = None  # (ref_end_pos, read_end_pos)
    for r_pos, anc in right_anchors:
        idx = _is_unique_substring(seq, anc)
        if idx != -1:
            right_match = (r_pos + len(anc), idx + len(anc))
            break

    if left_match is not None and right_match is not None and right_match[1] > left_match[1] and right_match[0] > left_match[0]:
        r0, q0 = left_match
        r1, q1 = right_match
        ref_span = reference[r0:r1]
        read_span = seq[q0:q1]

        # Trim common anchor ends before window formatting
        anchor_trim = min(11, len(ref_span) // 4, len(read_span) // 4)
        ref_inner = ref_span[anchor_trim:len(ref_span) - anchor_trim]
        read_inner = read_span[anchor_trim:len(read_span) - anchor_trim]

        if ref_inner == read_inner:
            return "WT", 0, wt_window, wt_window

        if hdr_core and hdr_core in read_span and hdr_core not in ref_span:
            return "HDR", 0, f"[HDR] {read_inner}", read_inner

        preview, net_size, total_del, total_ins = _format_window_alignment(ref_inner, read_inner)
        if net_size < 0:
            return "DEL", net_size, preview, read_inner
        if net_size > 0:
            return "INS", net_size, preview, read_inner
        if total_del > 0 and total_ins > 0:
            return "SUB", 0, preview, read_inner
        return "SUB", 0, preview, read_inner

    # Global fallback alignment when anchors suffered mutations/truncation
    sm = SequenceMatcher(None, reference, seq, autojunk=False)
    ratio = sm.ratio()
    if ratio < 0.55:
        return "UNALIGNED", 0, "Unaligned / Low similarity", seq[:40]

    # Align only around cut window using matching blocks
    opcodes = sm.get_opcodes()
    total_del = 0
    total_ins = 0
    wt_diffs = 0
    preview_parts: List[str] = []

    for tag, i1, i2, j1, j2 in opcodes:
        # Focus indel quantification near the cut window
        overlaps_window = (i2 >= w_start - 10) and (i1 <= w_end + 10)
        if not overlaps_window:
            continue
        if tag == "equal":
            preview_parts.append(reference[max(i1, w_start):min(i2, w_end)])
        elif tag == "delete":
            d_len = i2 - i1
            total_del += d_len
            preview_parts.append("-" * d_len)
        elif tag == "insert":
            ins_s = seq[j1:j2]
            total_ins += len(ins_s)
            preview_parts.append(f"[+{ins_s}]")
        elif tag == "replace":
            r_l = i2 - i1
            q_l = j2 - j1
            if q_l < r_l:
                total_del += (r_l - q_l)
                preview_parts.append(seq[j1:j2] + ("-" * (r_l - q_l)))
            elif q_l > r_l:
                total_ins += (q_l - r_l)
                preview_parts.append(seq[j1:j1 + r_l] + f"[+{seq[j1 + r_l:j2]}]")
            else:
                wt_diffs += r_l
                preview_parts.append(seq[j1:j2].lower())

    net_size = total_ins - total_del
    preview = "".join(preview_parts) or seq[max(0, w_start):min(len(seq), w_end)]
    snip = seq[max(0, w_start):min(len(seq), w_end)]

    if net_size < 0:
        return "DEL", net_size, preview, snip
    if net_size > 0:
        return "INS", net_size, preview, snip
    if wt_diffs > 0:
        return "SUB", 0, preview, snip
    return "WT", 0, wt_window, wt_window


def _pearson_correlation(x_vals: List[float], y_vals: List[float]) -> Optional[float]:
    if len(x_vals) < 3 or len(x_vals) != len(y_vals):
        return None
    mx = sum(x_vals) / len(x_vals)
    my = sum(y_vals) / len(y_vals)
    num = sum((x - mx) * (y - my) for x, y in zip(x_vals, y_vals))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in x_vals))
    den_y = math.sqrt(sum((y - my) ** 2 for y in y_vals))
    if den_x == 0 or den_y == 0:
        return None
    return round(num / (den_x * den_y), 3)


def analyze_amplicon_reads(
    reads: List[FastqReadRecord],
    reference_amplicon: str,
    cut_position_in_ref: Optional[int] = None,
    hdr_donor_seq: str = "",
    min_avg_phred: float = 20.0,
    quant_window_bp: int = 18,
    prediction_result: Optional[IndelPredictionResult] = None,
    top_k_alleles: int = 15,
) -> FastqAnalysisResult:
    """
    Analyzes parsed amplicon reads against a reference amplicon around `cut_position_in_ref`.
    Deduplicates unique read orientations first for multi-thousand-read throughput.
    """
    ref = _clean_seq(reference_amplicon)
    if len(ref) < 24:
        raise ValueError("Reference amplicon must contain at least 24 nucleotides.")

    cut_pos = int(cut_position_in_ref) if cut_position_in_ref is not None else len(ref) // 2
    cut_pos = max(8, min(cut_pos, len(ref) - 8))
    quant_w = max(8, min(int(quant_window_bp), cut_pos - 4, len(ref) - cut_pos - 4))

    hdr_clean = _clean_seq(hdr_donor_seq) if hdr_donor_seq else ""
    hdr_core = ""
    if hdr_clean and hdr_clean != ref:
        # Derive differing core segment inside HDR donor if shorter/aligned
        sm_hdr = SequenceMatcher(None, ref, hdr_clean, autojunk=False)
        changed_j1, changed_j2 = len(hdr_clean), 0
        for tag, _, _, j1, j2 in sm_hdr.get_opcodes():
            if tag != "equal":
                changed_j1 = min(changed_j1, j1)
                changed_j2 = max(changed_j2, j2)
        if changed_j2 > changed_j1:
            c0 = max(0, changed_j1 - 6)
            c1 = min(len(hdr_clean), changed_j2 + 6)
            hdr_core = hdr_clean[c0:c1]

    left_anchors, right_anchors = _extract_anchor_candidates(ref, cut_pos, quant_w)

    total_reads = len(reads)
    low_q = 0
    passed_reads: List[FastqReadRecord] = []
    phred_sum = 0.0

    for rec in reads:
        phred_sum += rec.avg_phred
        if rec.avg_phred < min_avg_phred:
            low_q += 1
        else:
            passed_reads.append(rec)

    mean_phred = round(phred_sum / total_reads, 2) if total_reads > 0 else 0.0

    # Orient and count unique sequences in one fast pass
    oriented_counts: Counter[str] = Counter()
    for rec in passed_reads:
        oriented = _orient_read(rec.sequence, ref, left_anchors, right_anchors)
        oriented_counts[oriented] += 1

    # Aggregate alleles by (category, indel_size, aligned_preview) so equivalent distal SNPs collapse cleanly
    allele_buckets: Dict[Tuple[str, int, str], Dict] = {}
    wt_reads = 0
    del_reads = 0
    ins_reads = 0
    hdr_reads = 0
    sub_reads = 0
    unaligned_reads = 0

    for seq, count in oriented_counts.items():
        cat, indel_sz, preview, win_snip = _classify_unique_sequence(
            seq=seq,
            reference=ref,
            cut_pos=cut_pos,
            quant_window=quant_w,
            left_anchors=left_anchors,
            right_anchors=right_anchors,
            hdr_core=hdr_core,
            hdr_donor_full=hdr_clean,
        )
        if cat == "UNALIGNED":
            unaligned_reads += count
            continue
        elif cat == "WT":
            wt_reads += count
        elif cat == "DEL":
            del_reads += count
        elif cat == "INS":
            ins_reads += count
        elif cat == "HDR":
            hdr_reads += count
        else:
            sub_reads += count

        bucket_key = (cat, indel_sz, preview)
        bucket = allele_buckets.get(bucket_key)
        if bucket is None:
            allele_buckets[bucket_key] = {
                "category": cat,
                "indel_size": indel_sz,
                "preview": preview,
                "seq": win_snip,
                "count": count,
            }
        else:
            bucket["count"] += count

    aligned_reads = wt_reads + del_reads + ins_reads + hdr_reads + sub_reads
    indel_reads = del_reads + ins_reads
    modified_reads = indel_reads + hdr_reads + sub_reads

    wt_pct = round((wt_reads / aligned_reads) * 100.0, 2) if aligned_reads else 0.0
    edit_eff_pct = round((modified_reads / aligned_reads) * 100.0, 2) if aligned_reads else 0.0
    indel_pct = round((indel_reads / aligned_reads) * 100.0, 2) if aligned_reads else 0.0
    hdr_pct = round((hdr_reads / aligned_reads) * 100.0, 2) if aligned_reads else 0.0

    # Frameshift % over INDEL alleles + Indel size histograms
    indel_size_counts: Counter[int] = Counter()
    frameshift_indels = 0
    for b in allele_buckets.values():
        if b["category"] in ("DEL", "INS"):
            sz = b["indel_size"]
            cnt = b["count"]
            indel_size_counts[sz] += cnt
            if (abs(sz) % 3) != 0:
                frameshift_indels += cnt

    frameshift_pct = round((frameshift_indels / indel_reads) * 100.0, 2) if indel_reads else 0.0
    in_frame_pct = round(100.0 - frameshift_pct, 2) if indel_reads else 0.0

    hist_edited: Dict[int, float] = {sz: 0.0 for sz in range(-20, 6)}
    hist_aligned: Dict[int, float] = {sz: 0.0 for sz in range(-20, 6)}
    for sz, cnt in indel_size_counts.items():
        if -20 <= sz <= 5:
            if indel_reads > 0:
                hist_edited[sz] = round((cnt / indel_reads) * 100.0, 2)
            if aligned_reads > 0:
                hist_aligned[sz] = round((cnt / aligned_reads) * 100.0, 2)

    sorted_alleles = sorted(allele_buckets.values(), key=lambda x: x["count"], reverse=True)[:top_k_alleles]
    top_alleles: List[ObservedAllele] = []
    for idx, b in enumerate(sorted_alleles):
        sz = b["indel_size"]
        cat = b["category"]
        cnt = b["count"]
        pct_aln = round((cnt / aligned_reads) * 100.0, 2) if aligned_reads else 0.0
        pct_ed = round((cnt / modified_reads) * 100.0, 2) if (modified_reads and cat != "WT") else 0.0
        top_alleles.append(
            ObservedAllele(
                rank=idx + 1,
                category=cat,
                indel_size=sz,
                read_count=cnt,
                pct_of_aligned=pct_aln,
                pct_of_edited=pct_ed,
                is_frameshift=(cat in ("DEL", "INS") and abs(sz) % 3 != 0),
                aligned_preview=b["preview"],
                representative_seq=b["seq"],
            )
        )

    # Compare predicted indel spectrum vs observed amplicon indel histogram
    corr_r: Optional[float] = None
    if prediction_result is not None and indel_reads > 0:
        shared_sizes = sorted(set(prediction_result.indel_spectrum.keys()) & set(hist_edited.keys()))
        pred_vec = [prediction_result.indel_spectrum[s] for s in shared_sizes]
        obs_vec = [hist_edited[s] for s in shared_sizes]
        corr_r = _pearson_correlation(pred_vec, obs_vec)

    notes: List[str] = []
    if total_reads == 0:
        notes.append("No valid FASTQ/FASTA records were detected.")
    else:
        pass_rate = (len(passed_reads) / total_reads) * 100.0
        notes.append(f"Phred QC >= Q{int(min_avg_phred)}: {len(passed_reads):,}/{total_reads:,} reads passed ({pass_rate:.1f}%).")
    if aligned_reads > 0:
        notes.append(f"On-target alignment rate: {(aligned_reads / max(1, len(passed_reads))) * 100.0:.1f}% ({aligned_reads:,} reads aligned to amplicon).")
    if corr_r is not None:
        notes.append(f"In-silico vs. Wet-lab Pearson correlation across indel sizes (-20 to +3 bp): r = {corr_r:.3f}.")
    if unaligned_reads > 0 and aligned_reads > 0 and (unaligned_reads / max(1, len(passed_reads))) > 0.25:
        notes.append("Over 25% of QC-passed reads failed amplicon alignment; verify primer specificity or reference orientation.")

    return FastqAnalysisResult(
        total_reads=total_reads,
        passed_qc_reads=len(passed_reads),
        low_quality_reads=low_q,
        aligned_reads=aligned_reads,
        unaligned_reads=unaligned_reads,
        wt_reads=wt_reads,
        modified_reads=modified_reads,
        deletion_reads=del_reads,
        insertion_reads=ins_reads,
        hdr_reads=hdr_reads,
        substitution_reads=sub_reads,
        editing_efficiency_pct=edit_eff_pct,
        indel_pct=indel_pct,
        hdr_pct=hdr_pct,
        wt_pct=wt_pct,
        frameshift_pct=frameshift_pct,
        in_frame_pct=in_frame_pct,
        mean_phred_quality=mean_phred,
        min_avg_phred_threshold=min_avg_phred,
        quant_window_bp=quant_w,
        cut_position_in_ref=cut_pos,
        indel_histogram_edited_pct=hist_edited,
        indel_histogram_aligned_pct=hist_aligned,
        top_alleles=top_alleles,
        predicted_vs_observed_r=corr_r,
        qc_notes=notes,
    )


def generate_demo_fastq_text(
    reference_amplicon: str,
    cut_position_in_ref: int,
    prediction_result: Optional[IndelPredictionResult] = None,
    hdr_donor_seq: str = "",
    total_reads: int = 800,
    editing_efficiency_target: float = 0.68,
    hdr_fraction_of_edited: float = 0.20,
    seed: int = 42,
) -> str:
    """
    Generates a realistic synthetic Illumina amplicon .fastq dataset modeled around
    the reference amplicon and predicted DSB repair events, including mixed read
    orientations (~15% reverse-complement) and ~4% low-quality reads for QC testing.
    """
    rng = random.Random(seed)
    ref = _clean_seq(reference_amplicon)
    cut_pos = max(12, min(int(cut_position_in_ref), len(ref) - 12))
    hdr_clean = _clean_seq(hdr_donor_seq) if hdr_donor_seq else ""

    allele_pool: List[str] = []
    allele_weights: List[float] = []

    if prediction_result is not None and prediction_result.top_events:
        # Construct amplicon-length alleles matching top predicted indels around cut_pos
        for ev in prediction_result.top_events[:10]:
            if ev.event_type == "INS" and ev.inserted_seq:
                seq_ev = ref[:cut_pos] + ev.inserted_seq + ref[cut_pos:]
            elif ev.event_type == "DEL" and ev.deleted_seq:
                # Apply deletion centered cleanly around cut_pos
                d_len = abs(ev.indel_size)
                s_idx = max(4, cut_pos - (d_len // 2))
                e_idx = min(len(ref) - 4, s_idx + d_len)
                seq_ev = ref[:s_idx] + ref[e_idx:]
            else:
                continue
            allele_pool.append(seq_ev)
            allele_weights.append(max(0.5, ev.probability_pct))
    else:
        # Fallback realistic NHEJ pool: +1T, -1, -3, -5
        allele_pool = [
            ref[:cut_pos] + ref[cut_pos - 1] + ref[cut_pos:],
            ref[:cut_pos - 1] + ref[cut_pos:],
            ref[:cut_pos - 2] + ref[cut_pos + 1:],
            ref[:cut_pos - 3] + ref[cut_pos + 2:],
        ]
        allele_weights = [35.0, 28.0, 20.0, 17.0]

    lines: List[str] = []
    for i in range(total_reads):
        roll = rng.random()
        if roll > editing_efficiency_target:
            seq = ref
        elif hdr_clean and hdr_clean != ref and rng.random() < hdr_fraction_of_edited:
            seq = hdr_clean
        else:
            seq = rng.choices(allele_pool, weights=allele_weights, k=1)[0]

        # 15% reverse-complement reads to verify bidirectional orientation handling
        if rng.random() < 0.15:
            seq = get_reverse_complement(seq)

        # 4% low-quality reads (Q12-Q17) to test QC filtering; 96% high-quality (Q31-Q39)
        if rng.random() < 0.04:
            qual = "".join(chr(33 + rng.randint(12, 17)) for _ in seq)
        else:
            qual = "".join(chr(33 + rng.randint(31, 39)) for _ in seq)

        lines.append(f"@GENEWEAVER_MISEQ_DEMO_{i+1:05d}")
        lines.append(seq)
        lines.append("+")
        lines.append(qual)

    return "\n".join(lines) + "\n"
