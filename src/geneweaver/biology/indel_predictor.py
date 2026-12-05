"""
Post-Cut NHEJ / MMEJ DNA Repair & Indel Outcome Predictor.

Models mammalian double-strand break (DSB) repair pathways downstream of CRISPR cleavage:
  1. c-NHEJ (Canonical Non-Homologous End Joining):
     - +1/+2 templated insertions (duplication of nucleotide immediately 5' of blunt cut,
       strong T > A > C > G bias at position -4 relative to PAM per Chakrabarti/Allen/Shen).
     - Small resection deletions (-1 to -8 bp) lacking extended microhomology.
  2. MMEJ / alt-EJ (Microhomology-Mediated End Joining):
     - Scans flanking arms around the cut site for 2-8 nt exact microhomologies (MH)
       and scores MH deletion alleles by repeat length, GC hydrogen-bonding stability,
       deletion span, and proximity to the DSB (Bae et al. / inDelphi / FORECasT biophysical priors).
  3. Staggered 5' Overhang Fill-in (Cas12a / CasMINI):
     - Adjusts insertion vs deletion priors for 5-nt staggered cleavage geometry.

Computes clinical gene-knockout efficacy metrics: Frameshift %, In-Frame %, MMEJ/NHEJ balance,
Repair Precision (inverse Shannon entropy), and a quantitative Indel Size Spectrum (-20 to +5 bp).
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

from geneweaver.biology.primer import extract_flanking_from_fasta


@dataclass
class PredictedIndelEvent:
    """Single distinct post-cut repair allele outcome."""
    rank: int
    indel_label: str                 # e.g., "+1 (T)", "-4 (MMEJ: AGGA)", "-2 (NHEJ)"
    indel_size: int                  # Positive for insertions (+1, +2), negative for deletions (-1..-20)
    event_type: str                  # "INS", "DEL"
    pathway: str                     # "NHEJ_TEMPLATED", "MMEJ", "NHEJ"
    probability_pct: float           # Share among edited alleles (0-100)
    is_frameshift: bool              # abs(indel_size) % 3 != 0
    microhomology_seq: str           # Matching MH repeat sequence ("" if none)
    microhomology_len: int           # Length of microhomology (0 if NHEJ)
    inserted_seq: str                # Inserted base(s) for INS events
    deleted_seq: str                 # Deleted sequence span for DEL events
    repaired_window_seq: str         # Local repaired DNA junction window (~40 bp centered on repair)
    visual_alignment: str            # Human-readable aligned representation around cut site


@dataclass
class IndelPredictionResult:
    """Comprehensive DSB repair outcome forecast for a cut locus."""
    target_context_dna: str
    cut_index: int
    cut_geometry: str
    context_source: str
    frameshift_pct: float
    in_frame_pct: float
    mmej_share_pct: float
    nhej_share_pct: float
    top1_allele_pct: float
    repair_precision_score: float    # 0-100 (higher = fewer dominant alleles / more predictable)
    knockout_efficacy_tier: str      # "HIGH_KO", "MODERATE_KO", "LOW_IN_FRAME_BIASED"
    dominant_event: str
    top_events: List[PredictedIndelEvent] = field(default_factory=list)
    indel_spectrum: Dict[int, float] = field(default_factory=dict)  # indel_size -> total prob %
    pathway_notes: List[str] = field(default_factory=list)


def _clean_dna(seq: str) -> str:
    """Normalizes DNA sequence to uppercase A/C/G/T (replacing U->T, non-ACGT stripped)."""
    if not seq:
        return ""
    trans = str.maketrans({"U": "T", "u": "T"})
    upper = seq.upper().translate(trans)
    return "".join(ch for ch in upper if ch in ("A", "C", "G", "T"))


def _build_neutral_flanks(seed_seq: str, flank_bp: int = 30) -> Tuple[str, str]:
    """Deterministic low-bias neutral flanking sequence when genomic FASTA is unavailable."""
    pattern_up = "CTGACGTAGCATCGATCGATCGACTAGCATCGTAGCTAGC"
    pattern_dn = "GCTAGCATCGATCGATGCTAGCTAGTCGATCGTAGCATCG"
    shift = sum(ord(c) for c in seed_seq) % len(pattern_up) if seed_seq else 0
    up = ((pattern_up[shift:] + pattern_up) * ((flank_bp // len(pattern_up)) + 2))[-flank_bp:]
    dn = ((pattern_dn[shift:] + pattern_dn) * ((flank_bp // len(pattern_dn)) + 2))[:flank_bp]
    return up, dn


def resolve_locus_repair_context(
    guide_seq: str,
    pam_seq: str = "NGG",
    cut_geometry: str = "BLUNT",
    pam_orientation: str = "3_PRIME",
    fasta_path: str = "",
    chrom_name: str = "",
    cut_pos: Optional[int] = None,
    locus_seq: str = "",
    coord_offset: int = 0,
    flank_bp: int = 30,
) -> Tuple[str, int, str]:
    """
    Constructs a clean repair context DNA window and 0-based cleavage index
    from either a reference FASTA chromosome or a guide/locus pair.

    Cleavage occurs immediately between context[cut_index - 1] and context[cut_index].
    Returns (context_dna, cut_index, source_label).
    """
    clean_core = _clean_dna(locus_seq) if locus_seq else _clean_dna(guide_seq) + _clean_dna(pam_seq).replace("N", "G")
    if not clean_core:
        clean_core = "GAGTCCGAGCAGAAGAAGAAGGG"

    core_len = len(clean_core)
    g_len = max(17, min(len(_clean_dna(guide_seq)) or 20, core_len))

    up_flank = ""
    down_flank = ""
    source_label = "Guide-Centered Context (Synthetic Flanks)"

    if fasta_path and chrom_name and cut_pos is not None:
        up_raw, dn_raw = extract_flanking_from_fasta(
            fasta_path=fasta_path,
            chrom_name=chrom_name,
            cut_pos=int(cut_pos),
            flank_bp=flank_bp,
            locus_len=core_len,
            coord_offset=int(coord_offset),
        )
        up_clean = _clean_dna(up_raw)
        dn_clean = _clean_dna(dn_raw)
        if len(up_clean) >= 12 and len(dn_clean) >= 12:
            up_flank = up_clean[-flank_bp:]
            down_flank = dn_clean[:flank_bp]
            source_label = f"FASTA Locus ({chrom_name}:{cut_pos:,})"

    if not up_flank or not down_flank:
        synth_up, synth_dn = _build_neutral_flanks(clean_core, flank_bp=flank_bp)
        if not up_flank:
            up_flank = synth_up
        if not down_flank:
            down_flank = synth_dn

    context_dna = up_flank + clean_core + down_flank

    # Determine cleavage offset inside clean_core:
    # - 3' PAM Cas9 (BLUNT): cuts 3 bp upstream of PAM -> index (g_len - 3) inside protospacer.
    # - 5' PAM Cas12a/CasMINI (STAGGERED_5NT_OVERHANG): cuts ~18 nt downstream of 5' PAM.
    if pam_orientation == "5_PRIME" or cut_geometry == "STAGGERED_5NT_OVERHANG":
        pam_len = max(2, len(pam_seq)) if pam_seq else 4
        local_cut = min(core_len - 2, pam_len + min(18, g_len - 2))
    else:
        local_cut = max(3, g_len - 3)

    cut_index = len(up_flank) + local_cut
    return context_dna, cut_index, source_label


def _format_deletion_alignment(
    context_dna: str,
    del_start: int,
    del_end: int,
    window_radius: int = 16,
) -> Tuple[str, str]:
    """Formats repaired local window and hyphen-gapped visual alignment."""
    repaired = context_dna[:del_start] + context_dna[del_end:]
    w_start = max(0, del_start - window_radius)
    w_end = min(len(context_dna), del_end + window_radius)
    vis = context_dna[w_start:del_start] + ("-" * (del_end - del_start)) + context_dna[del_end:w_end]
    rep_start = max(0, del_start - window_radius)
    rep_end = min(len(repaired), del_start + window_radius)
    return repaired[rep_start:rep_end], vis


def _format_insertion_alignment(
    context_dna: str,
    ins_pos: int,
    inserted_seq: str,
    window_radius: int = 16,
) -> Tuple[str, str]:
    """Formats repaired local window and bracketed insertion visual alignment."""
    repaired = context_dna[:ins_pos] + inserted_seq + context_dna[ins_pos:]
    w_start = max(0, ins_pos - window_radius)
    w_end = min(len(context_dna), ins_pos + window_radius)
    vis = f"{context_dna[w_start:ins_pos]}[+{inserted_seq}]{context_dna[ins_pos:w_end]}"
    rep_start = max(0, ins_pos - window_radius)
    rep_end = min(len(repaired), ins_pos + len(inserted_seq) + window_radius)
    return repaired[rep_start:rep_end], vis


def predict_repair_outcomes(
    target_context_dna: str,
    cut_index: Optional[int] = None,
    cut_geometry: str = "BLUNT",
    top_k: int = 15,
    context_source: str = "Direct Sequence Input",
) -> IndelPredictionResult:
    """
    Predicts post-DSB NHEJ & MMEJ repair outcomes around `cut_index`.

    Args:
        target_context_dna: Double-stranded locus sequence flanking the DSB (at least 16 bp).
        cut_index: Cleavage index (cut between cut_index-1 and cut_index). Defaults to midpoint.
        cut_geometry: "BLUNT" (Cas9/SaCas9) or "STAGGERED_5NT_OVERHANG" (Cas12a/CasMINI).
        top_k: Number of top alleles to retain in `top_events`.
        context_source: Provenance label for the flanking sequence.
    """
    seq = _clean_dna(target_context_dna)
    if len(seq) < 12:
        raise ValueError("Target context DNA must contain at least 12 valid nucleotides (A/C/G/T).")

    if cut_index is None:
        cut_index = len(seq) // 2
    cut_index = max(4, min(int(cut_index), len(seq) - 4))

    # Store candidates keyed by full repaired sequence string so shifted equivalent deletions merge.
    # Each entry tracks best biophysical alignment score and metadata.
    raw_candidates: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # 1. Deletion Scan (-1 to -max_del bp spanning the DSB)
    # ------------------------------------------------------------------
    for d_len in range(1, min(20, len(seq) - 4) + 1):
        # Deletion interval [s, e) spans or touches cut_index: s <= cut_index <= e
        s_min = max(2, cut_index - d_len)
        s_max = min(cut_index, len(seq) - d_len - 2)
        for s in range(s_min, s_max + 1):
            e = s + d_len
            repaired_full = seq[:s] + seq[e:]
            deleted_seq = seq[s:e]

            # Detect contiguous microhomology along the junction:
            # Scan backwards from (s, e) and forwards from (s, e) to capture equivalent shifts
            mh_back = 0
            while mh_back < 10 and (s - 1 - mh_back) >= 0 and (e - 1 - mh_back) >= s and seq[s - 1 - mh_back] == seq[e - 1 - mh_back]:
                mh_back += 1

            mh_fwd = 0
            while mh_fwd < 10 and (s + mh_fwd) < e and (e + mh_fwd) < len(seq) and seq[s + mh_fwd] == seq[e + mh_fwd]:
                mh_fwd += 1

            mh_len = min(8, mh_back + mh_fwd)
            mh_seq = seq[s - mh_back : s + mh_fwd] if mh_len >= 2 else ""

            # Distance from cleavage site to the repaired junction arms
            dist_to_cut_center = abs(cut_index - s) + abs(e - cut_index) - d_len

            if mh_len >= 2 and d_len >= 2:
                # Bae et al. (2014) + inDelphi distance-weighted MMEJ biophysical potential
                gc_cnt = mh_seq.count("G") + mh_seq.count("C")
                gc_bonus = 1.0 + 0.14 * gc_cnt
                # Staggered Cas12a overhangs favor slightly wider MMEJ deletions (-4 to -12)
                stagger_boost = 1.35 if (cut_geometry == "STAGGERED_5NT_OVERHANG" and 3 <= d_len <= 12) else 1.0
                weight = (
                    2.6
                    * (mh_len ** 2.35)
                    * gc_bonus
                    * math.exp(-d_len / 14.0)
                    * math.exp(-max(0, dist_to_cut_center) / 10.0)
                    * stagger_boost
                )
                pathway = "MMEJ"
            else:
                # Non-MMEJ c-NHEJ small deletions (peaking at -1 to -4 near DSB)
                center_penalty = math.exp(-abs((s + e) / 2.0 - cut_index) / 2.6)
                if cut_geometry == "STAGGERED_5NT_OVERHANG":
                    # Staggered cuts shift baseline deletion mode slightly wider (~3-7 bp)
                    size_weight = math.exp(-abs(d_len - 4.5) / 3.8) * 1.15
                else:
                    size_weight = math.exp(-d_len / 3.6) * (1.25 if d_len == 1 else 1.0)
                weight = 1.8 * size_weight * center_penalty
                pathway = "NHEJ"
                mh_len = 0
                mh_seq = ""

            existing = raw_candidates.get(repaired_full)
            if existing is None or weight > existing["weight"]:
                rep_win, vis_aln = _format_deletion_alignment(seq, s, e)
                label_detail = f"MMEJ: {mh_seq}" if pathway == "MMEJ" else "NHEJ"
                raw_candidates[repaired_full] = {
                    "weight": weight,
                    "indel_size": -d_len,
                    "event_type": "DEL",
                    "pathway": pathway,
                    "indel_label": f"-{d_len} ({label_detail})",
                    "microhomology_seq": mh_seq,
                    "microhomology_len": mh_len,
                    "inserted_seq": "",
                    "deleted_seq": deleted_seq,
                    "repaired_window_seq": rep_win,
                    "visual_alignment": vis_aln,
                }

    # ------------------------------------------------------------------
    # 2. Templated NHEJ Insertions (+1 bp, +2 bp, or staggered fill-in)
    # ------------------------------------------------------------------
    # NT at cut_index - 1 corresponds to SpCas9 guide position 17 (-4 relative to PAM).
    templated_base = seq[cut_index - 1]
    base_bias_map = {"T": 1.0, "A": 0.58, "C": 0.34, "G": 0.14}

    if cut_geometry == "STAGGERED_5NT_OVERHANG":
        # Staggered 5' overhangs occasionally fill in 1-3 nt duplications at lower relative spike
        ins1_weight = 5.5 * base_bias_map.get(templated_base, 0.3)
        ins2_seq = seq[max(0, cut_index - 2):cut_index]
        ins2_weight = 2.8
    else:
        # Blunt SpCas9 strongly duplicates nucleotide -4 (especially T or A) via Pol mu / lambda
        ins1_weight = 18.0 * base_bias_map.get(templated_base, 0.3)
        ins2_seq = templated_base * 2
        ins2_weight = 1.6 * base_bias_map.get(templated_base, 0.3)

    rep1_full = seq[:cut_index] + templated_base + seq[cut_index:]
    rep1_win, vis1_aln = _format_insertion_alignment(seq, cut_index, templated_base)
    raw_candidates[rep1_full] = {
        "weight": ins1_weight,
        "indel_size": 1,
        "event_type": "INS",
        "pathway": "NHEJ_TEMPLATED",
        "indel_label": f"+1 ({templated_base} templated)",
        "microhomology_seq": "",
        "microhomology_len": 0,
        "inserted_seq": templated_base,
        "deleted_seq": "",
        "repaired_window_seq": rep1_win,
        "visual_alignment": vis1_aln,
    }

    if len(ins2_seq) == 2:
        rep2_full = seq[:cut_index] + ins2_seq + seq[cut_index:]
        rep2_win, vis2_aln = _format_insertion_alignment(seq, cut_index, ins2_seq)
        raw_candidates[rep2_full] = {
            "weight": ins2_weight,
            "indel_size": 2,
            "event_type": "INS",
            "pathway": "NHEJ_TEMPLATED",
            "indel_label": f"+2 ({ins2_seq} fill-in)",
            "microhomology_seq": "",
            "microhomology_len": 0,
            "inserted_seq": ins2_seq,
            "deleted_seq": "",
            "repaired_window_seq": rep2_win,
            "visual_alignment": vis2_aln,
        }

    # ------------------------------------------------------------------
    # 3. Normalize Probabilities & Compute Summary Metrics
    # ------------------------------------------------------------------
    sorted_items = sorted(raw_candidates.values(), key=lambda x: x["weight"], reverse=True)
    # Keep informative tail up to 50 alleles for normalization
    retained = sorted_items[:50]
    total_w = sum(item["weight"] for item in retained) or 1.0

    spectrum: Dict[int, float] = {sz: 0.0 for sz in range(-20, 4)}
    events: List[PredictedIndelEvent] = []

    frameshift_pct = 0.0
    mmej_share_pct = 0.0
    nhej_share_pct = 0.0
    shannon_h = 0.0

    for idx, item in enumerate(retained):
        prob = (item["weight"] / total_w) * 100.0
        p_frac = prob / 100.0
        if p_frac > 0:
            shannon_h -= p_frac * math.log2(p_frac)

        sz = item["indel_size"]
        is_fs = (abs(sz) % 3) != 0
        if is_fs:
            frameshift_pct += prob
        if item["pathway"] == "MMEJ":
            mmej_share_pct += prob
        else:
            nhej_share_pct += prob

        if -20 <= sz <= 3:
            spectrum[sz] = round(spectrum.get(sz, 0.0) + prob, 2)

        if idx < top_k:
            events.append(
                PredictedIndelEvent(
                    rank=idx + 1,
                    indel_label=item["indel_label"],
                    indel_size=sz,
                    event_type=item["event_type"],
                    pathway=item["pathway"],
                    probability_pct=round(prob, 2),
                    is_frameshift=is_fs,
                    microhomology_seq=item["microhomology_seq"],
                    microhomology_len=item["microhomology_len"],
                    inserted_seq=item["inserted_seq"],
                    deleted_seq=item["deleted_seq"],
                    repaired_window_seq=item["repaired_window_seq"],
                    visual_alignment=item["visual_alignment"],
                )
            )

    frameshift_pct = round(min(100.0, frameshift_pct), 2)
    in_frame_pct = round(max(0.0, 100.0 - frameshift_pct), 2)
    mmej_share_pct = round(mmej_share_pct, 2)
    nhej_share_pct = round(max(0.0, 100.0 - mmej_share_pct), 2)
    top1_pct = events[0].probability_pct if events else 0.0

    max_entropy = math.log2(max(2, len(retained)))
    precision_score = round(max(0.0, min(100.0, (1.0 - (shannon_h / max_entropy)) * 100.0 + top1_pct * 0.25)), 1)

    if frameshift_pct >= 75.0:
        ko_tier = "HIGH_KO"
    elif frameshift_pct >= 58.0:
        ko_tier = "MODERATE_KO"
    else:
        ko_tier = "LOW_IN_FRAME_BIASED"

    notes: List[str] = []
    if cut_geometry == "STAGGERED_5NT_OVERHANG":
        notes.append("Staggered 5' overhang cleavage shifts repair spectrum away from +1 blunt insertions toward medium deletions.")
    else:
        if templated_base in ("T", "A"):
            notes.append(
                f"Position -4 upstream of PAM carries '{templated_base}', strongly favoring +1 bp templated NHEJ insertions (frameshift +1)."
            )
        else:
            notes.append(
                f"Position -4 upstream of PAM carries '{templated_base}', attenuating +1 insertion dominance and favoring deletion outcomes."
            )

    top_mmej = next((ev for ev in events if ev.pathway == "MMEJ"), None)
    if top_mmej:
        notes.append(
            f"Primary microhomology repeat '{top_mmej.microhomology_seq}' ({top_mmej.microhomology_len} nt) drives a {top_mmej.indel_size} bp MMEJ deletion ({top_mmej.probability_pct:.1f}%)."
        )
    else:
        notes.append("No extended (>=2 nt) microhomology repeats found near the cut; canonical NHEJ dominates repair.")

    if frameshift_pct >= 75.0:
        notes.append(f"High clinical knockout predictability: {frameshift_pct:.1f}% of edited alleles disrupt the reading frame.")
    elif in_frame_pct >= 35.0:
        notes.append(
            f"Caution: {in_frame_pct:.1f}% of predicted edits are in-frame (3n bp); consider screening alternate guides if full loss-of-function is required."
        )

    return IndelPredictionResult(
        target_context_dna=seq,
        cut_index=cut_index,
        cut_geometry=cut_geometry,
        context_source=context_source,
        frameshift_pct=frameshift_pct,
        in_frame_pct=in_frame_pct,
        mmej_share_pct=mmej_share_pct,
        nhej_share_pct=nhej_share_pct,
        top1_allele_pct=round(top1_pct, 2),
        repair_precision_score=precision_score,
        knockout_efficacy_tier=ko_tier,
        dominant_event=events[0].indel_label if events else "N/A",
        top_events=events,
        indel_spectrum={k: round(v, 2) for k, v in sorted(spectrum.items())},
        pathway_notes=notes,
    )
