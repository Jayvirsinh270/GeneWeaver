"""
sgRNA Secondary Structure, MFE Folding & Scaffold Integrity Engine.

Models thermodynamic RNA folding for CRISPR guide spacers paired with their
nuclease-specific tracrRNA scaffold or 5' direct repeat:
1. Spacer self-folding hairpins (internal stems blocking R-loop formation).
2. Spacer-to-scaffold cross-hybridization (misfolding the repeat:anti-repeat stem).
3. Seed-core solvent accessibility (% of unpaired nucleotides in the seed region).
4. Automated 5'-distal folding-rescue mutagenesis (breaks stems without altering seed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from geneweaver.biology.nucleases import get_supported_nucleases


# Critical nuclease-specific scaffold/direct-repeat windows (RNA alphabet)
# Used for fast O(N^3) thermodynamic DP folding against the spacer.
NUCLEASE_SCAFFOLD_PROFILES: Dict[str, Dict[str, str]] = {
    "sp_cas9": {
        "orientation": "3_PRIME",
        "scaffold_name": "SpCas9 Standard tracrRNA Repeat:Anti-Repeat",
        "scaffold_rna": "GUUUUAGAGCUAGAAAUAGCAAGUUAAAAUAAGGCU",
    },
    "sp_cas9_hf1": {
        "orientation": "3_PRIME",
        "scaffold_name": "SpCas9-HF1 tracrRNA Repeat:Anti-Repeat",
        "scaffold_rna": "GUUUUAGAGCUAGAAAUAGCAAGUUAAAAUAAGGCU",
    },
    "hifi_cas9": {
        "orientation": "3_PRIME",
        "scaffold_name": "HiFi Cas9 Alt-R tracrRNA Repeat:Anti-Repeat",
        "scaffold_rna": "GUUUUAGAGCUAGAAAUAGCAAGUUAAAAUAAGGCU",
    },
    "spry_cas9": {
        "orientation": "3_PRIME",
        "scaffold_name": "SpRY Cas9 tracrRNA Repeat:Anti-Repeat",
        "scaffold_rna": "GUUUUAGAGCUAGAAAUAGCAAGUUAAAAUAAGGCU",
    },
    "sa_cas9": {
        "orientation": "3_PRIME",
        "scaffold_name": "SaCas9 Compact tracrRNA Stem-Loop",
        "scaffold_rna": "GUUUUAGUACUCUGUAAUGAAAAUUACAGAAUCUACUAAAACAA",
    },
    "cas12a_cpf1": {
        "orientation": "5_PRIME",
        "scaffold_name": "AsCas12a 5' Direct-Repeat Pseudoknot Handle",
        "scaffold_rna": "AAUUUCUACUAAGUGUAGAU",
    },
    "cas_mini": {
        "orientation": "5_PRIME",
        "scaffold_name": "CasMINI / Cas12f 5' Direct-Repeat Handle",
        "scaffold_rna": "GGGACAGGAAGGUCUUUGAU",
    },
}

# Nearest-neighbor simplified Turner-inspired base-pair energies (kcal/mol; negative = stabilizing)
_PAIR_ENERGY: Dict[Tuple[str, str], float] = {
    ("G", "C"): -2.4,
    ("C", "G"): -2.4,
    ("A", "U"): -1.3,
    ("U", "A"): -1.3,
    ("G", "U"): -0.8,
    ("U", "G"): -0.8,
}
_MIN_HAIRPIN_LOOP = 3
_STACK_BONUS = -0.75       # Coaxial stacking stabilization for adjacent paired bases
_LOOP_INIT_PENALTY = 2.8   # Entropic initiation penalty (prevents isolated spurious A-U/G-U pairs)


@dataclass
class BasePairArc:
    """Represents one predicted RNA base pair (0-indexed within full construct)."""
    i: int
    j: int
    base_i: str
    base_j: str
    region: str  # 'SPACER_SELF', 'CROSS_SCAFFOLD', or 'SCAFFOLD_NATIVE'


@dataclass
class FoldingRescueSuggestion:
    """Single-nucleotide distal mutation proposed to disrupt deleterious RNA hairpins."""
    mutated_guide_dna: str
    mutation_label: str
    new_delta_g_kcal: float
    new_structural_score: float
    score_gain: float


@dataclass
class SgRNAFoldingReport:
    """Complete secondary structure, MFE, and scaffold integrity analysis for an sgRNA."""
    guide_dna: str
    guide_rna: str
    nuclease_id: str
    nuclease_name: str
    scaffold_name: str
    full_construct_rna: str
    dot_bracket_full: str
    dot_bracket_spacer: str
    spacer_range: Tuple[int, int]       # (start, end_exclusive) 0-indexed in full construct
    scaffold_range: Tuple[int, int]     # (start, end_exclusive) 0-indexed in full construct
    spacer_self_delta_g: float          # kcal/mol (spacer folded in isolation)
    full_construct_delta_g: float       # kcal/mol (spacer + scaffold)
    spacer_paired_bases: int
    cross_scaffold_pairs: int
    max_stem_length: int
    seed_accessibility_pct: float       # % of seed bases unpaired
    scaffold_integrity_pct: float       # % of expected native scaffold structure preserved
    structural_integrity_score: float   # 0 - 100 composite quality score
    folding_tier: str                   # 'OPTIMAL_FOLD', 'MODERATE_HAIRPIN', 'SEVERE_MISFOLD'
    arcs: List[BasePairArc] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    rescue_suggestions: List[FoldingRescueSuggestion] = field(default_factory=list)
    summary: str = ""


def _dna_to_rna(seq: str) -> str:
    """Converts DNA nucleotides to RNA (`T` -> `U`)."""
    cleaned = "".join(ch for ch in seq.upper().strip() if ch in ("A", "C", "G", "T", "U"))
    return cleaned.replace("T", "U")


def _solve_mfe_folding(rna: str) -> Tuple[float, str, List[Tuple[int, int]]]:
    """
    Zuker-style thermodynamic DP solver for short sgRNA/scaffold sequences.
    Enforces entropic loop initiation so only stacked stems fold stably.
    Returns `(delta_g_kcal_mol, dot_bracket, sorted_pairs)`.
    """
    n = len(rna)
    if n < 5:
        return 0.0, "." * n, []

    inf = 1e9
    dp = [[0.0] * n for _ in range(n)]
    pair_dp = [[inf] * n for _ in range(n)]
    choice = [[None] * n for _ in range(n)]
    pair_choice = [[None] * n for _ in range(n)]

    for span in range(_MIN_HAIRPIN_LOOP + 1, n):
        for i in range(0, n - span):
            j = i + span
            best = dp[i + 1][j]
            best_act = ("UNPAIR_I", 0)

            if dp[i][j - 1] < best:
                best = dp[i][j - 1]
                best_act = ("UNPAIR_J", 0)

            pair_e = _PAIR_ENERGY.get((rna[i], rna[j]))
            if pair_e is not None:
                # Option A: Hairpin loop closed by (i, j)
                p_best = pair_e + _LOOP_INIT_PENALTY
                p_act = ("HAIRPIN", 0)

                # Option B: Coaxial stack directly on (i+1, j-1)
                if j - i >= _MIN_HAIRPIN_LOOP + 3 and pair_dp[i + 1][j - 1] < inf / 2:
                    cand_stack = pair_e + _STACK_BONUS + pair_dp[i + 1][j - 1]
                    if cand_stack < p_best:
                        p_best = cand_stack
                        p_act = ("STACK", 0)

                # Option C: Multi-branch / interior loop enclosing dp[i+1][j-1]
                cand_multi = pair_e + _LOOP_INIT_PENALTY + dp[i + 1][j - 1]
                if cand_multi < p_best:
                    p_best = cand_multi
                    p_act = ("MULTI", 0)

                pair_dp[i][j] = p_best
                pair_choice[i][j] = p_act
                if p_best < best:
                    best = p_best
                    best_act = ("PAIR", 0)

            for k in range(i + 1, j):
                split_e = dp[i][k] + dp[k + 1][j]
                if split_e < best:
                    best = split_e
                    best_act = ("SPLIT", k)

            dp[i][j] = best
            choice[i][j] = best_act

    pairs: List[Tuple[int, int]] = []
    # Stack items: (mode, i, j) where mode is 'OPT' or 'PAIR'
    stack_trace: List[Tuple[str, int, int]] = [("OPT", 0, n - 1)]
    while stack_trace:
        mode, i, j = stack_trace.pop()
        if j - i <= _MIN_HAIRPIN_LOOP:
            continue
        if mode == "PAIR":
            pairs.append((i, j))
            p_act = pair_choice[i][j]
            if p_act is None:
                continue
            p_kind, _ = p_act
            if p_kind == "STACK":
                stack_trace.append(("PAIR", i + 1, j - 1))
            elif p_kind == "MULTI":
                stack_trace.append(("OPT", i + 1, j - 1))
        else:
            act = choice[i][j]
            if act is None:
                continue
            kind, val = act
            if kind == "UNPAIR_I":
                stack_trace.append(("OPT", i + 1, j))
            elif kind == "UNPAIR_J":
                stack_trace.append(("OPT", i, j - 1))
            elif kind == "PAIR":
                stack_trace.append(("PAIR", i, j))
            elif kind == "SPLIT":
                stack_trace.append(("OPT", i, val))
                stack_trace.append(("OPT", val + 1, j))

    pairs.sort()
    dots = ["."] * n
    for i, j in pairs:
        dots[i] = "("
        dots[j] = ")"

    return round(dp[0][n - 1], 2), "".join(dots), pairs


def _longest_contiguous_stem(pairs: List[Tuple[int, int]], spacer_start: int, spacer_end: int) -> int:
    """Computes longest contiguous stacked stem involving at least one spacer base."""
    pair_set = set(pairs)
    max_len = 0
    for i, j in pairs:
        in_spacer = (spacer_start <= i < spacer_end) or (spacer_start <= j < spacer_end)
        if not in_spacer:
            continue
        length = 1
        ci, cj = i + 1, j - 1
        while (ci, cj) in pair_set:
            length += 1
            ci += 1
            cj -= 1
        if length > max_len:
            max_len = length
    return max_len


def _score_folding_metrics(
    guide_dna: str,
    nuclease_id: str,
) -> SgRNAFoldingReport:
    """Internal worker computing complete SgRNAFoldingReport without rescue search."""
    nucs = get_supported_nucleases()
    nuc = nucs.get(nuclease_id, nucs["sp_cas9"])
    sc_prof = NUCLEASE_SCAFFOLD_PROFILES.get(nuc.id, NUCLEASE_SCAFFOLD_PROFILES["sp_cas9"])

    guide_clean = "".join(ch for ch in guide_dna.upper().strip() if ch in ("A", "C", "G", "T"))
    if len(guide_clean) < 15:
        raise ValueError("Guide sequence must contain at least 15 valid A/C/G/T nucleotides.")

    guide_rna = _dna_to_rna(guide_clean)
    scaffold_rna = sc_prof["scaffold_rna"]
    orient = sc_prof["orientation"]

    if orient == "5_PRIME":
        full_rna = scaffold_rna + guide_rna
        sc_start, sc_end = 0, len(scaffold_rna)
        sp_start, sp_end = len(scaffold_rna), len(full_rna)
    else:
        full_rna = guide_rna + scaffold_rna
        sp_start, sp_end = 0, len(guide_rna)
        sc_start, sc_end = len(guide_rna), len(full_rna)

    self_dg, _, self_pairs = _solve_mfe_folding(guide_rna)
    full_dg, full_dot, full_pairs = _solve_mfe_folding(full_rna)

    arcs: List[BasePairArc] = []
    spacer_paired_indices = set()
    cross_pairs = 0
    native_scaffold_pairs = 0
    total_scaffold_pairs = 0

    for i, j in full_pairs:
        i_sp = sp_start <= i < sp_end
        j_sp = sp_start <= j < sp_end
        if i_sp and j_sp:
            reg = "SPACER_SELF"
            spacer_paired_indices.add(i - sp_start)
            spacer_paired_indices.add(j - sp_start)
        elif i_sp or j_sp:
            reg = "CROSS_SCAFFOLD"
            cross_pairs += 1
            if i_sp:
                spacer_paired_indices.add(i - sp_start)
            if j_sp:
                spacer_paired_indices.add(j - sp_start)
        else:
            reg = "SCAFFOLD_NATIVE"
            native_scaffold_pairs += 1

        if (sc_start <= i < sc_end) or (sc_start <= j < sc_end):
            total_scaffold_pairs += 1

        arcs.append(BasePairArc(i=i, j=j, base_i=full_rna[i], base_j=full_rna[j], region=reg))

    # Seed accessibility (1-indexed seed range on spacer)
    s_start, s_end = nuc.seed_region_range
    seed_positions = [idx for idx in range(max(0, s_start - 1), min(len(guide_rna), s_end))]
    if seed_positions:
        unpaired_seed = sum(1 for idx in seed_positions if idx not in spacer_paired_indices)
        seed_access_pct = round((unpaired_seed / len(seed_positions)) * 100.0, 1)
    else:
        seed_access_pct = 100.0

    # Scaffold integrity: fraction of scaffold pairs that remain native (not hijacked by spacer)
    scaffold_integrity_pct = (
        round((native_scaffold_pairs / total_scaffold_pairs) * 100.0, 1)
        if total_scaffold_pairs > 0
        else 100.0
    )

    max_stem = _longest_contiguous_stem(full_pairs, sp_start, sp_end)
    self_stem = _longest_contiguous_stem(self_pairs, 0, len(guide_rna))
    max_stem = max(max_stem, self_stem)

    # Structural Integrity Score (0 - 100)
    score = 98.0
    if self_dg < -5.0:
        score -= min(35.0, abs(self_dg + 5.0) * 3.5)
    score -= cross_pairs * 4.5
    score -= max(0, max_stem - 3) * 6.5
    score -= max(0.0, (100.0 - seed_access_pct) * 0.30)
    score = round(max(5.0, min(100.0, score)), 1)

    warnings: List[str] = []
    if self_dg <= -8.5:
        warnings.append(
            f"Strong internal spacer hairpin (ΔG = {self_dg:.1f} kcal/mol) may block Cas R-loop nucleation."
        )
    if cross_pairs >= 4:
        warnings.append(
            f"Spacer forms {cross_pairs} cross-pairs with {sc_prof['scaffold_name']}, risking scaffold misfolding."
        )
    if seed_access_pct < 55.0:
        warnings.append(
            f"Low seed-core accessibility ({seed_access_pct:.1f}% unpaired in nt {s_start}–{s_end}) reduces target DNA invasion."
        )
    if max_stem >= 5:
        warnings.append(
            f"Contiguous {max_stem}-bp RNA stem detected; high probability of persistent hairpin arrest."
        )

    if score >= 78.0:
        tier = "OPTIMAL_FOLD"
        summary = (
            f"Clean sgRNA fold ({score}/100): high seed accessibility ({seed_access_pct}%) and intact scaffold architecture."
        )
    elif score >= 52.0:
        tier = "MODERATE_HAIRPIN"
        summary = (
            f"Moderate secondary structure ({score}/100, ΔG={self_dg:.1f} kcal/mol): minor hairpin competition may attenuate editing."
        )
    else:
        tier = "SEVERE_MISFOLD"
        summary = (
            f"Severe sgRNA misfold ({score}/100, {cross_pairs} scaffold cross-pairs): likely low ribonucleoprotein activity."
        )

    return SgRNAFoldingReport(
        guide_dna=guide_clean,
        guide_rna=guide_rna,
        nuclease_id=nuc.id,
        nuclease_name=nuc.name,
        scaffold_name=sc_prof["scaffold_name"],
        full_construct_rna=full_rna,
        dot_bracket_full=full_dot,
        dot_bracket_spacer=full_dot[sp_start:sp_end],
        spacer_range=(sp_start, sp_end),
        scaffold_range=(sc_start, sc_end),
        spacer_self_delta_g=self_dg,
        full_construct_delta_g=full_dg,
        spacer_paired_bases=len(spacer_paired_indices),
        cross_scaffold_pairs=cross_pairs,
        max_stem_length=max_stem,
        seed_accessibility_pct=seed_access_pct,
        scaffold_integrity_pct=scaffold_integrity_pct,
        structural_integrity_score=score,
        folding_tier=tier,
        arcs=arcs,
        warnings=warnings,
        summary=summary,
    )


def predict_sgrna_folding(
    guide_dna: str,
    nuclease_id: str = "sp_cas9",
    suggest_rescues: bool = True,
) -> SgRNAFoldingReport:
    """
    Predicts sgRNA/crRNA secondary structure, free energy (ΔG), seed accessibility,
    and scaffold integrity, plus distal 5'-end rescue mutations when hairpins are detected.
    """
    report = _score_folding_metrics(guide_dna=guide_dna, nuclease_id=nuclease_id)
    if not suggest_rescues or report.structural_integrity_score >= 88.0:
        return report

    nucs = get_supported_nucleases()
    nuc = nucs.get(nuclease_id, nucs["sp_cas9"])
    s_start, s_end = nuc.seed_region_range
    dna = report.guide_dna

    # Test single-base distal (non-seed) substitutions that rescue folding without touching seed core
    distal_indices = [
        idx for idx in range(len(dna))
        if not (s_start <= (idx + 1) <= s_end)
    ]
    # Limit search to outer 6 distal bases to keep rescue generation instant
    probe_indices = (distal_indices[-4:] if nuc.pam_orientation == "5_PRIME" else distal_indices[:5])

    candidates: List[FoldingRescueSuggestion] = []
    seen = {dna}
    for idx in probe_indices:
        orig_b = dna[idx]
        for alt_b in ("A", "C", "G", "T"):
            if alt_b == orig_b:
                continue
            mut = dna[:idx] + alt_b + dna[idx + 1:]
            if mut in seen or "TTTT" in mut:
                continue
            seen.add(mut)
            alt_rep = _score_folding_metrics(mut, nuclease_id=nuclease_id)
            gain = round(alt_rep.structural_integrity_score - report.structural_integrity_score, 1)
            if gain >= 4.0:
                candidates.append(
                    FoldingRescueSuggestion(
                        mutated_guide_dna=mut,
                        mutation_label=f"{orig_b}{idx + 1}{alt_b}",
                        new_delta_g_kcal=alt_rep.spacer_self_delta_g,
                        new_structural_score=alt_rep.structural_integrity_score,
                        score_gain=gain,
                    )
                )

    candidates.sort(key=lambda c: (c.score_gain, c.new_structural_score), reverse=True)
    report.rescue_suggestions = candidates[:3]
    return report
