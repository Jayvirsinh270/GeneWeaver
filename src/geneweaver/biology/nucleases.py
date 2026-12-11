"""
Universal Multi-Nuclease Architecture & Biophysical Registry for CRISPR Gene Editing.
Supports SpCas9, SpCas9-HF1, HiFi Cas9, SpRY Cas9, Cas12a (Cpf1), SaCas9, and CasMINI (Cas12f).
Models PAM orientations (5' vs 3'), guide lengths (20nt, 21nt, 23nt),
cut geometries (blunt vs staggered overhangs), off-target fidelity scaling, and AAV packaging limits.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp


@dataclass
class NucleaseProfile:
    """Biophysical and clinical profile of a CRISPR endonuclease."""
    id: str
    name: str
    organism: str
    canonical_pam: str
    pam_orientation: str          # '3_PRIME' or '5_PRIME'
    guide_length_nt: int          # 20, 21, or 23 nt
    cut_geometry: str             # 'BLUNT' or 'STAGGERED_5NT_OVERHANG'
    cleavage_description: str     # e.g., 'Blunt double-strand break 3bp upstream of PAM'
    protein_size_aa: int          # Amino acid length
    aav_packageable: bool         # True if single AAV vector can package nuclease + sgRNA (<4.7kb)
    seed_region_range: Tuple[int, int]  # (start, end) 1-indexed
    ideal_delivery_vector: str
    description: str
    clinical_use_case: str
    specificity_multiplier: float = 1.0  # Off-target cleavage scaling (<1.0 = higher fidelity)
    high_fidelity: bool = False


@dataclass
class NucleaseEvaluation:
    """Evaluation result of a guide RNA against a selected nuclease system."""
    nuclease_id: str
    is_valid_length: bool
    expected_length: int
    actual_length: int
    gc_pct: float
    melting_temp: float
    seed_stability_score: float
    aav_single_vector_fit: bool
    cut_type: str
    cleavage_mechanism: str
    warnings: List[str]
    advantages: List[str]


# Universal Multi-Nuclease Clinical Registry
NUCLEASE_REGISTRY: Dict[str, NucleaseProfile] = {
    "sp_cas9": NucleaseProfile(
        id="sp_cas9",
        name="SpCas9 (Standard)",
        organism="Streptococcus pyogenes",
        canonical_pam="NGG",
        pam_orientation="3_PRIME",
        guide_length_nt=20,
        cut_geometry="BLUNT",
        cleavage_description="Blunt double-stranded break located 3 bp upstream of PAM (between nt 17 and 18).",
        protein_size_aa=1368,
        aav_packageable=False,
        seed_region_range=(11, 20),
        ideal_delivery_vector="Lipid Nanoparticles (LNP) or Ex-Vivo Electroporation",
        description="The gold-standard CRISPR endonuclease with maximum targeting frequency and widespread clinical validation (e.g. Casgevy).",
        clinical_use_case="Gene knockout via Non-Homologous End Joining (NHEJ) and enhancer disruption in ex-vivo hematopoietic cells.",
        specificity_multiplier=1.0,
        high_fidelity=False,
    ),
    "sp_cas9_hf1": NucleaseProfile(
        id="sp_cas9_hf1",
        name="SpCas9-HF1 (High-Fidelity)",
        organism="S. pyogenes (N497A/R661A/Q695A/Q926A)",
        canonical_pam="NGG",
        pam_orientation="3_PRIME",
        guide_length_nt=20,
        cut_geometry="BLUNT",
        cleavage_description="Blunt double-stranded break 3 bp upstream of PAM with attenuated non-specific DNA-phosphate contacts.",
        protein_size_aa=1368,
        aav_packageable=False,
        seed_region_range=(11, 20),
        ideal_delivery_vector="mRNA Lipid Nanoparticles (LNP) or Plasmid Expression",
        description="Engineered high-fidelity SpCas9 variant (Kleinstiver et al., Nature 2016) eliminating >80% of genome-wide off-target cleavage.",
        clinical_use_case="Safety-critical therapeutic editing near proto-oncogenes or repetitive genomic loci.",
        specificity_multiplier=0.20,
        high_fidelity=True,
    ),
    "hifi_cas9": NucleaseProfile(
        id="hifi_cas9",
        name="HiFi Cas9 (R691A RNP)",
        organism="S. pyogenes (IDT Alt-R R691A)",
        canonical_pam="NGG",
        pam_orientation="3_PRIME",
        guide_length_nt=20,
        cut_geometry="BLUNT",
        cleavage_description="Blunt double-stranded break 3 bp upstream of PAM optimized for purified RNP electroporation.",
        protein_size_aa=1368,
        aav_packageable=False,
        seed_region_range=(11, 20),
        ideal_delivery_vector="Purified RNP Electroporation (Ex-Vivo HSC / T-Cell)",
        description="Single-point R691A mutant (Vakulskas et al., Nature Medicine 2018) maintaining full on-target potency as RNP with drastic off-target reduction.",
        clinical_use_case="Ex-vivo clinical HSC / CAR-T manufacturing requiring FDA IND-grade off-target suppression.",
        specificity_multiplier=0.25,
        high_fidelity=True,
    ),
    "spry_cas9": NucleaseProfile(
        id="spry_cas9",
        name="SpRY Cas9 (Near-PAMless)",
        organism="S. pyogenes (SpRY Engineered)",
        canonical_pam="NRN",
        pam_orientation="3_PRIME",
        guide_length_nt=20,
        cut_geometry="BLUNT",
        cleavage_description="Blunt double-stranded break 3 bp upstream of relaxed NRN > NYN PAM motifs.",
        protein_size_aa=1368,
        aav_packageable=False,
        seed_region_range=(11, 20),
        ideal_delivery_vector="Lipid Nanoparticles (LNP) or High-Specificity RNP",
        description="Near-PAMless SpCas9 variant (Walton et al., Science 2020) recognizing NRN (and weakly NYN) across previously untargetable exons.",
        clinical_use_case="Precision targeting of exact pathogenic SNVs or base-editing windows lacking canonical NGG PAMs.",
        specificity_multiplier=1.15,
        high_fidelity=False,
    ),
    "cas12a_cpf1": NucleaseProfile(
        id="cas12a_cpf1",
        name="Cas12a / Cpf1 (Sticky Overhangs)",
        organism="Acidaminococcus sp. / Lachnospiraceae",
        canonical_pam="TTTV",
        pam_orientation="5_PRIME",
        guide_length_nt=23,
        cut_geometry="STAGGERED_5NT_OVERHANG",
        cleavage_description="Staggered 4-5 nt 5'-cohesive overhang cleavage distal to 5' PAM (cuts at nt 18 on non-target and nt 23 on target).",
        protein_size_aa=1307,
        aav_packageable=False,
        seed_region_range=(1, 6),
        ideal_delivery_vector="Electroporation RNP or Engineered LNP",
        description="Single-RNA guided endonuclease requiring only a short crRNA (no tracrRNA needed). Targets AT-rich promoter and non-coding genomic regions.",
        clinical_use_case="Targeted therapeutic gene insertion (Knock-in) via Homology-Directed Repair (HDR) and multiplexed multi-gene excision.",
        specificity_multiplier=0.80,
        high_fidelity=False,
    ),
    "sa_cas9": NucleaseProfile(
        id="sa_cas9",
        name="SaCas9 (AAV-Packageable)",
        organism="Staphylococcus aureus",
        canonical_pam="NNGRRT",
        pam_orientation="3_PRIME",
        guide_length_nt=21,
        cut_geometry="BLUNT",
        cleavage_description="Blunt double-stranded break located 3 bp upstream of PAM (between nt 18 and 19).",
        protein_size_aa=1053,
        aav_packageable=True,
        seed_region_range=(12, 21),
        ideal_delivery_vector="Single Adeno-Associated Virus (AAV8 / AAV9)",
        description="Compact miniature Cas9 endonuclease specifically engineered to overcome the 4.7 kb packaging limit of single AAV gene therapy vectors.",
        clinical_use_case="In-vivo systemic gene therapies targeting CNS, cardiac myocardium, and skeletal muscle via single-capsid AAV delivery.",
        specificity_multiplier=0.90,
        high_fidelity=False,
    ),
    "cas_mini": NucleaseProfile(
        id="cas_mini",
        name="CasMINI / Cas12f (Ultra-Compact)",
        organism="Synthetically Engineered Archaea",
        canonical_pam="TTTR",
        pam_orientation="5_PRIME",
        guide_length_nt=20,
        cut_geometry="STAGGERED_5NT_OVERHANG",
        cleavage_description="Staggered double-stranded break leaving 4-nt overhangs with an ultra-miniature ribonucleoprotein architecture.",
        protein_size_aa=529,
        aav_packageable=True,
        seed_region_range=(1, 8),
        ideal_delivery_vector="All-In-One AAV or Extracellular Nanovesicle",
        description="Revolutionary ultra-compact RNA-guided nuclease (<half the size of Cas9), unlocking all-in-one AAV viral vectors with complex dual guides.",
        clinical_use_case="All-in-one viral AAV delivery and cellular therapies requiring multiplexed dual-promoter expression cassettes.",
        specificity_multiplier=0.85,
        high_fidelity=False,
    ),
}


def get_supported_nucleases() -> Dict[str, NucleaseProfile]:
    """Returns all supported clinical and bioinformatic nuclease systems."""
    return NUCLEASE_REGISTRY


def apply_nuclease_fidelity(
    raw_score: float,
    mismatches: int,
    nuclease_id: str = "sp_cas9",
    bulge_type: str = "NONE",
) -> float:
    """
    Scales raw cleavage probability by engineered nuclease fidelity.
    Exact on-target sites (0 mismatches, no bulge) retain full potency (1.0x),
    whereas mismatched or bulged off-target sites reflect high-fidelity attenuation.
    """
    if mismatches == 0 and bulge_type == "NONE":
        return float(max(0.0, min(1.0, raw_score)))

    profile = NUCLEASE_REGISTRY.get(nuclease_id, NUCLEASE_REGISTRY["sp_cas9"])
    mult = profile.specificity_multiplier
    # High-fidelity variants further suppress multi-mismatch / bulged heteroduplexes
    if profile.high_fidelity:
        if bulge_type != "NONE":
            mult *= 0.45
        elif mismatches >= 2:
            mult *= 0.65

    adjusted = raw_score * mult
    return float(max(0.0, min(1.0, adjusted)))


def evaluate_nuclease_compatibility(
    nuclease_id: str,
    guide_seq: str,
    pam_motif: str = ""
) -> NucleaseEvaluation:
    """
    Evaluates an sgRNA against the specific biophysical rules of the selected nuclease system.
    """
    seq = guide_seq.upper().strip()
    profile = NUCLEASE_REGISTRY.get(nuclease_id, NUCLEASE_REGISTRY["sp_cas9"])

    is_valid_len = (len(seq) == profile.guide_length_nt)
    gc = calculate_gc_content(seq)
    tm = estimate_melting_temp(seq)

    warnings: List[str] = []
    advantages: List[str] = []

    if not is_valid_len:
        warnings.append(
            f"Guide length ({len(seq)} nt) does not match {profile.name} requirement ({profile.guide_length_nt} nt)."
        )

    if profile.id == "cas12a_cpf1":
        if 25.0 <= gc <= 55.0:
            advantages.append(f"Ideal AT-rich GC content ({gc}%) matching Cas12a target preferences.")
        elif gc > 65.0:
            warnings.append(f"High GC content ({gc}%) may hinder Cas12a crRNA R-loop propagation.")
    else:
        if 40.0 <= gc <= 65.0:
            advantages.append(f"Balanced GC content ({gc}%) for optimal duplex hybridisation.")
        elif gc < 30.0 or gc > 70.0:
            warnings.append(f"GC content ({gc}%) is outside optimal 40-65% window.")

    if profile.high_fidelity:
        advantages.append(
            f"High-Fidelity engineered enzyme (~{int((1.0 - profile.specificity_multiplier) * 100)}% off-target reduction)."
        )
    if profile.id == "spry_cas9":
        warnings.append(
            "Relaxed NRN/NYN PAM expands genome-wide target space, increasing total candidate off-target loci."
        )

    if profile.aav_packageable:
        advantages.append(
            f"Compact protein ({profile.protein_size_aa} aa): 100% compatible with single-vector AAV packaging (<4.7 kb)."
        )
    else:
        warnings.append(
            f"Large protein ({profile.protein_size_aa} aa): Requires dual-AAV vectors or non-viral LNP/electroporation."
        )

    if profile.cut_geometry == "STAGGERED_5NT_OVERHANG":
        advantages.append(
            "Staggered 5' overhangs provide cohesive sticky ends that stimulate Homology-Directed Repair (HDR) knock-in."
        )
    else:
        advantages.append(
            "Blunt cleavage facilitates high-efficiency indels via Non-Homologous End Joining (NHEJ) gene knockout."
        )

    s_start, s_end = profile.seed_region_range
    if len(seq) >= s_end:
        seed_subseq = seq[s_start - 1:s_end]
        seed_gc = calculate_gc_content(seed_subseq)
        seed_score = round(min(100.0, seed_gc * 1.5 + 20.0), 1)
    else:
        seed_score = 50.0

    return NucleaseEvaluation(
        nuclease_id=profile.id,
        is_valid_length=is_valid_len,
        expected_length=profile.guide_length_nt,
        actual_length=len(seq),
        gc_pct=gc,
        melting_temp=tm,
        seed_stability_score=seed_score,
        aav_single_vector_fit=profile.aav_packageable,
        cut_type=profile.cut_geometry,
        cleavage_mechanism=profile.cleavage_description,
        warnings=warnings,
        advantages=advantages,
    )


def normalize_guide_for_nuclease(guide_seq: str, nuclease_id: str = "sp_cas9") -> str:
    """
    Adapts an existing guide spacer to the required nucleotide length of `nuclease_id`,
    truncating or 3'-padding deterministically when switching nuclease architectures.
    """
    profile = NUCLEASE_REGISTRY.get(nuclease_id, NUCLEASE_REGISTRY["sp_cas9"])
    clean = "".join(ch for ch in (guide_seq or "").upper().strip() if ch in ("A", "C", "G", "T"))
    target_len = profile.guide_length_nt
    if len(clean) < target_len:
        return clean.ljust(target_len, "A")
    return clean[:target_len]

