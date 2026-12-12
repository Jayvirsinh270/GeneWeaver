"""
Wet-Lab sgRNA Cloning Oligo Duplex & RNP Formulation Architect.

Generates ready-to-order Golden Gate annealing oligos (lentiCRISPRv2 / BsmBI,
pX330 / BbsI, pU6-pegRNA / BsaI, AsCas12a pY010), T7 In-Vitro Transcription (IVT)
DNA templates, Pol-III U6 5'-G rule handling, internal restriction-site QC,
and Cas9/Cas12a ribonucleoprotein (RNP) molar stoichiometry calculators.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from geneweaver.biology.nucleases import get_supported_nucleases
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.exceptions import InvalidGuideError
from geneweaver.parser.bit_encoder import get_reverse_complement
from geneweaver.parser.validator import validate_and_clean_guide


# Canonical Golden Gate & IVT vector specifications
CLONING_VECTORS: Dict[str, Dict[str, object]] = {
    "lenticrisprv2_bsmbi": {
        "name": "lentiCRISPRv2 / pLentiGuide-Puro (BsmBI)",
        "enzyme": "BsmBI",
        "enzyme_motifs": ("CGTCTC", "GAGACG"),
        "promoter": "Human U6 (Pol-III)",
        "sense_overhang": "CACC",
        "antisense_overhang": "AAAC",
        "requires_5prime_g": True,
        "mode": "GOLDEN_GATE_DUPLEX",
        "notes": "Lentiviral all-in-one SpCas9 + puromycin vector (Sanjana et al., Nature Methods 2014).",
    },
    "px330_bbsi": {
        "name": "pX330 / pX458-GFP / pX459-Puro (BbsI)",
        "enzyme": "BbsI",
        "enzyme_motifs": ("GAAGAC", "GTCTTC"),
        "promoter": "Human U6 (Pol-III)",
        "sense_overhang": "CACC",
        "antisense_overhang": "AAAC",
        "requires_5prime_g": True,
        "mode": "GOLDEN_GATE_DUPLEX",
        "notes": "Transient mammalian expression plasmid (Ran et al., Nature Protocols 2013).",
    },
    "pu6_pegrna_bsai": {
        "name": "pU6-pegRNA-GG-acceptor (BsaI)",
        "enzyme": "BsaI",
        "enzyme_motifs": ("GGTCTC", "GAGACC"),
        "promoter": "Human U6 (Pol-III)",
        "sense_overhang": "CACC",
        "antisense_overhang": "AAAC",
        "requires_5prime_g": True,
        "mode": "GOLDEN_GATE_DUPLEX",
        "notes": "Prime Editing spacer acceptor (Anzalone et al., Nature 2019; Addgene #132777).",
    },
    "cas12a_py010_bsmbi": {
        "name": "AsCas12a / pY010 crRNA Vector (BsmBI)",
        "enzyme": "BsmBI",
        "enzyme_motifs": ("CGTCTC", "GAGACG"),
        "promoter": "Human U6 + AsCas12a Direct Repeat",
        "sense_overhang": "AGAT",
        "antisense_overhang": "AAAA",
        "requires_5prime_g": False,
        "mode": "CAS12A_CRRNA",
        "direct_repeat": "TAATTTCTACTCTTGTAGAT",
        "notes": "Encodes U6-driven AsCas12a direct repeat; oligos include 3' Pol-III TTTTT terminator.",
    },
    "t7_ivt_rnp": {
        "name": "T7 IVT DNA Template (Cell-Free RNP Synthesis)",
        "enzyme": "T7 RNA Polymerase",
        "enzyme_motifs": (),
        "promoter": "T7 Promoter (5'-TAATACGACTCACTATAGG-3')",
        "sense_overhang": "TAATACGACTCACTATAGG",
        "antisense_overhang": "",
        "requires_5prime_g": False,
        "mode": "T7_IVT",
        "scaffold_overlap": "GTTTTAGAGCTAGAAATAGC",
        "notes": "PCR-assembled DNA template for HiScribe T7 in-vitro transcription of sgRNA for RNP nucleofection.",
    },
}


@dataclass
class CloningOligoDesign:
    """Synthesizable cloning oligo pair and QC dossier for a CRISPR guide."""
    guide_seq: str
    nuclease_id: str
    nuclease_name: str
    vector_id: str
    vector_name: str
    restriction_enzyme: str
    promoter: str
    sense_oligo_5to3: str
    antisense_oligo_5to3: str
    sense_length_nt: int
    antisense_length_nt: int
    sense_gc_pct: float
    sense_tm_c: float
    u6_5prime_g_prepended: bool
    full_crrna_transcript_5to3: str
    cloning_compatible: bool
    warnings: List[str] = field(default_factory=list)
    protocol_notes: List[str] = field(default_factory=list)


@dataclass
class RNPFormulation:
    """Wet-lab Cas9/Cas12a ribonucleoprotein (RNP) complexing recipe."""
    nuclease_id: str
    nuclease_name: str
    reaction_count: int
    overage_pct: float
    cas_pmol_per_rxn: float
    sgrna_pmol_per_rxn: float
    molar_ratio_sgrna_to_cas: float
    cas_protein_ul: float
    sgrna_ul: float
    buffer_10x_ul: float
    water_ul: float
    total_mix_ul: float
    cas_mass_ug: float
    sgrna_mass_ug: float
    assembly_protocol: List[str] = field(default_factory=list)


def get_supported_cloning_vectors() -> Dict[str, Dict[str, object]]:
    """Returns supported cloning plasmid backbones and IVT synthesis templates."""
    return CLONING_VECTORS


def design_cloning_oligos(
    guide_seq: str,
    vector_id: str = "lenticrisprv2_bsmbi",
    nuclease_id: str = "sp_cas9",
    enforce_u6_g: bool = True,
) -> CloningOligoDesign:
    """
    Designs annealed sense/antisense cloning oligos or T7 IVT primers for `guide_seq`,
    handling the U6 5'-G rule, Golden Gate restriction overhangs, and enzyme site QC.
    """
    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(nuclease_id, nuc_dict["sp_cas9"])
    vec = CLONING_VECTORS.get(vector_id, CLONING_VECTORS["lenticrisprv2_bsmbi"])

    try:
        clean_guide = validate_and_clean_guide(guide_seq, expected_length=nuc.guide_length_nt)
    except InvalidGuideError as exc:
        raise ValueError(exc.message) from exc

    warnings: List[str] = []
    notes: List[str] = []
    mode = str(vec["mode"])
    g_prepended = False

    if mode == "GOLDEN_GATE_DUPLEX":
        rc_guide = get_reverse_complement(clean_guide)
        needs_g = bool(vec.get("requires_5prime_g", True)) and enforce_u6_g and not clean_guide.startswith("G")
        if needs_g:
            g_prepended = True
            sense_oligo = f"{vec['sense_overhang']}G{clean_guide}"
            antisense_oligo = f"{vec['antisense_overhang']}{rc_guide}C"
            notes.append(
                "Prepended 5'-G (with matched 3'-C on antisense) to maximize Pol-III U6 promoter transcription."
            )
        else:
            sense_oligo = f"{vec['sense_overhang']}{clean_guide}"
            antisense_oligo = f"{vec['antisense_overhang']}{rc_guide}"
            if clean_guide.startswith("G"):
                notes.append("Spacer naturally starts with 5'-G; no extra G nucleotide added.")
        transcript = ("G" if g_prepended else "") + clean_guide

    elif mode == "CAS12A_CRRNA":
        rc_guide = get_reverse_complement(clean_guide)
        sense_oligo = f"AGAT{clean_guide}TTTTT"
        antisense_oligo = f"AAAA{rc_guide}A"
        transcript = f"{vec.get('direct_repeat', '')}{clean_guide}"
        notes.append("Includes 5'-AGAT overhang downstream of vector Direct Repeat and 3'-TTTTT U6 terminator.")

    else:
        # T7 IVT DNA primer + constant scaffold overlap
        t7_core = "TAATACGACTCACTATAGG"
        spacer_for_t7 = clean_guide[2:] if clean_guide.startswith("GG") else (
            clean_guide[1:] if clean_guide.startswith("G") else clean_guide
        )
        overlap = str(vec.get("scaffold_overlap", "GTTTTAGAGCTAGAAATAGC"))
        sense_oligo = f"{t7_core}{spacer_for_t7}{overlap}"
        antisense_oligo = "AAAAGCACCGACTCGGTGCCACTTTTTCAAGTTGATAACGGACTAGCCTTATTTTAACTTGCTATTTCTAGCTCTAAAAC"
        transcript = f"GG{spacer_for_t7}"
        notes.append(
            "Use sense primer with universal tracrRNA reverse oligo for overlap PCR, then run T7 IVT at 37°C for 4h."
        )

    # Restriction enzyme and terminator compatibility checks
    for motif in vec.get("enzyme_motifs", ()):
        if motif in clean_guide:
            warnings.append(
                f"Internal {vec['enzyme']} site ('{motif}') detected inside spacer — Golden Gate digestion will cleave the insert."
            )
    if mode != "T7_IVT" and "TTTT" in clean_guide:
        warnings.append(
            "Internal 'TTTT' motif detected — causes premature Pol-III U6 RNA polymerase termination."
        )
    if mode == "CAS12A_CRRNA" and nuc.id not in ("cas12a_cpf1", "cas_mini"):
        warnings.append(
            f"Vector {vec['name']} is tailored for 5'-PAM Cas12 crRNAs, whereas active nuclease is {nuc.name}."
        )

    gc_pct = calculate_gc_content(clean_guide)
    tm_c = estimate_melting_temp(clean_guide)
    notes.append(
        f"Annealing: mix 10 uM sense + 10 uM antisense in T4 ligase buffer; 95°C 5 min, ramp down 0.1°C/s to 25°C."
        if mode != "T7_IVT"
        else "Purify IVT sgRNA with Monarch/MEGAclear spin columns before RNP complexing."
    )

    return CloningOligoDesign(
        guide_seq=clean_guide,
        nuclease_id=nuc.id,
        nuclease_name=nuc.name,
        vector_id=vector_id if vector_id in CLONING_VECTORS else "lenticrisprv2_bsmbi",
        vector_name=str(vec["name"]),
        restriction_enzyme=str(vec["enzyme"]),
        promoter=str(vec["promoter"]),
        sense_oligo_5to3=sense_oligo,
        antisense_oligo_5to3=antisense_oligo,
        sense_length_nt=len(sense_oligo),
        antisense_length_nt=len(antisense_oligo),
        sense_gc_pct=gc_pct,
        sense_tm_c=tm_c,
        u6_5prime_g_prepended=g_prepended,
        full_crrna_transcript_5to3=transcript,
        cloning_compatible=(len(warnings) == 0),
        warnings=warnings,
        protocol_notes=notes,
    )


def design_cloning_oligos_batch(
    guides: List[str],
    vector_id: str = "lenticrisprv2_bsmbi",
    nuclease_id: str = "sp_cas9",
    enforce_u6_g: bool = True,
) -> List[CloningOligoDesign]:
    """Batch-designs cloning oligo pairs for a list of validated candidate spacers."""
    designs: List[CloningOligoDesign] = []
    seen = set()
    for raw_g in guides:
        g_clean = (raw_g or "").strip().upper()
        if not g_clean or g_clean in seen:
            continue
        seen.add(g_clean)
        designs.append(
            design_cloning_oligos(
                guide_seq=g_clean,
                vector_id=vector_id,
                nuclease_id=nuclease_id,
                enforce_u6_g=enforce_u6_g,
            )
        )
    return designs


def calculate_rnp_formulation(
    nuclease_id: str = "sp_cas9",
    reaction_count: int = 1,
    cas_pmol_per_rxn: float = 20.0,
    molar_ratio_sgrna_to_cas: float = 1.5,
    cas_stock_um: float = 20.0,
    sgrna_stock_um: float = 100.0,
    rxn_volume_ul: float = 10.0,
    overage_pct: float = 10.0,
) -> RNPFormulation:
    """
    Computes exact microliter reagent volumes and molar masses for benchtop
    CRISPR RNP complex formation (nucleofection / electroporation / LNP).
    """
    if reaction_count < 1 or reaction_count > 384:
        raise ValueError("reaction_count must be between 1 and 384.")
    if cas_stock_um <= 0 or sgrna_stock_um <= 0:
        raise ValueError("Stock concentrations must be positive.")
    if cas_pmol_per_rxn <= 0 or molar_ratio_sgrna_to_cas < 1.0:
        raise ValueError("cas_pmol_per_rxn must be > 0 and molar_ratio_sgrna_to_cas >= 1.0.")

    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(nuclease_id, nuc_dict["sp_cas9"])

    scale = reaction_count * (1.0 + max(0.0, overage_pct) / 100.0)
    sgrna_pmol_per_rxn = round(cas_pmol_per_rxn * molar_ratio_sgrna_to_cas, 2)

    # pmol / uM = uL (since 1 uM = 1 pmol/uL)
    cas_ul = round((cas_pmol_per_rxn * scale) / cas_stock_um, 2)
    sgrna_ul = round((sgrna_pmol_per_rxn * scale) / sgrna_stock_um, 2)
    total_ul = round(max(rxn_volume_ul * scale, (cas_ul + sgrna_ul) * 1.25), 2)
    buffer_ul = round(total_ul * 0.10, 2)
    water_ul = round(max(0.0, total_ul - cas_ul - sgrna_ul - buffer_ul), 2)

    # Approximate molecular weight: ~110 Da per amino acid; ~32.5 kDa for ~100 nt sgRNA
    cas_mw_kda = (nuc.protein_size_aa * 110.0) / 1000.0
    sgrna_mw_kda = 14.0 if nuc.id in ("cas12a_cpf1", "cas_mini") else 32.5
    cas_ug = round((cas_pmol_per_rxn * scale * cas_mw_kda) / 1000.0, 2)
    sgrna_ug = round((sgrna_pmol_per_rxn * scale * sgrna_mw_kda) / 1000.0, 2)

    protocol = [
        f"1. Add {water_ul} uL nuclease-free H2O and {buffer_ul} uL 10x Cas Buffer (NEBuffer r3.1 / PBS) to sterile PCR tube.",
        f"2. Add {sgrna_ul} uL synthetic sgRNA/crRNA ({sgrna_stock_um} uM stock; {sgrna_pmol_per_rxn} pmol/rxn).",
        f"3. Gently pipette-mix in {cas_ul} uL purified {nuc.name} protein ({cas_stock_um} uM; {cas_pmol_per_rxn} pmol/rxn) — do not vortex.",
        f"4. Incubate at room temperature (20–25°C) for 15 min to assemble {molar_ratio_sgrna_to_cas:.1f}:1 RNP complex, then keep on ice.",
    ]

    return RNPFormulation(
        nuclease_id=nuc.id,
        nuclease_name=nuc.name,
        reaction_count=reaction_count,
        overage_pct=overage_pct,
        cas_pmol_per_rxn=cas_pmol_per_rxn,
        sgrna_pmol_per_rxn=sgrna_pmol_per_rxn,
        molar_ratio_sgrna_to_cas=molar_ratio_sgrna_to_cas,
        cas_protein_ul=cas_ul,
        sgrna_ul=sgrna_ul,
        buffer_10x_ul=buffer_ul,
        water_ul=water_ul,
        total_mix_ul=total_ul,
        cas_mass_ug=cas_ug,
        sgrna_mass_ug=sgrna_ug,
        assembly_protocol=protocol,
    )
