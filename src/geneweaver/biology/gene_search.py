"""
Clinical Disease & Gene Target Knowledgebase & sgRNA Auto-Designer.
Enables zero-friction search by clinical disease name or official HGNC gene symbol
(e.g., 'Huntington', 'EGFR', 'BRCA1', 'CFTR', 'PCSK9', 'PD-1', 'Sickle Cell').
Automatically extracts exonic protospacers, evaluates Doench '16 on-target efficiency,
and ranks clinical-grade lead guide RNAs.
"""

from dataclasses import dataclass, field
from typing import List, Dict
from geneweaver.baseline.cpu_aligner import matches_pam
from geneweaver.biology.ensembl_client import (
    DEFAULT_CACHE_DIR,
    EnsemblExonFeature,
    fetch_ensembl_gene,
)
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.presets import calculate_gc_content, estimate_melting_temp
from geneweaver.parser.bit_encoder import get_reverse_complement


@dataclass
class TargetGeneEntry:
    """Represents a clinically validated or Ensembl-fetched gene target."""
    gene_symbol: str
    disease_indication: str
    chromosome: str
    locus_start: int
    locus_end: int
    strand: str
    clinical_summary: str
    therapeutic_phase: str
    target_exon_sequence: str  # 100-600 bp target exon slice
    species: str = "homo_sapiens"
    ensembl_id: str = ""
    source: str = "Curated Clinical DB"
    exons: List[EnsemblExonFeature] = field(default_factory=list)


@dataclass
class DesignedGuideCandidate:
    """An sgRNA candidate extracted and scored directly from the target gene."""
    rank: int
    guide_seq: str
    pam: str
    strand: str
    position_in_exon: int
    on_target_score: float
    on_target_tier: str
    gc_pct: float
    melting_temp: float
    clinical_rationale: str


# Comprehensive Clinical Target Database for Instant Zero-Friction Search
GENE_DATABASE: Dict[str, TargetGeneEntry] = {
    "HBB": TargetGeneEntry(
        gene_symbol="HBB",
        disease_indication="Sickle Cell Disease & Beta-Thalassemia",
        chromosome="chr11",
        locus_start=5225464,
        locus_end=5227071,
        strand="+",
        clinical_summary="Hemoglobin subunit beta. Mutation (E6V) causes sickle hemoglobin polymerisation. Exon editing or BCL11A enhancer disruption reactivates fetal HbF.",
        therapeutic_phase="FDA Approved (Casgevy)",
        target_exon_sequence="ACATTTGCTTCTGACACAACTGTGTTCACTAGCAACCTCAAACAGACACCATGGTGCATCTGACTCCTGAGGAGAAGTCTGCCGTTACTGCCCTGTGGGGCAAGGTGAACGTGGATGAAGTTGGTGGTGAGGCCCTGGGCAGGTTGGTATCAAGGTTACAAGACAGGTTTAAGGAGACCAATAGAAACTGGGCATGTGGAGACAGAGAAGACTCTTGGGTTTCTGATAGGCA"
    ),
    "BCL11A": TargetGeneEntry(
        gene_symbol="BCL11A",
        disease_indication="Sickle Cell Disease & Beta-Thalassemia (Enhancer)",
        chromosome="chr2",
        locus_start=60451000,
        locus_end=60555000,
        strand="-",
        clinical_summary="B-cell lymphoma/leukemia 11A zinc-finger repressor. Disrupting the GATA1 binding motif derepresses gamma-globin expression to cure sickling.",
        therapeutic_phase="FDA Approved (Casgevy)",
        target_exon_sequence="CCACAGCTCAACAGTTGCTTTTATCACAGGGAGACTGGCAGGCATGTCTAGACTGGCTACTGTGCCTTCTTACTCAGACTCTACTATGATTCTCCTTTCTGTCTGGCTTTGCTTTCCTTCCCTTTCTTTCCCTCCTCTCTCTTTTCTTCTTCTTCATTTTTGCTCCTCTTTTTCATTCTTCCTTTTCCTTCTTTCTTTTCCCTTTCCTCCTTTTCCACTTCCTCCATTTC"
    ),
    "TTR": TargetGeneEntry(
        gene_symbol="TTR",
        disease_indication="Transthyretin (ATTR) Amyloidosis & Cardiomyopathy",
        chromosome="chr18",
        locus_start=31591765,
        locus_end=31599023,
        strand="+",
        clinical_summary="Transthyretin precursor. Misfolded TTR aggregates in heart and peripheral nerves. LNP-Cas9 hepatic knockdown arrests fatal amyloid progression.",
        therapeutic_phase="Phase 3 Clinical Trial (NTLA-2001)",
        target_exon_sequence="TGGGAGCCATTTGCCTCTGGGAAAACCAGTGAGTCTGGAGAGCTGCATGGGCTCACAACTGAGGAGGAAATTTTGTTTTCGCTGCAGAAATGGCTTCTCATCGTCTGCTCCTCCTCTGCCTTGCTGGACTGGTATTTGTGTCTGAGGCTGGCCCTACGGGCACCGGTGAATCCAAGTGTCCTCTGATGGTCAAAGTTCTAGATGCTGTCCGAGGCAGTCCTGCCATCAATGTGGCCGTGC"
    ),
    "HTT": TargetGeneEntry(
        gene_symbol="HTT",
        disease_indication="Huntington's Disease (Neurodegenerative Chorea)",
        chromosome="chr4",
        locus_start=3074681,
        locus_end=3243960,
        strand="+",
        clinical_summary="Huntingtin gene. Pathogenic CAG trinucleotide repeat expansion (>36 repeats) causes toxic protein aggregation in striatal and cortical neurons.",
        therapeutic_phase="Preclinical Discovery",
        target_exon_sequence="ATGGCGACCCTGGAAAAGCTGATGAAGGCCTTCGAGTCCCTCAAGTCCTTCCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAACAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAACAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAACAGCCGCCACCGCCGCCGCCGCCGCCGCCTCC"
    ),
    "EGFR": TargetGeneEntry(
        gene_symbol="EGFR",
        disease_indication="Non-Small Cell Lung Cancer & Glioblastoma",
        chromosome="chr7",
        locus_start=55019017,
        locus_end=55211628,
        strand="+",
        clinical_summary="Epidermal growth factor receptor tyrosine kinase. Activating mutations (L858R, Exon 19 deletions) drive unchecked oncogenic proliferation and metastasis.",
        therapeutic_phase="Clinical Investigation",
        target_exon_sequence="ATCACGCAGCTCATGCCCTTCGGCTGCCTCCTGGACTATGTCCGGGAACACAAAGACAATATTGGCTCCCAGTACCTGCTCAACTGGTGTGTGCAGATCGCAAAGGGCATGAACTACTTGGAGGACCGTCGCTTGGTGCACCGCGACCTGGCAGCCAGGAACGTACTGGTGAAAACACCGCAGCATGTCAAGATCACAGATTTTGGGCTGGCCAAACTGCTGGGTGCGGAAGAGAAAGAATACC"
    ),
    "BRCA1": TargetGeneEntry(
        gene_symbol="BRCA1",
        disease_indication="Hereditary Breast & Ovarian Cancer Syndrome",
        chromosome="chr17",
        locus_start=43044295,
        locus_end=43170245,
        strand="-",
        clinical_summary="Breast cancer type 1 DNA repair protein. Key tumor suppressor mediating double-strand break homologous recombination. Target for therapeutic gene editing.",
        therapeutic_phase="Preclinical Research",
        target_exon_sequence="TGTGCTTTTCAGCTTGACACAGGTTTGGAGTTAGTCAGAATTTTCTCAACCTTATTTGTTTTAGCTCTTTCTTTTTTGCCTTTTTTCTGTTGTTTTTCTTTTTTTCCTTTTCTTCTTCTTCCTTTTCCTTTTCTTGTTTTCTTTTTTTCCTTTTTCTTTTCCTTGTTTTCCTCTTTTTTTCTTTTTCTTTTCCTTGTTTTCTTTTTTCTCTTTTTCTTTTTCTTGTTTTCTTTTTTCT"
    ),
    "PCSK9": TargetGeneEntry(
        gene_symbol="PCSK9",
        disease_indication="Familial Hypercholesterolemia & Atherosclerosis",
        chromosome="chr1",
        locus_start=55039447,
        locus_end=55064852,
        strand="+",
        clinical_summary="Proprotein convertase subtilisin/kexin type 9. Directs LDL receptors to lysosomal destruction. Cas9 hepatic knockout permanently lowers serum LDL cholesterol.",
        therapeutic_phase="Phase 1b Clinical Trial (VERVE-101)",
        target_exon_sequence="ATGGGCACCGTCAGCTCCAGGCGGTCCTGGTGGCCGCTGCCACTGCTGCTGCTGCTGCTGCTGCTCCTGGGTCCCGCGGGCGCCCGTGCGCAGGAGGACGAGGACGGCGACTACGAGGAGCTGGTGCTAGCCTTGCGTTCCGAGGAGGACGGCCTGGCCGAAGCACCCGAGCACGGAACCACAGCCACCTTCCACCGCTGCGCCAAGGATCCGTGGCGGTTGCCTGGCACCTACGTGGTGGTGC"
    ),
    "CFTR": TargetGeneEntry(
        gene_symbol="CFTR",
        disease_indication="Cystic Fibrosis (Airway & Pancreatic Disease)",
        chromosome="chr7",
        locus_start=117465784,
        locus_end=117715971,
        strand="+",
        clinical_summary="Cystic fibrosis transmembrane conductance regulator. Deletion of phenylalanine 508 (DeltaF508) disrupts epithelial chloride transport, causing mucus obstruction.",
        therapeutic_phase="Preclinical Gene Correction",
        target_exon_sequence="TATCGCAGCTATCTGTTCTTGTACTACGTTTTCAGAAATTAGTCTTTTTCAATCTTGTTTTCAGGTTACTTTTGAATACTATCATCTTTGTTCTTTTTTCTTTTGGGTTAATATCACCATGAAGGCCTTTCTTCAGAGTGCAAGTTTGTTGGATGGTTTCTTTTATGATGCTTTTCTTGTTTTGTTTGTTTCTCTCTTTTTCAGGGTTTGGTGTGCATATTTTCTTGTGGCTTCCTTTAGTTTG"
    ),
    "TP53": TargetGeneEntry(
        gene_symbol="TP53",
        disease_indication="Li-Fraumeni Syndrome & Pan-Cancer Tumor Suppressor",
        chromosome="chr17",
        locus_start=7668402,
        locus_end=7687550,
        strand="-",
        clinical_summary="Cellular tumor suppressor p53. Known as the 'Guardian of the Genome', controlling cell cycle arrest, DNA repair, and apoptotic senescence.",
        therapeutic_phase="Diagnostic Benchmark Target",
        target_exon_sequence="ATGGAGGAGCCGCAGTCAGATCCTAGCGTCGAGCCCCCTCTGAGTCAGGAAACATTTTCAGACCTATGGAAACTACTTCCTGAAAACAACGTTCTGTCCCCCTTGCCGTCCCAAGCAATGGATGATTTGATGCTGTCCCCGGACGATATTGAACAATGGTTCACTGAAGACCCAGGTCCAGATGAAGCTCCCAGAATGCCAGAGGCTGCTCCCCCCGTGGCCCCTGCACCAGCAGCTCCTACAC"
    ),
    "PDCD1": TargetGeneEntry(
        gene_symbol="PDCD1",
        disease_indication="CAR-T Cell Cancer Immunotherapy (Immune Checkpoint)",
        chromosome="chr2",
        locus_start=241849881,
        locus_end=241858908,
        strand="+",
        clinical_summary="Programmed cell death protein 1 (PD-1). Ex-vivo CRISPR disruption in patient autologous T-cells creates exhausted-resistant CAR-T cells to destroy solid tumors.",
        therapeutic_phase="Phase 1/2 Clinical Trials",
        target_exon_sequence="ATGCAGATCCCACAGGCGCCCTGGCCAGTCGTCTGGGCGGTGCTACAACTGGGCTGGCGGCCAGGATGGTTCTTAGACTCCCCAGACAGGCCCTGGAACCCCCCCACCTTCTCCCCAGCCCTGCTCGTGGTGACCGAAGGGGACAACGCCACCTTCACCTGCAGCTTCTCCAACACATCGGAGAGCTTCGTGCTAAACTGGTACCGCATGAGCCCCAGCAACCAGACGGACAAGCTGGCCGCCTT"
    ),
    "DMD": TargetGeneEntry(
        gene_symbol="DMD",
        disease_indication="Duchenne Muscular Dystrophy (DMD Exon 51)",
        chromosome="chrX",
        locus_start=31097677,
        locus_end=33339441,
        strand="-",
        clinical_summary="Dystrophin structural protein. Nonsense or frameshift mutations cause fatal progressive muscle wasting. Exon 51 skipping/reframing restores muscle sarcolemma.",
        therapeutic_phase="Clinical Phase 1/2",
        target_exon_sequence="TTTTTTTTTTTAAATAGATACCACACATAAATGTTTTTTAAAAGCATTTTTAAATTTTTTTTTTTTAGGTTCTTTCTACAGCTTTGAAATGTTACTGCTTGGTGAATGAAAAGAGAAAAGAGGTATTTTGGCCTTTGTTATACTTTTCTCTTCTCTTTCTTTCTTTTTTTCATTTCAGGGTAGGAAAGCCACATAGATTTTCTTTTACTTTAAGTTTTTCAGAGATCTTTTATCTTTCTTTCA"
    ),
    "PTEN": TargetGeneEntry(
        gene_symbol="PTEN",
        disease_indication="Cowden Syndrome & Solid Tumor Suppressor Loss",
        chromosome="chr10",
        locus_start=87863113,
        locus_end=87971930,
        strand="+",
        clinical_summary="Phosphatase and tensin homolog tumor suppressor regulating PI3K/AKT survival signaling. Frequent diagnostic and base-editing benchmark locus.",
        therapeutic_phase="Diagnostic Benchmark Target",
        target_exon_sequence="ATGACAGCCATCATCAAAGAGATCGTTAGCAGAAACAAAAGGAGATATCAAGAGGATGGATTCGACTTAGACTTGACCTATATTTATCCAAACATTATTGCTATGGGATTTCCTGCAGAAAGACTTGAAGGCGTATACAGGAACAATATTGATGATGTAGTAAGGTTTTTGGATTCAAAGCATAAAAACCATTACAAGATATACAATCTTTGTGCTGAAAGACATTATGACACCGCCAAATTT"
    ),
    "SOD1": TargetGeneEntry(
        gene_symbol="SOD1",
        disease_indication="Amyotrophic Lateral Sclerosis (ALS - Familial SOD1)",
        chromosome="chr21",
        locus_start=31659622,
        locus_end=31668931,
        strand="+",
        clinical_summary="Superoxide dismutase 1. Gain-of-function misfolding mutations (A4V, G93A) cause progressive motor neuron degeneration. AAV9-SaCas9 knockdown slows ALS progression.",
        therapeutic_phase="Preclinical / Phase 1",
        target_exon_sequence="ATGGCGACGAAGGCCGTGTGCGTGCTGAAGGGCGACGGCCCAGTGCAGGGCATCATCAATTTCGAGCAGAAGGAAAGTAATGGACCAGTGAAGGTGTGGGGAAGCATTAAAGGACTGACTGAAGGCCTGCATGGATTCCATGTTCATGAGTTTGGAGATAATACAGCAGGCTGTACCAGTGCAGGTCCACACTTCAATCCTCTATCCAGAAAACACGGTGGGCCAAAGGATGAAGAGAGGCATG"
    ),
    "CCR5": TargetGeneEntry(
        gene_symbol="CCR5",
        disease_indication="HIV-1 Resistance (CCR5-Delta32 Mimetic Knockout)",
        chromosome="chr3",
        locus_start=46370142,
        locus_end=46376206,
        strand="+",
        clinical_summary="C-C chemokine receptor type 5. Essential co-receptor for R5-tropic HIV-1 entry into CD4+ T-cells and HSCs. Knockout confers functional resistance.",
        therapeutic_phase="Phase 1/2 Ex-Vivo HSC",
        target_exon_sequence="ATGGATTATCAAGTGTCAAGTCCAATCTATGACATCAATTATTATACATCGGAGCCCTGCCAAAAAATCAATGTGAAGCAAATCGCAGCCCGCCTCCTGCCTCCGCTCTACTCACTGGTGTTCATCTTTGGTTTTGTGGGCAACATGCTGGTCATCCTCATCCTGATAAACTGCAAAAGGCTGAAGAGCATGACTGACATCTACCTGCTCAACCTGGCCATCTCTGACCTGTTTTTCCTTCT"
    ),
    "KRAS": TargetGeneEntry(
        gene_symbol="KRAS",
        disease_indication="Pancreatic & Colorectal Carcinoma (KRAS G12D/G12V)",
        chromosome="chr12",
        locus_start=25205246,
        locus_end=25250936,
        strand="-",
        clinical_summary="KRAS GTPase proto-oncogene. Codon 12/13 hotspot missense mutations lock KRAS in active GTP-bound signaling across pancreatic and lung adenocarcinomas.",
        therapeutic_phase="Preclinical Precision Oncology",
        target_exon_sequence="ATGACTGAATATAAACTTGTGGTAGTTGGAGCTGGTGGCGTAGGCAAGAGTGCCTTGACGATACAGCTAATTCAGAATCATTTTGTGGACGAATATGATCCAACAATAGAGGATTCCTACAGGAAGCAAGTAGTAATTGATGGAGAAACCTGTCTCTTGGATATTCTCGACACAGCAGGTCAAGAGGAGTACAGTGCAATGAGGGACCAGTACATGAGGACTGGGGAGGGCTTTCTTTGTGTATTT"
    ),
    "TRAC": TargetGeneEntry(
        gene_symbol="TRAC",
        disease_indication="Allogeneic CAR-T Cell Therapy (TCR Alpha Constant)",
        chromosome="chr14",
        locus_start=22547506,
        locus_end=22552132,
        strand="+",
        clinical_summary="T-cell receptor alpha constant chain. Knocking out TRAC prevents Graft-versus-Host Disease (GvHD) and allows targeted CAR knock-in into the endogenous locus.",
        therapeutic_phase="Phase 2/3 Clinical CAR-T",
        target_exon_sequence="ATATCCAGAACCCTGACCCTGCCGTGTACCAGCTGAGAGACTCTAAATCCAGTGACAAGTCTGTCTGCCTATTCACCGATTTTGATTCTCAAACAAATGTGTCACAAAGTAAGGATTCTGATGTGTATATCACAGACAAAACTGTGCTAGACATGAGGTCTATGGACTTCAAGAGCAACAGTGCTGTGGCCTGGAGCAACAAATCTGACTTTGCATGTGCAAACGCCTTCAACAACAGCATTATT"
    ),
    "B2M": TargetGeneEntry(
        gene_symbol="B2M",
        disease_indication="Universal Allogeneic Cell Therapy (MHC Class I Knockout)",
        chromosome="chr15",
        locus_start=44711477,
        locus_end=44718877,
        strand="+",
        clinical_summary="Beta-2 microglobulin subunit of MHC Class I. Disrupting B2M prevents host CD8+ T-cell rejection of allogeneic CAR-T or iPSC-derived therapeutic cells.",
        therapeutic_phase="Phase 1/2 Clinical CAR-T",
        target_exon_sequence="ATGTCTCGCTCCGTGGCCTTAGCTGTGCTCGCGCTACTCTCTCTTTCTGGCCTGGAGGCTATCCAGCGTACTCCAAAGATTCAGGTTTACTCACGTCATCCAGCAGAGAATGGAAAGTCAAATTTCCTGAATTGCTATGTGTCTGGGTTTCATCCATCCGACATTGAAGTTGACTTACTGAAGAATGGAGAGAGAATTGAAAAAGTGGAGCATTCAGACTTGTCTTTCAGCAAGGACTGGTCTT"
    ),
}


def search_genes_and_diseases(query: str) -> List[TargetGeneEntry]:
    """
    Searches the clinical knowledgebase by gene symbol, disease name, or keyword.
    """
    q = query.lower().strip()
    if not q:
        return list(GENE_DATABASE.values())

    matches = []
    for symbol, entry in GENE_DATABASE.items():
        if (q in symbol.lower() or 
            q in entry.disease_indication.lower() or 
            q in entry.clinical_summary.lower() or
            q in entry.chromosome.lower()):
            matches.append(entry)

    return matches


def search_genes_with_ensembl(
    query: str,
    species: str = "homo_sapiens",
    allow_live_ensembl: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> List[TargetGeneEntry]:
    """
    Searches curated clinical targets and optionally queries the Ensembl REST API
    (with disk caching & offline fallback) for any real gene symbol across supported species.
    """
    q_clean = query.strip()
    if not q_clean:
        return list(GENE_DATABASE.values())

    matches = search_genes_and_diseases(q_clean) if species == "homo_sapiens" else []

    # Query Ensembl REST if requested and either no local exact symbol match exists or non-human species
    exact_local = any(m.gene_symbol.upper() == q_clean.upper() for m in matches)
    if allow_live_ensembl and (not exact_local or species != "homo_sapiens"):
        ens_res = fetch_ensembl_gene(q_clean, species=species, cache_dir=cache_dir)
        if ens_res is not None:
            ens_entry = TargetGeneEntry(
                gene_symbol=ens_res.gene_symbol,
                disease_indication=ens_res.description or f"{ens_res.gene_symbol} ({ens_res.species})",
                chromosome=ens_res.chromosome,
                locus_start=ens_res.locus_start,
                locus_end=ens_res.locus_end,
                strand=ens_res.strand,
                clinical_summary=f"{ens_res.description} [Ensembl ID: {ens_res.ensembl_id}, {len(ens_res.exons)} canonical exons]",
                therapeutic_phase=f"{ens_res.source} ({ens_res.species})",
                target_exon_sequence=ens_res.exon_sequence,
                species=ens_res.species,
                ensembl_id=ens_res.ensembl_id,
                source=ens_res.source,
                exons=ens_res.exons,
            )
            matches = [ens_entry] + [m for m in matches if m.gene_symbol.upper() != ens_entry.gene_symbol.upper()]

    return matches


def extract_and_design_sgrnas_for_gene(
    entry: TargetGeneEntry,
    target_pam: str = "NGG",
    max_candidates: int = 5,
    pam_orientation: str = "3_PRIME",
    guide_length: int = 20,
    nuclease_id: str = "sp_cas9",
) -> List[DesignedGuideCandidate]:
    """
    Scans BOTH (+) and (-) strands of the target gene's coding exon sequence for PAM motifs,
    extracts candidate guide RNAs, evaluates Doench '16 on-target efficiency,
    and returns top-ranked clinical candidates.
    """
    seq_fwd = entry.target_exon_sequence.upper()
    seq_rev = get_reverse_complement(seq_fwd)
    pam_u = target_pam.upper().strip()
    p_len = len(pam_u)
    w_len = guide_length + p_len
    is_5prime = (pam_orientation.upper() == "5_PRIME")

    candidates: List[DesignedGuideCandidate] = []

    for strand_label, seq in [("+", seq_fwd), ("-", seq_rev)]:
        for i in range(len(seq) - w_len + 1):
            window = seq[i:i + w_len]
            if is_5prime:
                pam = window[:p_len]
                guide_seq = window[p_len:]
            else:
                guide_seq = window[:guide_length]
                pam = window[guide_length:]

            if not matches_pam(pam, pam_u):
                continue

            if len(guide_seq) == guide_length and "N" not in guide_seq:
                eval_res = evaluate_on_target_efficiency(guide_seq, pam, nuclease_id=nuclease_id)
                gc = calculate_gc_content(guide_seq)
                tm = estimate_melting_temp(guide_seq)

                if "TTTT" not in guide_seq and 30.0 <= gc <= 75.0:
                    pos_in_exon = (i + 1) if strand_label == "+" else max(1, len(seq_fwd) - (i + w_len) + 1)
                    strand_desc = "Forward (+)" if strand_label == "+" else "Antisense (-)"
                    rationale = (
                        f"{strand_desc} strand exon cut at nt {pos_in_exon}. "
                        f"GC balance ({gc}%) with {eval_res.tier.lower()} predicted cutting efficacy."
                    )
                    candidates.append(DesignedGuideCandidate(
                        rank=0,
                        guide_seq=guide_seq,
                        pam=pam,
                        strand=strand_label,
                        position_in_exon=pos_in_exon,
                        on_target_score=eval_res.score,
                        on_target_tier=eval_res.tier,
                        gc_pct=gc,
                        melting_temp=tm,
                        clinical_rationale=rationale,
                    ))

    candidates.sort(key=lambda c: c.on_target_score, reverse=True)

    unique_candidates: List[DesignedGuideCandidate] = []
    seen = set()
    for c in candidates:
        if c.guide_seq not in seen:
            seen.add(c.guide_seq)
            unique_candidates.append(c)
            if len(unique_candidates) >= max_candidates:
                break

    for idx, c in enumerate(unique_candidates):
        c.rank = idx + 1

    return unique_candidates
