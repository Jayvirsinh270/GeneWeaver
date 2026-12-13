"""
GeneWeaver Production REST API Microservice.
High-throughput bioinformatic endpoints for CRISPR alignment, Doench '16 on-target efficiency,
base editing (CBE/ABE) deamination windows, pegRNA prime editing, and in-vivo delivery kinetics.
Includes auto-generated Swagger UI (/docs) and OpenAPI specification.
"""

import base64
import os
import time
from typing import Annotated, List, Optional
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from geneweaver import __version__
from geneweaver.parser.validator import validate_and_clean_guide, validate_and_clean_pam
from geneweaver.exceptions import InvalidGuideError, InvalidPamError
from geneweaver.cuda.router import EngineRouter
from geneweaver.biology.cfd import score_hit_cfd
from geneweaver.biology.batch_screener import screen_guides_batch
from geneweaver.biology.cloning_designer import (
    calculate_rnp_formulation,
    design_cloning_oligos,
    get_supported_cloning_vectors,
)
from geneweaver.biology.multiplex import (
    MultiplexTargetInput,
    analyze_multiplex_panel,
    get_multiplex_clinical_cocktails,
)
from geneweaver.biology.guide_tiler import tile_sequence_sgrnas
from geneweaver.biology.hdr_designer import (
    design_hdr_donor,
    get_clinical_hdr_benchmarks,
)
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.annotator import annotate_genomic_locus
from geneweaver.biology.primer import design_validation_primers
from geneweaver.biology.indel_predictor import (
    predict_repair_outcomes,
    resolve_locus_repair_context,
)
from geneweaver.biology.fastq_analyzer import (
    parse_fastq_records,
    analyze_amplicon_reads,
)
from geneweaver.biology.delivery_sim import (
    simulate_in_vivo_delivery,
    CELL_TYPE_PROFILES,
    DELIVERY_MODALITIES
)
from geneweaver.biology.nucleases import (
    get_supported_nucleases,
)
from geneweaver.biology.base_editor import (
    get_supported_base_editors,
    recommend_best_base_editor,
    simulate_base_editing,
    design_pegrna,
)
from geneweaver.biology.dual_guide import (
    simulate_dual_guide_excision,
    design_excision_junction_primers,
    CLINICAL_EXCISION_PRESETS
)
from geneweaver.biology.variant_analyzer import (
    GenomicVariant,
    audit_patient_variants,
    compute_allele_specific_window,
    design_allele_specific_guides_for_variant,
    get_allele_specific_snp_windows,
    get_clinvar_benchmark_variants,
    parse_vcf_lines,
)
from geneweaver.biology.rna_folding import predict_sgrna_folding
from geneweaver.biology.epigenetic import (
    EFFECTOR_PROFILES,
    simulate_epigenetic_modulation,
    generate_promoter_window_profile,
    get_clinical_epigenetic_presets
)
from geneweaver.biology.gene_search import (
    search_genes_and_diseases,
    search_genes_with_ensembl,
    extract_and_design_sgrnas_for_gene,
)
from geneweaver.biology import ensembl_client

app = FastAPI(
    title="GeneWeaver REST API",
    description=(
        "Production-grade RESTful API for GPU/CPU-accelerated CRISPR target alignment, "
        "MIT Hsu-Zhang & Broad CFD off-target scoring, Doench '16 on-target efficiency, "
        "Base Editing (CBE/ABE) bystander quantification, Prime Editing pegRNA architecture, "
        "and Preclinical In-Vivo Delivery kinetics."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Restrict browser access unless explicitly deployed with additional origins.
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "GENEWEAVER_ALLOWED_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------- PYDANTIC SCHEMAS -----------------

class AlignRequest(BaseModel):
    guide_sequence: str = Field(..., description="CRISPR guide spacer (20-23 nt)", examples=["GAGTCCGAGCAGAAGAAGAA"])
    pam_motif: str = Field("NGG", description="PAM pattern", examples=["NGG"])
    target_dna_sequence: str = Field(..., description="Target genomic DNA sequence string to scan", examples=["GAGTCCGAGCAGAAGAAGAATGG"])
    chromosome_name: str = Field("chr1", description="Chromosome identifier", examples=["chr1"])
    max_mismatches: int = Field(4, ge=0, le=6, description="Max tolerated Hamming distance")
    nuclease_id: str = Field("sp_cas9", description="Endonuclease system: sp_cas9, sp_cas9_hf1, hifi_cas9, spry_cas9, cas12a_cpf1, sa_cas9, cas_mini")
    min_score_cutoff: float = Field(0.01, ge=0.0, le=1.0, description="Minimum cutting probability threshold")
    scan_reverse_strand: bool = Field(True, description="Scan both (+) sense and (-) antisense strands")
    include_bulges: bool = Field(False, description="Include 1-nt DNA and RNA bulge alignments")


class OnTargetRequest(BaseModel):
    guide_sequence: str = Field(..., description="Guide spacer sequence", examples=["GAGTCCGAGCAGAAGAAGAA"])
    pam_motif: str = Field("NGG", description="PAM motif", examples=["NGG"])
    nuclease_id: str = Field("sp_cas9", description="Endonuclease system ID")


class BaseEditRequest(BaseModel):
    protospacer_sequence: str = Field(..., description="20-nt guide spacer sequence", examples=["GAGTCCGAGCAGAAGAAGAA"])
    target_position: int = Field(..., ge=1, le=20, description="1-indexed target base position to deaminate", examples=[5])
    editor_id: str = Field("be4max", description="Base editor system: be4max, ancbe4max, ye1_be4max, abe8e, abe8e_v106w, abe7_10")
    reading_frame_offset: Optional[int] = Field(None, ge=0, le=2, description="Optional coding reading frame offset (0, 1, or 2)")


class BaseEditRecommendRequest(BaseModel):
    protospacer_sequence: str = Field(..., description="20-nt guide spacer sequence", examples=["GAGTCTTTGAGAAGAAGAAG"])
    target_position: int = Field(..., ge=1, le=20, description="1-indexed target base position to deaminate", examples=[5])
    reading_frame_offset: Optional[int] = Field(None, ge=0, le=2, description="Optional coding reading frame offset (0, 1, or 2)")


class PrimeEditRequest(BaseModel):
    target_guide: str = Field(..., description="20-nt guide spacer", examples=["GAGTCCGAGCAGAAGAAGAA"])
    edit_type: str = Field("SUBSTITUTION", description="Mutation type: SUBSTITUTION, INSERTION, DELETION")
    edit_offset_from_nick: int = Field(4, description="Distance (bp) from Cas9 nick position (nt 17-18)")
    desired_sequence: str = Field(..., description="Sequence to synthesize into target locus", examples=["T"])
    flanking_downstream_dna: Optional[str] = Field(
        "GACGTACTGACGTACGTACTGGATCGATCGACTAGCTAGCATGCCATGGCTAGCTAGCATCGATCGTAGCATCGATCGACTAGCTAG",
        description="Downstream reference DNA for homology arm and PE3 nicking sgRNA search",
    )
    pbs_length: int = Field(13, ge=9, le=17, description="Primer Binding Site length (nt)")
    pe_system: str = Field("PE2", description="Prime editing strategy: PE2, PE3, PE3b, PE4max, PE5max")
    epeg_motif: str = Field("NONE", description="3' epegRNA stabilization pseudoknot: NONE, EVOPREQ1, TMPKNOT")


class CloningOligoRequest(BaseModel):
    guide_sequence: str = Field(..., description="CRISPR guide spacer matching active nuclease length", examples=["GAGTCCGAGCAGAAGAAGAA"])
    vector_id: str = Field("lenticrisprv2_bsmbi", description="Target cloning vector or T7 IVT template ID")
    nuclease_id: str = Field("sp_cas9", description="Endonuclease system ID")
    enforce_u6_g: bool = Field(True, description="Prepend 5'-G (with 3'-C antisense) when U6 spacer does not start with G")
    rnp_reactions: int = Field(1, ge=1, le=384, description="Number of RNP reactions for stoichiometry recipe")
    cas_stock_um: float = Field(20.0, gt=0.0, description="Purified Cas protein stock concentration (uM)")
    sgrna_stock_um: float = Field(100.0, gt=0.0, description="Synthetic sgRNA stock concentration (uM)")


class PrimerRequest(BaseModel):
    chromosome: str = Field("chr1", examples=["chr1"])
    cut_position: int = Field(..., examples=[1054200])
    locus_sequence: str = Field(..., description="Target locus sequence", examples=["GAGTCCGAGCAGAAGAAGAATGG"])
    flanking_upstream: Optional[str] = Field("", description="Optional real upstream flanking DNA (>=30 bp)")
    flanking_downstream: Optional[str] = Field("", description="Optional real downstream flanking DNA (>=30 bp)")


class BatchScreenRequest(BaseModel):
    guides: List[str] = Field(..., min_length=1, description="List of candidate guide spacers to rank")
    target_dna_sequence: str = Field(..., description="Target genomic DNA sequence string to screen against")
    pam_motif: Optional[str] = Field(None, description="Optional PAM motif (defaults to nuclease canonical PAM)")
    chromosome_name: str = Field("chr1", description="Chromosome identifier")
    max_mismatches: int = Field(4, ge=0, le=6)
    min_score_cutoff: float = Field(0.01, ge=0.0, le=1.0)
    nuclease_id: str = Field("sp_cas9", description="Endonuclease system ID")
    scan_reverse_strand: bool = Field(True)
    include_bulges: bool = Field(False)


class DeliverySimRequest(BaseModel):
    cell_type: str = Field(list(CELL_TYPE_PROFILES.keys())[0], description="Target patient cell/organ system")
    delivery_modality: str = Field(list(DELIVERY_MODALITIES.keys())[0], description="Delivery vector: LNP, AAV, Electroporation, VLP")
    on_target_score: float = Field(80.0, ge=0.0, le=100.0)
    high_risk_off_targets: int = Field(0, ge=0)


class DualGuideExcisionRequest(BaseModel):
    guide_a_sequence: str = Field(..., description="5' upstream guide spacer (20 nt)", examples=["GGTTAATCCTTCAGCACATC"])
    guide_b_sequence: str = Field(..., description="3' downstream guide spacer (20 nt)", examples=["AGTTTTAATTTCATTCATTT"])
    cut_pos_a: int = Field(..., description="Chromosomal cut position A", examples=[1000])
    cut_pos_b: int = Field(..., description="Chromosomal cut position B", examples=[1580])
    is_nickase_mode: bool = Field(False, description="Whether to use paired Cas9 D10A nickases")
    strand_a: str = Field("(+)", description="Strand of guide A: (+) or (-)")
    strand_b: str = Field("(-)", description="Strand of guide B: (+) or (-)")
    pam_a: str = Field("NGG", description="PAM motif for guide A")
    pam_b: str = Field("NGG", description="PAM motif for guide B")


class ExcisionPrimerRequest(BaseModel):
    chromosome: str = Field("chrX", examples=["chrX"])
    cut_pos_a: int = Field(..., examples=[1000])
    cut_pos_b: int = Field(..., examples=[1580])
    upstream_flank_dna: Optional[str] = Field("GACGTACTGACGTACGTACTGACGTACTGACGTACGTACT")
    downstream_flank_dna: Optional[str] = Field("TGCATGCACTGCATGCACTGTGCATGCACTGCATGCACTG")


class VariantAuditItem(BaseModel):
    chrom: str = Field("chr11", examples=["chr11"])
    pos: int = Field(..., examples=[5227002])
    ref: str = Field(..., examples=["A"])
    alt: str = Field(..., examples=["T"])
    variant_id: str = Field(".", examples=["rs334"])
    gene_symbol: str = Field("", examples=["HBB"])
    clinical_significance: str = Field("Pathogenic", examples=["Pathogenic"])
    heterozygous: bool = Field(True)


class VariantAuditRequest(BaseModel):
    guide_sequence: str = Field(..., description="Target guide spacer matching nuclease length", examples=["CTAACAGGCAGACTTCTCCA"])
    pam_motif: str = Field("AGG", description="PAM motif", examples=["AGG"])
    variants: List[VariantAuditItem] = Field(..., description="List of patient genomic variants")
    patient_id: str = Field("PATIENT-001", examples=["PATIENT-001"])
    target_locus_start: int = Field(5226982, description="Target locus 1-indexed start position")
    nuclease_id: str = Field("sp_cas9", description="Endonuclease system ID")


class VcfParseRequest(BaseModel):
    vcf_text: str = Field(..., description="VCF v4.2 formatted text with tab or space-delimited columns")


class AlleleSelectivityRequest(BaseModel):
    wildtype_seq: str = Field(..., examples=["GTCCTGCAGGCTCCACGGGT"])
    mutant_seq: str = Field(..., examples=["GTCCTGCAGGTTCCACGGGT"])
    snp_pos_in_window: int = Field(15, ge=1, le=24, examples=[15])
    pam_motif: str = Field("NGG", examples=["NGG"])
    nuclease_id: str = Field("sp_cas9", description="Endonuclease system ID")


class AlleleGuideDesignRequest(BaseModel):
    reference_dna_window: str = Field(..., min_length=28, description="Wildtype flanking DNA window spanning the SNP")
    snp_index: int = Field(..., ge=0, description="0-based index of the SNP within reference_dna_window")
    ref_base: str = Field(..., min_length=1, max_length=1, description="Wildtype reference base (A/C/G/T)")
    alt_base: str = Field(..., min_length=1, max_length=1, description="Patient mutant allele base (A/C/G/T)")
    variant_label: str = Field("Pathogenic SNV", description="Clinical variant identifier or label")
    nuclease_ids: Optional[List[str]] = Field(None, description="Optional list of nuclease IDs to screen")
    max_candidates: int = Field(12, ge=1, le=50)


class RNAFoldRequest(BaseModel):
    guide_sequence: str = Field(..., min_length=15, max_length=32, description="CRISPR guide spacer DNA sequence", examples=["GAGTCCGAGCAGAAGAAGAA"])
    nuclease_id: str = Field("sp_cas9", description="Endonuclease scaffold system ID")
    suggest_rescues: bool = Field(True, description="Suggest 5'-distal mutations to break deleterious hairpins")


class EpigeneticModulationRequest(BaseModel):
    gene_symbol: str = Field("HBG1", description="Target gene symbol", examples=["HBG1"])
    guide_sequence: str = Field(..., description="Target guide spacer (20 nt)", examples=["GGTCAACTTTCCTCTCACAC"])
    distance_to_tss_bp: int = Field(..., description="Distance in bp from TSS (negative = upstream promoter, positive = downstream)", examples=[-115])
    effector_key: str = Field("dcas9_vpr", description="Effector fusion key: dcas9_vpr, dcas9_suntag, dcas9_sam, dcas9_krab, dcas9_krab_mecp2")
    guide_efficiency_score: float = Field(85.0, ge=0.0, le=100.0, description="Predicted on-target binding efficiency score")


class IndelPredictRequest(BaseModel):
    target_context_dna: Optional[str] = Field(
        None,
        description="Double-stranded target locus sequence spanning the cut site (>= 12 bp). Optional if guide_sequence is provided.",
        examples=["CTGACTGTACGACTGATCGAGTCCGAGCAGAAGAAGAAGGGATCGTAGCTAGCTA"],
    )
    guide_sequence: Optional[str] = Field(
        None,
        description="Optional sgRNA spacer used to synthesize locus context when target_context_dna is omitted.",
        examples=["GAGTCCGAGCAGAAGAAGAA"],
    )
    pam_motif: str = Field("NGG", description="PAM motif associated with guide_sequence")
    cut_index: Optional[int] = Field(None, ge=4, description="0-based cleavage offset inside target_context_dna")
    cut_geometry: str = Field("BLUNT", description="'BLUNT' (Cas9) or 'STAGGERED_5NT_OVERHANG' (Cas12a / CasMINI)")
    top_k: int = Field(15, ge=1, le=50, description="Maximum number of top predicted repair alleles to return")


class FastqAnalyzeRequest(BaseModel):
    reference_amplicon: str = Field(..., description="Wild-type reference amplicon DNA (5'->3', >= 24 nt)")
    cut_position_in_ref: Optional[int] = Field(None, ge=8, description="0-based cleavage site inside reference_amplicon")
    fastq_text: Optional[str] = Field(None, description="Plain-text FASTQ, FASTA, or newline-delimited sequencing reads")
    fastq_gzip_base64: Optional[str] = Field(None, description="Optional Base64-encoded .fastq.gz binary payload")
    hdr_donor_seq: str = Field("", description="Optional HDR knock-in donor or expected modified amplicon sequence")
    min_avg_phred: float = Field(20.0, ge=0.0, le=45.0, description="Minimum mean Phred+33 read quality threshold")
    quant_window_bp: int = Field(18, ge=6, le=40, description="Quantification window radius around the cut site (bp)")
    cut_geometry: str = Field("BLUNT", description="Cut geometry for paired Predicted-vs-Observed correlation")


class MultiplexTargetItem(BaseModel):
    label: str = Field(..., description="Target locus label (e.g., TRAC, B2M, PDCD1)")
    guide_seq: str = Field(..., description="Guide spacer sequence matching nuclease length")
    chromosome: str = Field("chr1", examples=["chr14"])
    cut_pos: int = Field(1_000_000, ge=0)
    pam_motif: str = Field("NGG", examples=["NGG"])


class MultiplexAnalyzeRequest(BaseModel):
    targets: List[MultiplexTargetItem] = Field(..., min_length=2, max_length=10)
    nuclease_id: str = Field("sp_cas9", description="Nuclease system ID")
    is_dsb_nuclease: bool = Field(True, description="True for DSB Cas9/Cas12a; False for Base/Prime/Nickase mode")


class GuideTileRequest(BaseModel):
    target_dna_sequence: str = Field(..., min_length=24, description="Gene or exon DNA sequence (>= 24 nt)")
    target_name: str = Field("Target Locus", description="Display label for the tiled target")
    nuclease_id: str = Field("sp_cas9", description="Endonuclease system ID")
    pam_motif: Optional[str] = Field(None, description="Optional PAM motif override")
    max_candidates: int = Field(25, ge=1, le=100)
    require_cloning_clean: bool = Field(False, description="Filter out guides containing BsmBI/BsaI/TTTT sites")
    check_local_specificity: bool = Field(True, description="Scan target sequence for local 1-3 mismatch paralog hits")


class HDRDesignRequest(BaseModel):
    target_context_dna: str = Field(..., min_length=40, description="Genomic DNA centered around DSB (>= 40 nt)")
    cut_index: int = Field(..., ge=10, description="0-based cleavage coordinate inside target_context_dna")
    edit_type: str = Field("SUBSTITUTION", description="SUBSTITUTION, INSERTION, or DELETION")
    desired_sequence: str = Field("A", description="Replacement or inserted DNA sequence")
    edit_offset_from_cut: int = Field(0, ge=-25, le=25, description="Offset from DSB cut_index in bp")
    delete_length: int = Field(1, ge=1, le=50, description="Number of bases deleted for DELETION edits")
    donor_format: str = Field("ASYMMETRIC_SSODN", description="ASYMMETRIC_SSODN, SYMMETRIC_SSODN, or DSDNA_CASSETTE")
    pam_motif: str = Field("NGG", description="Target PAM motif")
    pam_orientation: str = Field("3_PRIME", description="3_PRIME or 5_PRIME")
    silent_pam_block: bool = Field(True, description="Attempt synonymous silent PAM-blocking mutation")
    reading_frame_offset: Optional[int] = Field(0, ge=0, le=2, description="0/1/2 coding frame or null for non-coding")


# ----------------- API ENDPOINTS -----------------

@app.get("/", summary="Root Health & Metadata")
def root():
    return {
        "engine": "GeneWeaver CRISPR Discovery & Precision Editing Engine",
        "version": __version__,
        "status": "ONLINE",
        "research_disclaimer": (
            "Research and software evaluation only; outputs are not validated for clinical use."
        ),
        "documentation_url": "/docs",
        "capabilities": [
            "dual_mode_alignment",
            "batch_multi_guide_screening",
            "doench16_on_target_efficiency",
            "hsu_zhang_and_cfd_scoring",
            "universal_multi_nuclease (SpCas9, SpCas9-HF1, HiFi, SpRY, Cas12a, SaCas9, CasMINI)",
            "base_editing_cbe_abe_bystander_simulation",
            "prime_editing_pegrna_architecture",
            "in_vivo_delivery_and_chromatin_simulation",
            "pcr_validation_primer_synthesis_with_qc",
            "nhej_mmej_indel_outcome_prediction",
            "wet_lab_amplicon_fastq_validation",
            "hdr_knockin_donor_and_silent_pam_shield",
            "clinical_gene_disease_search"
        ]
    }


@app.get("/health", summary="Lightweight Service Health Check")
def health():
    return {
        "status": "healthy",
        "version": __version__,
    }


@app.post("/api/v1/align", summary="Execute Alignment & Off-Target Cleavage Scoring")
def align_target(req: AlignRequest):
    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(req.nuclease_id, nuc_dict["sp_cas9"])

    try:
        clean_g = validate_and_clean_guide(req.guide_sequence, expected_length=nuc.guide_length_nt)
        clean_pam = validate_and_clean_pam(req.pam_motif)
    except (InvalidGuideError, InvalidPamError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    t_start = time.perf_counter()
    raw_hits, backend_used = EngineRouter.align_sequence(
        sequence=req.target_dna_sequence.upper(),
        target_guide=clean_g,
        pam_motif=clean_pam,
        max_mismatches=req.max_mismatches,
        pam_orientation=nuc.pam_orientation,
        scan_reverse_strand=req.scan_reverse_strand,
        include_bulges=req.include_bulges,
        nuclease_id=nuc.id,
        chrom_name=req.chromosome_name,
        start_offset=0,
    )
    elapsed = time.perf_counter() - t_start

    scored_hits = []
    p_len = len(clean_pam)

    for h in raw_hits:
        cfd = score_hit_cfd(
            target_guide=clean_g,
            hit_sequence=h.sequence,
            pam_len=p_len,
            mismatches=h.mismatches,
            nuclease_id=nuc.id,
            pam_orientation=nuc.pam_orientation,
            bulge_type=h.bulge_type,
        )

        if h.hsu_score >= req.min_score_cutoff or cfd >= req.min_score_cutoff:
            ann = annotate_genomic_locus(h.chrom_name, h.global_pos)
            scored_hits.append({
                "chromosome": h.chrom_name,
                "position": h.global_pos,
                "strand": h.strand,
                "bulge_type": h.bulge_type,
                "mismatches": h.mismatches,
                "hsu_score": round(h.hsu_score, 4),
                "cfd_score": round(cfd, 4),
                "risk_tier": h.risk_tier,
                "gene_symbol": ann.gene_symbol,
                "genomic_feature": ann.feature_type,
                "clinical_consequence": ann.clinical_risk,
                "is_cancer_hallmark": ann.is_cancer_hallmark,
                "sequence": h.sequence
            })

    on_target = evaluate_on_target_efficiency(clean_g, clean_pam, nuclease_id=nuc.id)

    return {
        "guide_used": clean_g,
        "pam_used": clean_pam,
        "nuclease": nuc.name,
        "nuclease_cut_geometry": nuc.cut_geometry,
        "pam_orientation": nuc.pam_orientation,
        "engine_backend": backend_used,
        "elapsed_seconds": round(elapsed, 4),
        "total_bp_scanned": len(req.target_dna_sequence),
        "total_hits_found": len(scored_hits),
        "high_risk_count": sum(1 for h in scored_hits if h["risk_tier"] == "HIGH_RISK"),
        "on_target_score": on_target.score,
        "on_target_tier": on_target.tier,
        "hits": scored_hits
    }


@app.post("/api/v1/on-target", summary="Doench 2016 Rule Set 2 Cutting Efficiency")
def get_on_target_score(req: OnTargetRequest):
    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(req.nuclease_id, nuc_dict["sp_cas9"])
    try:
        clean_g = validate_and_clean_guide(req.guide_sequence, expected_length=nuc.guide_length_nt)
        clean_pam = validate_and_clean_pam(req.pam_motif)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    res = evaluate_on_target_efficiency(clean_g, clean_pam, nuclease_id=nuc.id)
    return {
        "guide_sequence": clean_g,
        "pam_motif": clean_pam,
        "nuclease_id": nuc.id,
        "on_target_score": res.score,
        "tier": res.tier,
        "summary": res.summary,
        "gc_content_pct": res.gc_content_pct,
        "melting_temp_celsius": res.melting_temp_c,
        "penalties": res.penalties,
        "bonuses": res.bonuses
    }


@app.post("/api/v1/base-edit", summary="Base Editing & Bystander Mutation Simulator")
def simulate_base_edit_endpoint(req: BaseEditRequest):
    editors = get_supported_base_editors()
    if req.editor_id not in editors:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown base editor '{req.editor_id}'. Supported: {list(editors.keys())}"
        )

    try:
        clean_g = validate_and_clean_guide(req.protospacer_sequence, expected_length=20)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    try:
        res = simulate_base_editing(
            clean_g,
            req.target_position,
            req.editor_id,
            reading_frame_offset=req.reading_frame_offset,
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    return {
        "editor_id": res.editor_id,
        "editor_name": res.editor_name,
        "editor_type": res.editor_type,
        "original_protospacer": res.original_protospacer,
        "target_position": res.target_position,
        "target_base": res.target_base,
        "converted_base": res.converted_base,
        "edited_protospacer": res.edited_protospacer,
        "is_target_in_window": res.is_target_in_window,
        "window_range": list(res.window_range),
        "window_sequence": res.window_sequence,
        "bystander_count": res.bystander_count,
        "bystander_risk_tier": res.bystander_risk_tier,
        "predicted_on_target_efficiency_pct": res.predicted_on_target_efficiency_pct,
        "product_purity_score_pct": res.product_purity_score_pct,
        "bystanders": [
            {
                "position": b.position,
                "original_base": b.original_base,
                "mutated_base": b.mutated_base,
                "predicted_edit_rate_pct": b.predicted_edit_rate_pct,
                "risk_level": b.risk_level
            }
            for b in res.bystanders_found
        ],
        "codon_impacts": [
            {
                "allele_label": ci.allele_label,
                "codon_index": ci.codon_index,
                "wt_codon": ci.wt_codon,
                "edited_codon": ci.edited_codon,
                "wt_aa": ci.wt_aa,
                "edited_aa": ci.edited_aa,
                "consequence": ci.consequence,
            }
            for ci in res.codon_impacts
        ],
        "all_possible_alleles": res.all_possible_alleles,
        "biophysical_verdict": res.biophysical_verdict,
        "remediation_guidance": res.remediation_guidance
    }


@app.post("/api/v1/base-edit/recommend", summary="Recommend & Rank Optimal Base Editor Across CBE/ABE Suite")
def recommend_base_editor_endpoint(req: BaseEditRecommendRequest):
    try:
        clean_g = validate_and_clean_guide(req.protospacer_sequence, expected_length=20)
        rec = recommend_best_base_editor(
            clean_g,
            req.target_position,
            reading_frame_offset=req.reading_frame_offset,
        )
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "target_base": rec.target_base,
        "target_position": rec.target_position,
        "required_modality": rec.required_modality,
        "best_editor_id": rec.best_editor_id,
        "best_editor_name": rec.best_editor_name,
        "summary": rec.summary,
        "comparisons": [
            {
                "rank": c.rank,
                "editor_id": c.editor_id,
                "editor_name": c.editor_name,
                "editor_type": c.editor_type,
                "window_range": list(c.window_range),
                "in_window": c.in_window,
                "on_target_efficiency_pct": c.on_target_efficiency_pct,
                "product_purity_pct": c.product_purity_pct,
                "bystander_count": c.bystander_count,
                "composite_rank_score": c.composite_rank_score,
                "verdict_tag": c.verdict_tag,
            }
            for c in rec.comparisons
        ],
    }


@app.post("/api/v1/prime-edit", summary="Prime Editing pegRNA / epegRNA & PE3 Architect")
def design_pegrna_endpoint(req: PrimeEditRequest):
    try:
        clean_g = validate_and_clean_guide(req.target_guide, expected_length=20)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    peg = design_pegrna(
        target_guide=clean_g,
        edit_type=req.edit_type,
        edit_offset_from_nick=req.edit_offset_from_nick,
        desired_sequence=req.desired_sequence,
        flanking_downstream_dna=req.flanking_downstream_dna or "GACGTACTGACGTACGTACTGGATCGATCGACTAGCTAGCATGCCATGGCTAGCTAG",
        pbs_length=req.pbs_length,
        pe_system=req.pe_system,
        epeg_motif=req.epeg_motif,
    )

    return {
        "spacer_20nt": peg.spacer_seq_20nt,
        "scaffold_seq": peg.scaffold_seq,
        "rtt_seq": peg.rtt_seq,
        "pbs_seq": peg.pbs_seq,
        "pe_system": peg.pe_system,
        "epeg_motif": peg.epeg_motif,
        "epeg_linker_seq": peg.epeg_linker_seq,
        "epeg_motif_seq": peg.epeg_motif_seq,
        "composite_pegrna_seq": peg.composite_pegrna_seq,
        "intended_mutation": peg.intended_mutation,
        "pbs_length_nt": peg.pbs_length_nt,
        "pbs_tm_celsius": peg.pbs_tm_celsius,
        "pbs_gc_pct": peg.pbs_gc_pct,
        "rtt_length_nt": peg.rtt_length_nt,
        "rtt_gc_pct": peg.rtt_gc_pct,
        "nick_to_edit_distance_bp": peg.nick_to_edit_distance_bp,
        "feasibility_score": peg.feasibility_score,
        "feasibility_tier": peg.feasibility_tier,
        "nicking_sgrnas": [
            {
                "spacer_seq": n.spacer_seq,
                "pam": n.pam,
                "strand": n.strand,
                "nick_offset_from_primary_bp": n.nick_offset_from_primary_bp,
                "strategy_tag": n.strategy_tag,
                "gc_pct": n.gc_pct,
                "quality_note": n.quality_note,
            }
            for n in peg.nicking_sgrnas
        ],
        "warnings": peg.warnings,
        "recommendations": peg.recommendations
    }


@app.post("/api/v1/delivery-sim", summary="Preclinical In-Vivo Delivery & Chromatin Kinetics")
def simulate_delivery_endpoint(req: DeliverySimRequest):
    sim = simulate_in_vivo_delivery(
        cell_type_choice=req.cell_type,
        delivery_choice=req.delivery_modality,
        on_target_score=req.on_target_score,
        high_risk_off_target_count=req.high_risk_off_targets
    )

    return {
        "cell_type": req.cell_type,
        "delivery_modality": req.delivery_modality,
        "fda_ind_feasibility_score": sim.fda_ind_feasibility_score,
        "feasibility_tier": sim.feasibility_tier,
        "transduction_efficiency_pct": sim.transduction_efficiency_pct,
        "chromatin_accessibility_pct": sim.chromatin_accessibility_pct,
        "effective_in_vivo_cutting_pct": sim.effective_in_vivo_cutting_pct,
        "cas9_exposure_duration": sim.cas9_exposure_duration,
        "preclinical_advantages": sim.preclinical_advantages,
        "preclinical_warnings": sim.preclinical_warnings,
        "regulatory_recommendation": sim.regulatory_recommendation
    }


@app.post("/api/v1/batch-screen", summary="Batch Screen & Rank Multiple Candidate sgRNAs")
def batch_screen_endpoint(req: BatchScreenRequest):
    try:
        report = screen_guides_batch(
            guides=req.guides,
            sequence=req.target_dna_sequence.upper(),
            pam_motif=req.pam_motif,
            max_mismatches=req.max_mismatches,
            min_score=req.min_score_cutoff,
            nuclease_id=req.nuclease_id,
            scan_reverse_strand=req.scan_reverse_strand,
            include_bulges=req.include_bulges,
            chrom_name=req.chromosome_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "nuclease_id": report.nuclease_id,
        "nuclease_name": report.nuclease_name,
        "pam_motif": report.pam_motif,
        "total_bp_scanned": report.total_bp_scanned,
        "elapsed_seconds": report.elapsed_seconds,
        "backend_used": report.backend_used,
        "executive_summary": report.executive_summary,
        "rejected_guides": report.rejected_guides,
        "top_lead": (
            {
                "rank": report.top_lead.rank,
                "guide_seq": report.top_lead.guide_seq,
                "composite_lead_score": report.top_lead.composite_lead_score,
                "genome_specificity_index": report.top_lead.genome_specificity_index,
                "on_target_score": report.top_lead.on_target_score,
                "clinical_verdict": report.top_lead.clinical_verdict,
            }
            if report.top_lead
            else None
        ),
        "results": [
            {
                "rank": r.rank,
                "guide_seq": r.guide_seq,
                "pam_motif": r.pam_motif,
                "on_target_score": r.on_target_score,
                "on_target_tier": r.on_target_tier,
                "gc_pct": r.gc_pct,
                "melting_temp_c": r.melting_temp_c,
                "genome_specificity_index": r.genome_specificity_index,
                "composite_lead_score": r.composite_lead_score,
                "exact_on_target_hits": r.exact_on_target_hits,
                "total_off_targets": r.total_off_targets,
                "high_risk_off_targets": r.high_risk_off_targets,
                "moderate_risk_off_targets": r.moderate_risk_off_targets,
                "exonic_off_targets": r.exonic_off_targets,
                "cancer_hallmark_off_targets": r.cancer_hallmark_off_targets,
                "bulge_off_targets": r.bulge_off_targets,
                "cumulative_off_target_burden": r.cumulative_off_target_burden,
                "clinical_verdict": r.clinical_verdict,
            }
            for r in report.results
        ],
    }


@app.post("/api/v1/primers", summary="Automated PCR Primer Synthesis with Biophysical QC")
def generate_primers(req: PrimerRequest):
    primers = design_validation_primers(
        req.chromosome,
        req.cut_position,
        req.locus_sequence,
        flanking_upstream=req.flanking_upstream or "",
        flanking_downstream=req.flanking_downstream or "",
    )
    return {
        "chromosome": primers.target_chrom,
        "cut_position": primers.cut_position,
        "forward_primer": primers.forward_primer,
        "forward_tm": primers.forward_tm,
        "forward_gc": primers.forward_gc,
        "forward_gc_clamp": primers.forward_gc_clamp,
        "reverse_primer": primers.reverse_primer,
        "reverse_tm": primers.reverse_tm,
        "reverse_gc": primers.reverse_gc,
        "reverse_gc_clamp": primers.reverse_gc_clamp,
        "tm_delta_c": primers.tm_delta_c,
        "self_dimer_risk": primers.self_dimer_risk,
        "primer_quality_tier": primers.primer_quality_tier,
        "flanking_source": primers.flanking_source,
        "amplicon_length_bp": primers.amplicon_length_bp,
        "pcr_protocol": primers.pcr_protocol,
    }


@app.get("/api/v1/genes", summary="Search Clinical & Live Ensembl Gene Database")
def search_genes(
    query: Annotated[str, Query(description="Disease or gene symbol search term")] = "",
    species: Annotated[str, Query(description="Ensembl species (homo_sapiens, mus_musculus, danio_rerio)")] = "homo_sapiens",
    live_ensembl: Annotated[bool, Query(description="Query Ensembl REST API if not found locally")] = False,
):
    results = (
        search_genes_with_ensembl(query, species=species, allow_live_ensembl=True)
        if live_ensembl
        else search_genes_and_diseases(query)
    )
    formatted = []
    for g in results:
        leads = extract_and_design_sgrnas_for_gene(g, max_candidates=2)
        formatted.append({
            "gene_symbol": g.gene_symbol,
            "disease_indication": g.disease_indication,
            "chromosome": g.chromosome,
            "source": g.source,
            "ensembl_id": g.ensembl_id,
            "therapeutic_phase": g.therapeutic_phase,
            "clinical_summary": g.clinical_summary,
            "recommended_guides": [
                {
                    "rank": l.rank,
                    "guide_seq": l.guide_seq,
                    "on_target_score": l.on_target_score,
                    "strand": l.strand,
                    "clinical_rationale": l.clinical_rationale
                }
                for l in leads
            ]
        })
    return {"query": query, "species": species, "count": len(formatted), "results": formatted}


@app.get("/api/v1/ensembl/gene/{symbol}", summary="Fetch Real Gene Structure, Exons & sgRNAs via Ensembl REST")
def get_ensembl_gene_endpoint(
    symbol: str,
    species: Annotated[str, Query(description="Species name (e.g. homo_sapiens, mus_musculus)")] = "homo_sapiens",
    nuclease_id: Annotated[str, Query(description="Nuclease system for sgRNA extraction")] = "sp_cas9",
):
    ens_res = ensembl_client.fetch_ensembl_gene(symbol, species=species)
    if ens_res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Gene '{symbol}' could not be retrieved from Ensembl ({species}).",
        )
    from geneweaver.biology.gene_search import TargetGeneEntry
    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(nuclease_id, nuc_dict["sp_cas9"])
    entry = TargetGeneEntry(
        gene_symbol=ens_res.gene_symbol,
        disease_indication=ens_res.description,
        chromosome=ens_res.chromosome,
        locus_start=ens_res.locus_start,
        locus_end=ens_res.locus_end,
        strand=ens_res.strand,
        clinical_summary=ens_res.description,
        therapeutic_phase=ens_res.source,
        target_exon_sequence=ens_res.exon_sequence,
        species=ens_res.species,
        ensembl_id=ens_res.ensembl_id,
        source=ens_res.source,
        exons=ens_res.exons,
    )
    leads = extract_and_design_sgrnas_for_gene(
        entry,
        target_pam=nuc.canonical_pam,
        max_candidates=5,
        pam_orientation=nuc.pam_orientation,
        guide_length=nuc.guide_length_nt,
    )
    return {
        "gene_symbol": ens_res.gene_symbol,
        "ensembl_id": ens_res.ensembl_id,
        "species": ens_res.species,
        "chromosome": ens_res.chromosome,
        "locus_start": ens_res.locus_start,
        "locus_end": ens_res.locus_end,
        "strand": ens_res.strand,
        "source": ens_res.source,
        "exon_count": len(ens_res.exons),
        "target_exon_length_bp": len(ens_res.exon_sequence),
        "recommended_guides": [l.__dict__ for l in leads],
    }


@app.get("/api/v1/nucleases", summary="List Registered Endonuclease Systems")
def list_nucleases():
    nucs = get_supported_nucleases()
    return {
        k: {
            "name": v.name,
            "organism": v.organism,
            "canonical_pam": v.canonical_pam,
            "pam_orientation": v.pam_orientation,
            "guide_length_nt": v.guide_length_nt,
            "cut_geometry": v.cut_geometry,
            "aav_packageable": v.aav_packageable,
            "clinical_use_case": v.clinical_use_case
        }
        for k, v in nucs.items()
    }


@app.get("/api/v1/base-editors", summary="List Registered Base Editing Systems")
def list_base_editors():
    beds = get_supported_base_editors()
    return {
        k: {
            "name": v.name,
            "editor_type": v.editor_type,
            "target_base": v.target_base,
            "product_base": v.product_base,
            "deamination_window": list(v.deamination_window),
            "peak_positions": v.peak_positions,
            "clinical_use_case": v.clinical_use_case
        }
        for k, v in beds.items()
    }


@app.post("/api/v1/dual-guide/excision", summary="Simulate Dual-Guide Genomic Excision & Nickase Kinetics")
def simulate_dual_guide_endpoint(req: DualGuideExcisionRequest):
    try:
        clean_a = validate_and_clean_guide(req.guide_a_sequence, expected_length=20)
        clean_b = validate_and_clean_guide(req.guide_b_sequence, expected_length=20)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    res = simulate_dual_guide_excision(
        guide_a_seq=clean_a,
        guide_b_seq=clean_b,
        cut_pos_a=req.cut_pos_a,
        cut_pos_b=req.cut_pos_b,
        is_nickase_mode=req.is_nickase_mode,
        strand_a=req.strand_a,
        strand_b=req.strand_b,
        pam_a=req.pam_a,
        pam_b=req.pam_b
    )

    return {
        "deletion_span_bp": res.deletion_span_bp,
        "is_nickase_mode": res.is_nickase_mode,
        "nickase_offset_bp": res.nickase_offset_bp,
        "nickase_orientation": res.nickase_orientation,
        "predicted_deletion_efficiency_pct": res.predicted_deletion_efficiency_pct,
        "predicted_inversion_rate_pct": res.predicted_inversion_rate_pct,
        "predicted_unedited_or_indel_rate_pct": res.predicted_unedited_or_indel_rate_pct,
        "guide_a_on_target_score": res.guide_a_on_target_score,
        "guide_b_on_target_score": res.guide_b_on_target_score,
        "composite_cutting_potency": res.composite_cutting_potency,
        "off_target_safety_advantage": res.off_target_safety_advantage,
        "wildtype_amplicon_bp": res.wildtype_amplicon_bp,
        "deleted_amplicon_bp": res.deleted_amplicon_bp,
        "deletion_junction_sequence": res.deletion_junction_sequence,
        "clinical_recommendation": res.clinical_recommendation,
        "biophysical_warnings": res.biophysical_warnings
    }


@app.post("/api/v1/dual-guide/primers", summary="Design Excision Junction PCR Screening Primers")
def design_junction_primers_endpoint(req: ExcisionPrimerRequest):
    primers = design_excision_junction_primers(
        chrom=req.chromosome,
        cut_pos_a=req.cut_pos_a,
        cut_pos_b=req.cut_pos_b,
        upstream_flank_dna=req.upstream_flank_dna or "GACGTACTGACGTACGTACTGACGTACTGACGTACGTACT",
        downstream_flank_dna=req.downstream_flank_dna or "TGCATGCACTGCATGCACTGTGCATGCACTGCATGCACTG"
    )
    return primers


@app.get("/api/v1/dual-guide/presets", summary="List Clinical Excision & Exon Skipping Benchmarks")
def list_excision_presets():
    return CLINICAL_EXCISION_PRESETS


@app.post("/api/v1/variants/audit", summary="Audit Patient Variants Against Target Guide for PAM/Seed Mutations")
def audit_variants_endpoint(req: VariantAuditRequest):
    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(req.nuclease_id, nuc_dict["sp_cas9"])
    try:
        clean_g = validate_and_clean_guide(req.guide_sequence, expected_length=nuc.guide_length_nt)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    domain_variants = [
        GenomicVariant(
            chrom=v.chrom,
            pos=v.pos,
            ref=v.ref,
            alt=v.alt,
            variant_id=v.variant_id,
            gene_symbol=v.gene_symbol,
            clinical_significance=v.clinical_significance,
            heterozygous=v.heterozygous
        )
        for v in req.variants
    ]

    dossier = audit_patient_variants(
        guide_seq=clean_g,
        pam_motif=req.pam_motif,
        variants=domain_variants,
        patient_id=req.patient_id,
        target_locus_start=req.target_locus_start,
        nuclease_id=nuc.id,
    )

    return {
        "patient_id": dossier.patient_id,
        "guide_seq": dossier.guide_seq,
        "pam_motif": dossier.pam_motif,
        "num_variants_screened": dossier.num_variants_screened,
        "therapy_viable_in_patient": dossier.therapy_viable_in_patient,
        "risk_level": dossier.risk_level,
        "key_findings": dossier.key_findings,
        "impacted_variants": [
            {
                "variant_id": r.variant.variant_id,
                "chrom": r.variant.chrom,
                "pos": r.variant.pos,
                "ref": r.variant.ref,
                "alt": r.variant.alt,
                "gene_symbol": r.variant.gene_symbol,
                "consequence": r.consequence.value,
                "ref_affinity_score": r.ref_affinity_score,
                "alt_affinity_score": r.alt_affinity_score,
                "allele_selectivity_ratio": r.allele_selectivity_ratio,
                "is_pam_impacted": r.is_pam_impacted,
                "is_seed_impacted": r.is_seed_impacted,
                "position_in_guide": r.position_in_guide,
                "description": r.description,
                "recommendation": r.recommendation
            }
            for r in dossier.impacted_variants
        ]
    }


@app.post("/api/v1/variants/parse-vcf", summary="Parse VCF Text into Structured Genomic Variants")
def parse_vcf_endpoint(req: VcfParseRequest):
    variants = parse_vcf_lines(req.vcf_text)
    return {
        "total_parsed": len(variants),
        "variants": [
            {
                "chrom": v.chrom,
                "pos": v.pos,
                "variant_id": v.variant_id,
                "ref": v.ref,
                "alt": v.alt,
                "gene_symbol": v.gene_symbol,
                "clinical_significance": v.clinical_significance,
                "heterozygous": v.heterozygous
            }
            for v in variants
        ]
    }


@app.post("/api/v1/variants/allele-selectivity", summary="Calculate Allele-Specific Discriminatory Selectivity Ratio")
def allele_selectivity_endpoint(req: AlleleSelectivityRequest):
    res = compute_allele_specific_window(
        wildtype_seq=req.wildtype_seq,
        mutant_seq=req.mutant_seq,
        snp_pos_in_window=req.snp_pos_in_window,
        pam_motif=req.pam_motif,
        nuclease_id=req.nuclease_id,
    )
    return res


@app.get("/api/v1/variants/allele-windows", summary="List Curated Allele-Specific SNP Design Windows")
def list_allele_windows_endpoint():
    return get_allele_specific_snp_windows()


@app.post("/api/v1/variants/design-allele-guides", summary="Design Mutant-Selective CRISPR Guides Spanning a Patient SNV")
def design_allele_guides_endpoint(req: AlleleGuideDesignRequest):
    try:
        rep = design_allele_specific_guides_for_variant(
            reference_dna_window=req.reference_dna_window,
            snp_index=req.snp_index,
            ref_base=req.ref_base,
            alt_base=req.alt_base,
            variant_label=req.variant_label,
            nuclease_ids=req.nuclease_ids,
            max_candidates=req.max_candidates,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "variant_label": rep.variant_label,
        "ref_base": rep.ref_base,
        "alt_base": rep.alt_base,
        "snp_index_in_window": rep.snp_index_in_window,
        "total_candidates_evaluated": rep.total_candidates_evaluated,
        "summary": rep.summary,
        "candidates": [c.__dict__ for c in rep.candidates],
    }


@app.get("/api/v1/variants/benchmarks", summary="Get Pre-loaded ClinVar / dbSNP Benchmark Variants")
def get_benchmarks_endpoint():
    return get_clinvar_benchmark_variants()


@app.post("/api/v1/epigenetics/modulate", summary="Simulate Epigenetic CRISPRa / CRISPRi Transcriptional Modulation")
def modulate_epigenetic_endpoint(req: EpigeneticModulationRequest):
    try:
        clean_g = validate_and_clean_guide(req.guide_sequence, expected_length=20)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    res = simulate_epigenetic_modulation(
        gene_symbol=req.gene_symbol,
        guide_seq=clean_g,
        distance_to_tss_bp=req.distance_to_tss_bp,
        effector_key=req.effector_key,
        guide_efficiency_score=req.guide_efficiency_score
    )

    return {
        "gene_symbol": res.gene_symbol,
        "modality": res.modality.value,
        "effector_name": res.effector_name,
        "guide_seq": res.guide_seq,
        "distance_to_tss_bp": res.distance_to_tss_bp,
        "is_in_optimal_window": res.is_in_optimal_window,
        "window_attenuation_factor": res.window_attenuation_factor,
        "predicted_fold_change": res.predicted_fold_change,
        "log2_fold_change": res.log2_fold_change,
        "percent_modulation": res.percent_modulation,
        "retained_expression_pct": res.retained_expression_pct,
        "off_target_epigenetic_risk": res.off_target_epigenetic_risk,
        "delivery_feasibility": res.delivery_feasibility,
        "clinical_recommendation": res.clinical_recommendation,
        "biophysical_notes": res.biophysical_notes
    }


@app.get("/api/v1/epigenetics/effectors", summary="List Available CRISPRa / CRISPRi Epigenetic Effector Profiles")
def list_epigenetic_effectors():
    return {
        k: {
            "name": v.name,
            "modality": v.modality.value,
            "domain": v.domain.value,
            "max_fold_modulation": v.max_fold_modulation,
            "optimal_window_start_bp": v.optimal_window_start_bp,
            "optimal_window_end_bp": v.optimal_window_end_bp,
            "peak_distance_bp": v.peak_distance_bp,
            "epigenetic_mark": v.epigenetic_mark,
            "delivery_size_kb": v.delivery_size_kb,
            "description": v.description
        }
        for k, v in EFFECTOR_PROFILES.items()
    }


@app.get("/api/v1/epigenetics/presets", summary="List Curated Clinical Epigenetic Modulation Benchmarks")
def list_epigenetic_presets():
    return get_clinical_epigenetic_presets()


@app.get("/api/v1/epigenetics/promoter-curve", summary="Generate TSS Promoter Distance Modulation Curve Points")
def get_promoter_curve(gene_symbol: str = "HBG1", effector_key: str = "dcas9_vpr", step_bp: int = 25):
    return generate_promoter_window_profile(gene_symbol=gene_symbol, effector_key=effector_key, step_bp=step_bp)


@app.post("/api/v1/repair/predict", summary="Predict Post-Cut NHEJ & MMEJ DNA Repair Indel Outcomes")
def predict_repair_endpoint(req: IndelPredictRequest):
    if req.target_context_dna and req.target_context_dna.strip():
        ctx_dna = req.target_context_dna.strip()
        cut_idx = req.cut_index
        source = "Direct Target Sequence"
    elif req.guide_sequence and req.guide_sequence.strip():
        ctx_dna, cut_idx, source = resolve_locus_repair_context(
            guide_seq=req.guide_sequence.strip(),
            pam_seq=req.pam_motif,
            cut_geometry=req.cut_geometry,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either target_context_dna or guide_sequence.",
        )

    try:
        res = predict_repair_outcomes(
            target_context_dna=ctx_dna,
            cut_index=cut_idx,
            cut_geometry=req.cut_geometry,
            top_k=req.top_k,
            context_source=source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "target_context_dna": res.target_context_dna,
        "cut_index": res.cut_index,
        "cut_geometry": res.cut_geometry,
        "context_source": res.context_source,
        "frameshift_pct": res.frameshift_pct,
        "in_frame_pct": res.in_frame_pct,
        "mmej_share_pct": res.mmej_share_pct,
        "nhej_share_pct": res.nhej_share_pct,
        "top1_allele_pct": res.top1_allele_pct,
        "repair_precision_score": res.repair_precision_score,
        "knockout_efficacy_tier": res.knockout_efficacy_tier,
        "dominant_event": res.dominant_event,
        "indel_spectrum": {str(k): v for k, v in res.indel_spectrum.items()},
        "pathway_notes": res.pathway_notes,
        "top_events": [
            {
                "rank": ev.rank,
                "indel_label": ev.indel_label,
                "indel_size": ev.indel_size,
                "event_type": ev.event_type,
                "pathway": ev.pathway,
                "probability_pct": ev.probability_pct,
                "is_frameshift": ev.is_frameshift,
                "microhomology_seq": ev.microhomology_seq,
                "microhomology_len": ev.microhomology_len,
                "inserted_seq": ev.inserted_seq,
                "deleted_seq": ev.deleted_seq,
                "visual_alignment": ev.visual_alignment,
            }
            for ev in res.top_events
        ],
    }


@app.post("/api/v1/repair/analyze-fastq", summary="Analyze Wet-Lab Amplicon Sequencing (.fastq / .fastq.gz) Reads")
def analyze_fastq_endpoint(req: FastqAnalyzeRequest):
    raw_input = None
    filename = "api_upload.fastq"
    if req.fastq_gzip_base64:
        try:
            raw_input = base64.b64decode(req.fastq_gzip_base64)
            filename = "api_upload.fastq.gz"
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid base64 gzip payload: {exc}")
    elif req.fastq_text is not None:
        raw_input = req.fastq_text
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either fastq_text or fastq_gzip_base64.",
        )

    try:
        reads = parse_fastq_records(raw_input, filename=filename)
        if not reads:
            raise ValueError("No valid FASTQ or FASTA reads parsed from payload.")

        # Compute paired in-silico prediction for correlation metric if reference is long enough
        pred_ref = predict_repair_outcomes(
            target_context_dna=req.reference_amplicon,
            cut_index=req.cut_position_in_ref,
            cut_geometry=req.cut_geometry,
        )
        res = analyze_amplicon_reads(
            reads=reads,
            reference_amplicon=req.reference_amplicon,
            cut_position_in_ref=req.cut_position_in_ref,
            hdr_donor_seq=req.hdr_donor_seq,
            min_avg_phred=req.min_avg_phred,
            quant_window_bp=req.quant_window_bp,
            prediction_result=pred_ref,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "total_reads": res.total_reads,
        "passed_qc_reads": res.passed_qc_reads,
        "low_quality_reads": res.low_quality_reads,
        "aligned_reads": res.aligned_reads,
        "unaligned_reads": res.unaligned_reads,
        "wt_reads": res.wt_reads,
        "modified_reads": res.modified_reads,
        "deletion_reads": res.deletion_reads,
        "insertion_reads": res.insertion_reads,
        "hdr_reads": res.hdr_reads,
        "substitution_reads": res.substitution_reads,
        "editing_efficiency_pct": res.editing_efficiency_pct,
        "indel_pct": res.indel_pct,
        "hdr_pct": res.hdr_pct,
        "wt_pct": res.wt_pct,
        "frameshift_pct": res.frameshift_pct,
        "in_frame_pct": res.in_frame_pct,
        "mean_phred_quality": res.mean_phred_quality,
        "predicted_vs_observed_r": res.predicted_vs_observed_r,
        "indel_histogram_edited_pct": {str(k): v for k, v in res.indel_histogram_edited_pct.items()},
        "indel_histogram_aligned_pct": {str(k): v for k, v in res.indel_histogram_aligned_pct.items()},
        "qc_notes": res.qc_notes,
        "top_alleles": [
            {
                "rank": al.rank,
                "category": al.category,
                "indel_size": al.indel_size,
                "read_count": al.read_count,
                "pct_of_aligned": al.pct_of_aligned,
                "pct_of_edited": al.pct_of_edited,
                "is_frameshift": al.is_frameshift,
                "aligned_preview": al.aligned_preview,
            }
            for al in res.top_alleles
        ],
    }


@app.post("/api/v1/multiplex/analyze", summary="Analyze Multiplex CRISPR Cocktail Compatibility & Translocation Risk")
def analyze_multiplex_endpoint(req: MultiplexAnalyzeRequest):
    try:
        domain_targets = [
            MultiplexTargetInput(
                label=t.label,
                guide_seq=t.guide_seq,
                chromosome=t.chromosome,
                cut_pos=t.cut_pos,
                pam_motif=t.pam_motif,
            )
            for t in req.targets
        ]
        rep = analyze_multiplex_panel(
            targets=domain_targets,
            nuclease_id=req.nuclease_id,
            is_dsb_nuclease=req.is_dsb_nuclease,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "nuclease_id": rep.nuclease_id,
        "nuclease_name": rep.nuclease_name,
        "is_dsb_nuclease": rep.is_dsb_nuclease,
        "guide_count": rep.guide_count,
        "overall_safety_score": rep.overall_safety_score,
        "overall_risk_tier": rep.overall_risk_tier,
        "translocation_risk_index": rep.translocation_risk_index,
        "tm_spread_c": rep.tm_spread_c,
        "gc_mean_pct": rep.gc_mean_pct,
        "estimated_payload_kb": rep.estimated_payload_kb,
        "aav_packaging_feasible": rep.aav_packaging_feasible,
        "pairwise_labels": rep.pairwise_labels,
        "pairwise_matrix": rep.pairwise_matrix,
        "pairwise_risks": [
            {
                "pair_label": pr.pair_label,
                "guide_a_label": pr.guide_a_label,
                "guide_b_label": pr.guide_b_label,
                "interaction_type": pr.interaction_type,
                "translocation_risk_score": pr.translocation_risk_score,
                "dimer_complementarity_bp": pr.dimer_complementarity_bp,
                "steric_distance_bp": pr.steric_distance_bp,
                "risk_tier": pr.risk_tier,
                "rationale": pr.rationale,
            }
            for pr in rep.pairwise_risks
        ],
        "mitigation_recommendations": rep.mitigation_recommendations,
        "executive_summary": rep.executive_summary,
    }


@app.get("/api/v1/multiplex/cocktails", summary="List Curated Clinical Multiplex CRISPR Cocktails")
def list_multiplex_cocktails():
    return get_multiplex_clinical_cocktails()


@app.post("/api/v1/guides/tile", summary="Tile & Multi-Factor Rank All PAM-Anchored sgRNAs Across a Gene/Exon")
def tile_guides_endpoint(req: GuideTileRequest):
    try:
        rep = tile_sequence_sgrnas(
            sequence=req.target_dna_sequence,
            target_name=req.target_name,
            nuclease_id=req.nuclease_id,
            pam_motif=req.pam_motif,
            max_candidates=req.max_candidates,
            require_cloning_clean=req.require_cloning_clean,
            check_local_specificity=req.check_local_specificity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "target_name": rep.target_name,
        "sequence_length_bp": rep.sequence_length_bp,
        "nuclease_id": rep.nuclease_id,
        "nuclease_name": rep.nuclease_name,
        "pam_motif": rep.pam_motif,
        "total_pams_found": rep.total_pams_found,
        "cloning_clean_count": rep.cloning_clean_count,
        "executive_summary": rep.executive_summary,
        "top_lead": (
            {
                "rank": rep.top_lead.rank,
                "guide_seq": rep.top_lead.guide_seq,
                "pam": rep.top_lead.pam,
                "strand": rep.top_lead.strand,
                "therapeutic_score": rep.top_lead.therapeutic_score,
                "on_target_score": rep.top_lead.on_target_score,
                "frameshift_pct": rep.top_lead.frameshift_pct,
                "cloning_compatible": rep.top_lead.cloning_compatible,
            }
            if rep.top_lead
            else None
        ),
        "candidates": [
            {
                "rank": c.rank,
                "guide_seq": c.guide_seq,
                "pam": c.pam,
                "strand": c.strand,
                "cut_pos": c.cut_pos,
                "cds_position_pct": c.cds_position_pct,
                "on_target_score": c.on_target_score,
                "on_target_tier": c.on_target_tier,
                "frameshift_pct": c.frameshift_pct,
                "mmej_share_pct": c.mmej_share_pct,
                "gc_pct": c.gc_pct,
                "melting_temp_c": c.melting_temp_c,
                "cloning_compatible": c.cloning_compatible,
                "cloning_hazards": c.cloning_hazards,
                "local_off_targets": c.local_off_targets,
                "therapeutic_score": c.therapeutic_score,
                "design_notes": c.design_notes,
            }
            for c in rep.candidates
        ],
    }


@app.get("/api/v1/hdr/presets", summary="List Curated Clinical HDR Knock-In Benchmarks")
def list_hdr_presets():
    return get_clinical_hdr_benchmarks()


@app.post("/api/v1/hdr/design", summary="Design HDR ssODN/dsDNA Donor Template with Silent PAM Shield")
def design_hdr_endpoint(req: HDRDesignRequest):
    try:
        res = design_hdr_donor(
            target_context_dna=req.target_context_dna,
            cut_index=req.cut_index,
            edit_type=req.edit_type,
            desired_sequence=req.desired_sequence,
            edit_offset_from_cut=req.edit_offset_from_cut,
            delete_length=req.delete_length,
            donor_format=req.donor_format,
            pam_motif=req.pam_motif,
            pam_orientation=req.pam_orientation,
            silent_pam_block=req.silent_pam_block,
            reading_frame_offset=req.reading_frame_offset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "donor_format": res.donor_format,
        "edit_type": res.edit_type,
        "cut_index": res.cut_index,
        "edit_distance_from_cut_bp": res.edit_distance_from_cut_bp,
        "left_arm_seq": res.left_arm_seq,
        "payload_seq": res.payload_seq,
        "right_arm_seq": res.right_arm_seq,
        "full_donor_seq": res.full_donor_seq,
        "antisense_donor_seq": res.antisense_donor_seq,
        "total_donor_length_bp": res.total_donor_length_bp,
        "left_arm_gc_pct": res.left_arm_gc_pct,
        "right_arm_gc_pct": res.right_arm_gc_pct,
        "predicted_hdr_efficiency_pct": res.predicted_hdr_efficiency_pct,
        "hdr_quality_tier": res.hdr_quality_tier,
        "re_cut_risk_prevented": res.re_cut_risk_prevented,
        "silent_mutation": {
            "applied": res.silent_mutation.applied,
            "position_in_context": res.silent_mutation.position_in_context,
            "original_base": res.silent_mutation.original_base,
            "mutated_base": res.silent_mutation.mutated_base,
            "original_codon": res.silent_mutation.original_codon,
            "mutated_codon": res.silent_mutation.mutated_codon,
            "amino_acid": res.silent_mutation.amino_acid,
            "mechanism": res.silent_mutation.mechanism,
        },
        "diagnostic_enzymes": [
            {
                "enzyme": d.enzyme,
                "recognition_seq": d.recognition_seq,
                "change_type": d.change_type,
                "wt_count": d.wt_count,
                "hdr_count": d.hdr_count,
            }
            for d in res.diagnostic_enzymes
        ],
        "synthesis_modality": res.synthesis_modality,
        "biophysical_notes": res.biophysical_notes,
        "clinical_guidance": res.clinical_guidance,
    }


@app.get("/api/v1/cloning/vectors", summary="List Supported sgRNA Cloning Backbones & IVT Templates")
def list_cloning_vectors():
    return get_supported_cloning_vectors()


@app.post("/api/v1/cloning/oligos", summary="Design Golden-Gate Cloning Oligos & RNP Stoichiometry Mix")
def design_cloning_oligos_endpoint(req: CloningOligoRequest):
    try:
        oligo = design_cloning_oligos(
            guide_seq=req.guide_sequence,
            vector_id=req.vector_id,
            nuclease_id=req.nuclease_id,
            enforce_u6_g=req.enforce_u6_g,
        )
        rnp = calculate_rnp_formulation(
            nuclease_id=req.nuclease_id,
            reaction_count=req.rnp_reactions,
            cas_stock_um=req.cas_stock_um,
            sgrna_stock_um=req.sgrna_stock_um,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "guide_seq": oligo.guide_seq,
        "nuclease_id": oligo.nuclease_id,
        "nuclease_name": oligo.nuclease_name,
        "vector_id": oligo.vector_id,
        "vector_name": oligo.vector_name,
        "restriction_enzyme": oligo.restriction_enzyme,
        "promoter": oligo.promoter,
        "sense_oligo_5to3": oligo.sense_oligo_5to3,
        "antisense_oligo_5to3": oligo.antisense_oligo_5to3,
        "sense_length_nt": oligo.sense_length_nt,
        "antisense_length_nt": oligo.antisense_length_nt,
        "sense_gc_pct": oligo.sense_gc_pct,
        "sense_tm_c": oligo.sense_tm_c,
        "u6_5prime_g_prepended": oligo.u6_5prime_g_prepended,
        "full_crrna_transcript_5to3": oligo.full_crrna_transcript_5to3,
        "cloning_compatible": oligo.cloning_compatible,
        "warnings": oligo.warnings,
        "protocol_notes": oligo.protocol_notes,
        "rnp_formulation": {
            "reaction_count": rnp.reaction_count,
            "cas_protein_ul": rnp.cas_protein_ul,
            "sgrna_ul": rnp.sgrna_ul,
            "buffer_10x_ul": rnp.buffer_10x_ul,
            "water_ul": rnp.water_ul,
            "total_mix_ul": rnp.total_mix_ul,
            "cas_mass_ug": rnp.cas_mass_ug,
            "sgrna_mass_ug": rnp.sgrna_mass_ug,
            "assembly_protocol": rnp.assembly_protocol,
        },
    }


@app.post("/api/v1/rna-fold", summary="Predict sgRNA Secondary Structure, MFE & Scaffold Integrity")
def rna_fold_endpoint(req: RNAFoldRequest):
    try:
        rep = predict_sgrna_folding(
            guide_dna=req.guide_sequence,
            nuclease_id=req.nuclease_id,
            suggest_rescues=req.suggest_rescues,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return {
        "guide_dna": rep.guide_dna,
        "guide_rna": rep.guide_rna,
        "nuclease_id": rep.nuclease_id,
        "nuclease_name": rep.nuclease_name,
        "scaffold_name": rep.scaffold_name,
        "dot_bracket_spacer": rep.dot_bracket_spacer,
        "dot_bracket_full": rep.dot_bracket_full,
        "spacer_self_delta_g": rep.spacer_self_delta_g,
        "full_construct_delta_g": rep.full_construct_delta_g,
        "spacer_paired_bases": rep.spacer_paired_bases,
        "cross_scaffold_pairs": rep.cross_scaffold_pairs,
        "max_stem_length": rep.max_stem_length,
        "seed_accessibility_pct": rep.seed_accessibility_pct,
        "scaffold_integrity_pct": rep.scaffold_integrity_pct,
        "structural_integrity_score": rep.structural_integrity_score,
        "folding_tier": rep.folding_tier,
        "warnings": rep.warnings,
        "summary": rep.summary,
        "rescue_suggestions": [r.__dict__ for r in rep.rescue_suggestions],
    }

