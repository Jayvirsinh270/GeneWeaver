"""
Unit test suite for GeneWeaver REST API Microservice.
Tests endpoints directly and validates Pydantic request/response schemas.
"""

from geneweaver.api.app import (
    root,
    align_target,
    get_on_target_score,
    simulate_base_edit_endpoint,
    design_pegrna_endpoint,
    simulate_delivery_endpoint,
    generate_primers,
    search_genes,
    list_nucleases,
    list_base_editors,
    simulate_dual_guide_endpoint,
    design_junction_primers_endpoint,
    list_excision_presets,
    AlignRequest,
    OnTargetRequest,
    BaseEditRequest,
    PrimeEditRequest,
    DeliverySimRequest,
    PrimerRequest,
    DualGuideExcisionRequest,
    ExcisionPrimerRequest,
    VariantAuditRequest,
    VariantAuditItem,
    audit_variants_endpoint,
    VcfParseRequest,
    parse_vcf_endpoint,
    AlleleSelectivityRequest,
    allele_selectivity_endpoint,
    get_benchmarks_endpoint,
    EpigeneticModulationRequest,
    modulate_epigenetic_endpoint,
    list_epigenetic_effectors,
    list_epigenetic_presets,
    get_promoter_curve
)


def test_api_root():
    data = root()
    assert data["status"] == "ONLINE"
    assert "capabilities" in data
    assert len(data["capabilities"]) >= 5


def test_api_health():
    from geneweaver.api.app import health

    data = health()
    assert data["status"] == "healthy"
    assert data["version"] == "2.5.0"


def test_api_on_target():
    req = OnTargetRequest(
        guide_sequence="GAGTCCGAGCAGAAGAAGAA",
        pam_motif="NGG"
    )
    data = get_on_target_score(req)
    assert "on_target_score" in data
    assert data["on_target_score"] > 0
    assert data["tier"] in ["OPTIMAL", "GOOD", "MODERATE", "POOR"]


def test_api_base_edit():
    req = BaseEditRequest(
        protospacer_sequence="GAGTCCGAGCAGAAGAAGAA",
        target_position=5,
        editor_id="be4max"
    )
    data = simulate_base_edit_endpoint(req)
    assert data["editor_type"] == "CBE"
    assert data["converted_base"] == "T"
    assert "product_purity_score_pct" in data
    assert "bystander_count" in data


def test_api_prime_edit():
    req = PrimeEditRequest(
        target_guide="GAGTCCGAGCAGAAGAAGAA",
        edit_type="SUBSTITUTION",
        edit_offset_from_nick=4,
        desired_sequence="A",
        pbs_length=13
    )
    data = design_pegrna_endpoint(req)
    assert "composite_pegrna_seq" in data
    assert data["pbs_length_nt"] == 13
    assert "feasibility_score" in data


def test_api_align():
    req = AlignRequest(
        guide_sequence="GAGTCCGAGCAGAAGAAGAA",
        pam_motif="NGG",
        target_dna_sequence="GAGTCCGAGCAGAAGAAGAATGGACGT",
        chromosome_name="chr1",
        max_mismatches=2,
        nuclease_id="sp_cas9"
    )
    data = align_target(req)
    assert data["total_hits_found"] >= 1
    assert data["hits"][0]["mismatches"] == 0
    assert "on_target_score" in data


def test_api_delivery_sim():
    req = DeliverySimRequest(
        cell_type="HSC (Hematopoietic Stem Cells)",
        delivery_modality="LNP (Lipid Nanoparticles)",
        on_target_score=85.0,
        high_risk_off_targets=0
    )
    data = simulate_delivery_endpoint(req)
    assert data["fda_ind_feasibility_score"] > 0
    assert "transduction_efficiency_pct" in data


def test_api_primers():
    req = PrimerRequest(
        chromosome="chr1",
        cut_position=100000,
        locus_sequence="GAGTCCGAGCAGAAGAAGAATGG"
    )
    data = generate_primers(req)
    assert len(data["forward_primer"]) >= 15
    assert len(data["reverse_primer"]) >= 15


def test_api_genes():
    data = search_genes(query="Huntington")
    assert data["count"] >= 1
    assert data["results"][0]["gene_symbol"] == "HTT"


def test_api_nucleases():
    data = list_nucleases()
    assert "sp_cas9" in data
    assert "cas12a_cpf1" in data
    assert "sa_cas9" in data
    assert "cas_mini" in data


def test_api_base_editors():
    data = list_base_editors()
    assert "be4max" in data
    assert "abe8e" in data


def test_api_dual_guide_excision():
    req = DualGuideExcisionRequest(
        guide_a_sequence="GGTTAATCCTTCAGCACATC",
        guide_b_sequence="AGTTTTAATTTCATTCATTT",
        cut_pos_a=1000,
        cut_pos_b=1580,
        is_nickase_mode=False
    )
    data = simulate_dual_guide_endpoint(req)
    assert data["deletion_span_bp"] == 580
    assert data["predicted_deletion_efficiency_pct"] > 0.0
    assert data["wildtype_amplicon_bp"] > data["deleted_amplicon_bp"]


def test_api_dual_guide_primers():
    req = ExcisionPrimerRequest(
        chromosome="chrX",
        cut_pos_a=1000,
        cut_pos_b=1580
    )
    data = design_junction_primers_endpoint(req)
    assert data["chromosome"] == "chrX"
    assert "forward_primer_5to3" in data
    assert "reverse_primer_5to3" in data


def test_api_dual_guide_presets():
    presets = list_excision_presets()
    assert "dmd_exon_51_skipping" in presets
    assert "egfr_exon_19_deletion" in presets


def test_api_variant_audit():
    req = VariantAuditRequest(
        guide_sequence="CTAACAGGCAGACTTCTCCA",
        pam_motif="AGG",
        variants=[
            VariantAuditItem(
                chrom="chr11",
                pos=5227003,  # Within PAM
                ref="G",
                alt="A",
                variant_id="rs_pam_destroy",
                gene_symbol="HBB"
            )
        ],
        patient_id="PT-001",
        target_locus_start=5226982
    )
    res = audit_variants_endpoint(req)
    assert res["patient_id"] == "PT-001"
    assert res["num_variants_screened"] == 1
    assert res["therapy_viable_in_patient"] is False
    assert res["risk_level"] == "THERAPY_CONTRAINDICATED"
    assert len(res["impacted_variants"]) == 1
    assert res["impacted_variants"][0]["consequence"] == "PAM_DESTROYED"


def test_api_vcf_parse():
    vcf_text = "chr11\t5227002\trs334\tA\tT\t.\tPASS\tGENE=HBB\tGT\t0/1\n"
    res = parse_vcf_endpoint(VcfParseRequest(vcf_text=vcf_text))
    assert res["total_parsed"] == 1
    assert res["variants"][0]["variant_id"] == "rs334"


def test_api_allele_selectivity():
    req = AlleleSelectivityRequest(
        wildtype_seq="GTCCTGCAGGCTCCACGGGT",
        mutant_seq="GTCCTGCAGGTTCCACGGGT",
        snp_pos_in_window=15
    )
    res = allele_selectivity_endpoint(req)
    assert res["allele_selectivity_ratio"] >= 10.0
    assert res["is_clinically_selective"] is True


def test_api_variant_benchmarks():
    benchmarks = get_benchmarks_endpoint()
    assert "HBB_rs334_SickleCell" in benchmarks
    assert "BRAF_rs113488022_V600E" in benchmarks


def test_api_epigenetic_modulate():
    req = EpigeneticModulationRequest(
        gene_symbol="HBG1",
        guide_sequence="GGTCAACTTTCCTCTCACAC",
        distance_to_tss_bp=-115,
        effector_key="dcas9_vpr",
        guide_efficiency_score=85.0
    )
    res = modulate_epigenetic_endpoint(req)
    assert res["gene_symbol"] == "HBG1"
    assert res["modality"] == "CRISPRa"
    assert res["predicted_fold_change"] > 10.0
    assert res["is_in_optimal_window"] is True


def test_api_epigenetic_effectors():
    effs = list_epigenetic_effectors()
    assert "dcas9_vpr" in effs
    assert "dcas9_krab_mecp2" in effs
    assert effs["dcas9_vpr"]["modality"] == "CRISPRa"


def test_api_epigenetic_presets():
    presets = list_epigenetic_presets()
    assert "HBG1_Activation_SickleCell" in presets
    assert "MYC_Silencing_Oncology" in presets


def test_api_promoter_curve():
    pts = get_promoter_curve(gene_symbol="HBG1", effector_key="dcas9_vpr", step_bp=50)
    assert len(pts) > 10
    assert pts[0]["distance_from_tss_bp"] == -600


def test_api_batch_screen_and_primer_qc():
    from geneweaver.api.app import BatchScreenRequest, batch_screen_endpoint

    g_clean = "GAGTCCGAGCAGAAGAAGAA"
    g_noisy = "CTAACAGTTGCTTTTATCAC"
    off_a = "A" + g_noisy[1:] + "AGG"
    dna = f"ACGTACGT{g_clean}AGGTTTTTTTT{g_noisy}AGG{off_a}{off_a}"

    req = BatchScreenRequest(
        guides=[g_noisy, g_clean],
        target_dna_sequence=dna,
        chromosome_name="chr1",
        max_mismatches=2,
        nuclease_id="sp_cas9",
    )
    res = batch_screen_endpoint(req)
    assert res["top_lead"]["guide_seq"] == g_clean
    assert len(res["results"]) == 2
    assert res["results"][0]["rank"] == 1

    p_req = PrimerRequest(
        chromosome="chr1",
        cut_position=1000,
        locus_sequence="GAGTCCGAGCAGAAGAAGAATGG",
        flanking_upstream="ACGTACGTACGTGCATGCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG",
        flanking_downstream="TTGCAACGTACGTACGATCGATCGTAGCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGAT",
    )
    p_res = generate_primers(p_req)
    assert p_res["flanking_source"] == "Genomic FASTA"
    assert "tm_delta_c" in p_res
    assert "self_dimer_risk" in p_res
    assert "primer_quality_tier" in p_res


def test_api_multiplex_endpoints():
    from geneweaver.api.app import (
        MultiplexAnalyzeRequest,
        MultiplexTargetItem,
        analyze_multiplex_endpoint,
        list_multiplex_cocktails,
    )

    cocktails = list_multiplex_cocktails()
    assert "cart_triple_ko" in cocktails
    assert "hbf_dual_reactivation" in cocktails

    req_dsb = MultiplexAnalyzeRequest(
        targets=[
            MultiplexTargetItem(label="TRAC", guide_seq="AGAGTCTCTCAGCTGGTACA", chromosome="chr14", cut_pos=22547540),
            MultiplexTargetItem(label="B2M", guide_seq="GGCCACGGAGCGAGACATCT", chromosome="chr15", cut_pos=44711560),
        ],
        nuclease_id="hifi_cas9",
        is_dsb_nuclease=True,
    )
    res_dsb = analyze_multiplex_endpoint(req_dsb)
    assert res_dsb["guide_count"] == 2
    assert res_dsb["translocation_risk_index"] > 0

    req_free = MultiplexAnalyzeRequest(
        targets=req_dsb.targets,
        nuclease_id="hifi_cas9",
        is_dsb_nuclease=False,
    )
    res_free = analyze_multiplex_endpoint(req_free)
    assert res_free["overall_safety_score"] > res_dsb["overall_safety_score"]


def test_api_guides_tile_endpoint():
    from geneweaver.api.app import GuideTileRequest, tile_guides_endpoint
    from geneweaver.biology.gene_search import GENE_DATABASE

    req = GuideTileRequest(
        target_dna_sequence=GENE_DATABASE["HBB"].target_exon_sequence,
        target_name="HBB Exon 1",
        nuclease_id="sp_cas9",
        max_candidates=10,
        require_cloning_clean=True,
    )
    res = tile_guides_endpoint(req)
    assert res["target_name"] == "HBB Exon 1"
    assert res["total_pams_found"] > 0
    assert len(res["candidates"]) >= 1
    assert res["top_lead"]["cloning_compatible"] is True


def test_api_hdr_design_and_delivery_defaults():
    from geneweaver.api.app import (
        DeliverySimRequest,
        HDRDesignRequest,
        design_hdr_endpoint,
        list_hdr_presets,
        simulate_delivery_endpoint,
    )
    from geneweaver.biology.delivery_sim import CELL_TYPE_PROFILES, DELIVERY_MODALITIES

    # Canonical defaults must match profile keys directly
    d_req = DeliverySimRequest()
    assert d_req.cell_type in CELL_TYPE_PROFILES
    assert d_req.delivery_modality in DELIVERY_MODALITIES
    d_res = simulate_delivery_endpoint(d_req)
    assert d_res["fda_ind_feasibility_score"] > 0

    presets = list_hdr_presets()
    assert "hbb_sickle_correction" in presets
    assert "ecori_rflp_tag" in presets

    eco = presets["ecori_rflp_tag"]
    h_req = HDRDesignRequest(
        target_context_dna=str(eco["context_dna"]),
        cut_index=int(eco["cut_index"]),
        edit_type="INSERTION",
        desired_sequence="GAATTC",
        edit_offset_from_cut=0,
        donor_format="ASYMMETRIC_SSODN",
        silent_pam_block=True,
        reading_frame_offset=None,
    )
    h_res = design_hdr_endpoint(h_req)
    assert h_res["payload_seq"] == "GAATTC"
    assert h_res["re_cut_risk_prevented"] is True
    assert any(d["enzyme"] == "EcoRI" and d["change_type"] == "GAINED" for d in h_res["diagnostic_enzymes"])


def test_api_cloning_base_recommend_and_nuclease_on_target():
    from geneweaver.api.app import (
        BaseEditRecommendRequest,
        CloningOligoRequest,
        OnTargetRequest,
        PrimeEditRequest,
        design_cloning_oligos_endpoint,
        design_pegrna_endpoint,
        get_on_target_score,
        list_cloning_vectors,
        recommend_base_editor_endpoint,
    )

    # Nuclease-aware on-target scoring for 23-nt Cas12a
    ot_c12 = get_on_target_score(OnTargetRequest(
        guide_sequence="GAGTCCGAGCAGAAGAAGAATTT",
        pam_motif="TTTV",
        nuclease_id="cas12a_cpf1",
    ))
    assert ot_c12["nuclease_id"] == "cas12a_cpf1"
    assert ot_c12["tier"] != "INVALID"

    # Base editor recommender endpoint (pos 5 C with pos 7 bystander C -> YE1-BE4max wins cleanly)
    rec = recommend_base_editor_endpoint(BaseEditRecommendRequest(
        protospacer_sequence="GAGTCTCAGAGAAGAAGAAG",
        target_position=5,
        reading_frame_offset=0,
    ))
    assert rec["best_editor_id"] == "ye1_be4max"
    assert len(rec["comparisons"]) == 3

    # epegRNA + PE3 endpoint
    peg = design_pegrna_endpoint(PrimeEditRequest(
        target_guide="GAGTCCGAGCAGAAGAAGAA",
        edit_type="SUBSTITUTION",
        edit_offset_from_nick=4,
        desired_sequence="T",
        pe_system="PE3",
        epeg_motif="EVOPREQ1",
    ))
    assert peg["pe_system"] == "PE3"
    assert peg["epeg_motif"] == "EVOPREQ1"
    assert len(peg["nicking_sgrnas"]) >= 1

    # Cloning vectors & oligo design endpoint
    vecs = list_cloning_vectors()
    assert "lenticrisprv2_bsmbi" in vecs
    ol_res = design_cloning_oligos_endpoint(CloningOligoRequest(
        guide_sequence="CTAACAGTTGCTTTTATCAC",
        vector_id="lenticrisprv2_bsmbi",
        nuclease_id="sp_cas9",
        rnp_reactions=4,
    ))
    assert ol_res["u6_5prime_g_prepended"] is True
    assert ol_res["sense_oligo_5to3"].startswith("CACCG")
    assert ol_res["rnp_formulation"]["cas_protein_ul"] > 0


def test_api_rna_fold_and_allele_guide_design():
    from geneweaver.api.app import (
        AlleleGuideDesignRequest,
        RNAFoldRequest,
        design_allele_guides_endpoint,
        list_allele_windows_endpoint,
        rna_fold_endpoint,
    )

    fold_res = rna_fold_endpoint(RNAFoldRequest(
        guide_sequence="GCGCGCGCAAAAGCGCGCGC",
        nuclease_id="sp_cas9",
        suggest_rescues=True,
    ))
    assert fold_res["spacer_self_delta_g"] <= -8.0
    assert len(fold_res["dot_bracket_spacer"]) == 20
    assert len(fold_res["rescue_suggestions"]) >= 1

    windows = list_allele_windows_endpoint()
    assert "BRAF_rs113488022_V600E" in windows
    braf = windows["BRAF_rs113488022_V600E"]
    al_res = design_allele_guides_endpoint(AlleleGuideDesignRequest(
        reference_dna_window=braf["ref_dna"],
        snp_index=braf["snp_index"],
        ref_base=braf["ref_base"],
        alt_base=braf["alt_base"],
        variant_label=braf["label"],
        nuclease_ids=["sp_cas9", "hifi_cas9", "spry_cas9"],
        max_candidates=8,
    ))
    assert al_res["total_candidates_evaluated"] >= 3
    assert len(al_res["candidates"]) >= 1







