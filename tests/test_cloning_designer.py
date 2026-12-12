"""
Unit tests for the Wet-Lab sgRNA Cloning Oligo & RNP Formulation Architect.
"""

import pytest
from geneweaver.biology.cloning_designer import (
    calculate_rnp_formulation,
    design_cloning_oligos,
    design_cloning_oligos_batch,
    get_supported_cloning_vectors,
)


def test_supported_cloning_vectors():
    vecs = get_supported_cloning_vectors()
    assert "lenticrisprv2_bsmbi" in vecs
    assert "px330_bbsi" in vecs
    assert "pu6_pegrna_bsai" in vecs
    assert "cas12a_py010_bsmbi" in vecs
    assert "t7_ivt_rnp" in vecs


def test_u6_5prime_g_rule_with_and_without_leading_g():
    # Starts with G -> should NOT prepend duplicate G
    g_start = "GAGTCCGAGCAGAAGAAGAA"
    res_g = design_cloning_oligos(g_start, vector_id="lenticrisprv2_bsmbi", nuclease_id="sp_cas9")
    assert res_g.u6_5prime_g_prepended is False
    assert res_g.sense_oligo_5to3 == f"CACC{g_start}"
    assert res_g.sense_length_nt == 24
    assert res_g.cloning_compatible is True

    # Starts with C -> SHOULD prepend 5'-G on sense and 3'-C on antisense
    c_start = "CTAACAGTTGCTTTTATCAC"
    res_c = design_cloning_oligos(c_start, vector_id="px330_bbsi", nuclease_id="sp_cas9")
    assert res_c.u6_5prime_g_prepended is True
    assert res_c.sense_oligo_5to3 == f"CACCG{c_start}"
    assert res_c.antisense_oligo_5to3.startswith("AAAC")
    assert res_c.antisense_oligo_5to3.endswith("C")
    assert res_c.sense_length_nt == 25
    assert res_c.antisense_length_nt == 25


def test_internal_restriction_site_and_pol3_terminator_warnings():
    # Contains BsmBI (CGTCTC) and TTTT terminator
    bad_guide = "GACGTCTCAGATTTTTAGAA"
    res = design_cloning_oligos(bad_guide, vector_id="lenticrisprv2_bsmbi", nuclease_id="sp_cas9")
    assert res.cloning_compatible is False
    assert any("BsmBI" in w for w in res.warnings)
    assert any("TTTT" in w for w in res.warnings)


def test_cas12a_and_t7_ivt_templates():
    cas12_guide = "AAGTCCGAGCAGAAGAAGAAGAA"  # 23 nt
    res_c12 = design_cloning_oligos(cas12_guide, vector_id="cas12a_py010_bsmbi", nuclease_id="cas12a_cpf1")
    assert res_c12.sense_oligo_5to3.startswith("AGAT")
    assert res_c12.sense_oligo_5to3.endswith("TTTTT")
    assert res_c12.full_crrna_transcript_5to3.startswith("TAATTTCTACTCTTGTAGAT")

    res_t7 = design_cloning_oligos("GAGTCCGAGCAGAAGAAGAA", vector_id="t7_ivt_rnp", nuclease_id="sp_cas9")
    assert res_t7.sense_oligo_5to3.startswith("TAATACGACTCACTATAGG")
    assert "GTTTTAGAGCTAGAAATAGC" in res_t7.sense_oligo_5to3


def test_batch_design_and_rnp_stoichiometry():
    batch = design_cloning_oligos_batch(
        ["GAGTCCGAGCAGAAGAAGAA", "CTAACAGTTGCTTTTATCAC", "GAGTCCGAGCAGAAGAAGAA"],
        vector_id="lenticrisprv2_bsmbi",
    )
    assert len(batch) == 2

    rnp = calculate_rnp_formulation(
        nuclease_id="sp_cas9",
        reaction_count=4,
        cas_pmol_per_rxn=20.0,
        molar_ratio_sgrna_to_cas=1.5,
        cas_stock_um=20.0,
        sgrna_stock_um=100.0,
        overage_pct=10.0,
    )
    assert rnp.reaction_count == 4
    assert rnp.cas_protein_ul == pytest.approx(4.4, abs=0.05)
    assert rnp.sgrna_ul == pytest.approx(1.32, abs=0.05)
    assert rnp.total_mix_ul >= 44.0
    assert rnp.cas_mass_ug > 0
    assert len(rnp.assembly_protocol) == 4
