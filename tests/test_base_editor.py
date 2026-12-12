"""
Unit test suite for Base Editing (CBE / ABE) & Prime Editing (pegRNA) module.
"""

import pytest
from geneweaver.biology.base_editor import (
    get_supported_base_editors,
    simulate_base_editing,
    design_pegrna,
    BASE_EDITOR_REGISTRY
)


def test_supported_base_editors():
    editors = get_supported_base_editors()
    assert "be4max" in editors
    assert "ancbe4max" in editors
    assert "abe8e" in editors
    assert "abe7_10" in editors

    be4 = editors["be4max"]
    assert be4.editor_type == "CBE"
    assert be4.target_base == "C"
    assert be4.product_base == "T"
    assert be4.deamination_window == (4, 8)


def test_simulate_cbe_clean_edit():
    # Protospacer with only 1 'C' in the editing window (pos 4-8):
    # pos 1-3: GAG, pos 4-8: T C T T T (pos 5 is 'C', pos 4,6,7,8 are not C)
    proto = "GAGTCTTTGAGAAGAAGAAG"
    res = simulate_base_editing(proto, target_pos=5, editor_id="be4max")

    assert res.target_position == 5
    assert res.target_base == "C"
    assert res.converted_base == "T"
    assert res.is_target_in_window is True
    assert res.bystander_count == 0
    assert res.bystander_risk_tier == "CLEAN_EDIT_NO_BYSTANDERS"
    assert res.product_purity_score_pct >= 90.0
    assert res.edited_protospacer[4] == "T"


def test_simulate_cbe_bystander_edit():
    # Protospacer with multiple C's in window: pos 4 is C, pos 6 is C
    # pos 1-3: GAG, pos 4: C, pos 5: T, pos 6: C, pos 7: A, pos 8: G
    proto = "GAGCTCGGTAGAAGAAGAAG"
    res = simulate_base_editing(proto, target_pos=4, editor_id="be4max")

    assert res.target_position == 4
    assert res.is_target_in_window is True
    assert res.bystander_count >= 1
    assert res.bystander_risk_tier in ["MODERATE_BYSTANDER_RISK", "HIGH_BYSTANDER_RISK"]
    assert len(res.all_possible_alleles) >= 2


def test_simulate_abe_editing():
    # ABE8e converts A -> G
    # Let target be pos 6
    proto = "GAGTCAGCAGAAGAAGAAGA"
    res = simulate_base_editing(proto, target_pos=6, editor_id="abe8e")

    assert res.editor_type == "ABE"
    assert res.converted_base == "G"
    assert res.predicted_on_target_efficiency_pct > 70.0


def test_pegrna_design():
    spacer = "GAGTCCGAGCAGAAGAAGAA"
    design = design_pegrna(
        target_guide=spacer,
        edit_type="SUBSTITUTION",
        edit_offset_from_nick=4,
        desired_sequence="T",
        pbs_length=13
    )

    assert design.spacer_seq_20nt == spacer
    assert len(design.pbs_seq) == 13
    assert len(design.scaffold_seq) > 50
    assert design.composite_pegrna_seq.startswith(spacer)
    assert design.feasibility_score > 0
    assert design.feasibility_tier in ["OPTIMAL", "MODERATE", "CHALLENGING"]
    assert len(design.recommendations) > 0


def test_narrow_base_editors_recommender_and_codon_impact():
    from geneweaver.biology.base_editor import recommend_best_base_editor

    editors = get_supported_base_editors()
    assert "ye1_be4max" in editors
    assert "abe8e_v106w" in editors

    # Target C at pos 5 with bystander C at pos 7 -> YE1-BE4max (5-6) avoids pos 7 bystander!
    proto = "GAGTCTCAGAGAAGAAGAAG"
    ye1_res = simulate_base_editing(proto, target_pos=5, editor_id="ye1_be4max", reading_frame_offset=0)
    be4_res = simulate_base_editing(proto, target_pos=5, editor_id="be4max", reading_frame_offset=0)
    anc_res = simulate_base_editing(proto, target_pos=5, editor_id="ancbe4max", reading_frame_offset=0)
    assert ye1_res.bystander_count == 0
    assert be4_res.bystander_count == 1
    assert anc_res.bystander_count == 1
    assert ye1_res.product_purity_score_pct > be4_res.product_purity_score_pct
    assert len(ye1_res.codon_impacts) >= 1

    rec = recommend_best_base_editor(proto, target_pos=5, reading_frame_offset=0)
    assert rec.best_editor_id == "ye1_be4max"
    assert len(rec.comparisons) == 3

    # Non-C/A target returns graceful guidance
    rec_g = recommend_best_base_editor(proto, target_pos=1)  # G
    assert rec_g.best_editor_id is None


def test_pe3_epeg_stabilized_pegrna_and_nicking_guides():
    spacer = "GAGTCCGAGCAGAAGAAGAA"
    # Downstream DNA containing a reverse-strand NGG PAM ('CC' on forward strand) around +50 bp
    downstream = (
        "GACGTACTGACGTACGTACTGGATCGATCGACTAGCTAGCATG"
        "CCATGGCTAGCTAGCATCGATCGTAGCATCGATCGACTAGCTAG"
    )
    epeg = design_pegrna(
        target_guide=spacer,
        edit_type="INSERTION",
        edit_offset_from_nick=4,
        desired_sequence="GAATTC",
        flanking_downstream_dna=downstream,
        pbs_length=13,
        pe_system="PE3",
        epeg_motif="EVOPREQ1",
    )
    assert epeg.pe_system == "PE3"
    assert epeg.epeg_motif == "EVOPREQ1"
    assert epeg.epeg_motif_seq in epeg.composite_pegrna_seq
    assert len(epeg.nicking_sgrnas) >= 1
    assert epeg.nicking_sgrnas[0].strand == "(-)"

    # DELETION edit should omit deleted bases from RTT
    peg_del = design_pegrna(
        target_guide=spacer,
        edit_type="DELETION",
        edit_offset_from_nick=2,
        desired_sequence="ACG",
        flanking_downstream_dna=downstream,
        pbs_length=13,
        pe_system="PE4max",
        epeg_motif="TMPKNOT",
    )
    assert "DELETION: 3 bp" in peg_del.intended_mutation
    assert peg_del.epeg_motif == "TMPKNOT"
