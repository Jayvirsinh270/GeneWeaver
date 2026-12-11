"""
Unit Tests for HDR Knock-In Donor & Silent PAM-Shield Designer (`hdr_designer.py`).
"""

import pytest

from geneweaver.biology.hdr_designer import (
    CODON_TABLE,
    design_hdr_donor,
    get_clinical_hdr_benchmarks,
)


def test_hdr_asymmetric_ssodn_with_silent_pam_shield():
    benchmarks = get_clinical_hdr_benchmarks()
    hbb = benchmarks["hbb_sickle_correction"]
    res = design_hdr_donor(
        target_context_dna=str(hbb["context_dna"]),
        cut_index=int(hbb["cut_index"]),
        edit_type="SUBSTITUTION",
        desired_sequence="A",
        edit_offset_from_cut=int(hbb["edit_offset"]),
        donor_format="ASYMMETRIC_SSODN",
        pam_motif="NGG",
        silent_pam_block=True,
        reading_frame_offset=0,
    )
    assert res.donor_format == "ASYMMETRIC_SSODN"
    assert len(res.left_arm_seq) <= 36
    assert len(res.right_arm_seq) <= 91
    assert res.total_donor_length_bp == len(res.full_donor_seq)
    assert len(res.antisense_donor_seq) == res.total_donor_length_bp
    assert res.re_cut_risk_prevented is True
    assert res.predicted_hdr_efficiency_pct >= 30.0
    if res.silent_mutation.applied and res.silent_mutation.original_codon:
        assert (
            CODON_TABLE[res.silent_mutation.original_codon]
            == CODON_TABLE[res.silent_mutation.mutated_codon]
        )


def test_hdr_ecori_insertion_detects_rflp_gain():
    benchmarks = get_clinical_hdr_benchmarks()
    eco = benchmarks["ecori_rflp_tag"]
    res = design_hdr_donor(
        target_context_dna=str(eco["context_dna"]),
        cut_index=int(eco["cut_index"]),
        edit_type="INSERTION",
        desired_sequence="GAATTC",
        edit_offset_from_cut=0,
        donor_format="SYMMETRIC_SSODN",
        silent_pam_block=True,
        reading_frame_offset=None,
    )
    assert res.payload_seq == "GAATTC"
    assert res.silent_mutation.applied is True
    assert res.re_cut_risk_prevented is True
    gained = {d.enzyme: d for d in res.diagnostic_enzymes if d.change_type == "GAINED"}
    assert "EcoRI" in gained
    assert gained["EcoRI"].hdr_count > gained["EcoRI"].wt_count


def test_hdr_distance_decay_and_deletion_mode():
    ctx = "ACGT" * 45
    near_res = design_hdr_donor(
        target_context_dna=ctx,
        cut_index=90,
        edit_type="SUBSTITUTION",
        desired_sequence="TT",
        edit_offset_from_cut=1,
        donor_format="SYMMETRIC_SSODN",
        silent_pam_block=False,
    )
    far_res = design_hdr_donor(
        target_context_dna=ctx,
        cut_index=90,
        edit_type="SUBSTITUTION",
        desired_sequence="TT",
        edit_offset_from_cut=16,
        donor_format="SYMMETRIC_SSODN",
        silent_pam_block=False,
    )
    assert near_res.predicted_hdr_efficiency_pct > far_res.predicted_hdr_efficiency_pct

    del_res = design_hdr_donor(
        target_context_dna=ctx,
        cut_index=90,
        edit_type="DELETION",
        delete_length=6,
        edit_offset_from_cut=-3,
        donor_format="DSDNA_CASSETTE",
    )
    assert del_res.edit_type == "DELETION"
    assert del_res.payload_seq == ""
    assert "dsDNA" in del_res.synthesis_modality


def test_hdr_validation_errors():
    with pytest.raises(ValueError):
        design_hdr_donor("ACGTACGT", cut_index=4)
    with pytest.raises(ValueError):
        design_hdr_donor("ACGT" * 20, cut_index=2)
    with pytest.raises(ValueError):
        design_hdr_donor("ACGT" * 20, cut_index=40, edit_type="UNKNOWN")
