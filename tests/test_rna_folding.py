"""
Unit tests for sgRNA Secondary Structure, MFE Folding & Scaffold Integrity Engine.
"""

import pytest

from geneweaver.biology.rna_folding import (
    NUCLEASE_SCAFFOLD_PROFILES,
    predict_sgrna_folding,
)


def test_clean_guide_optimal_folding():
    # Low internal complementarity guide should have high seed accessibility & integrity
    rep = predict_sgrna_folding("GAGTCCGAGCAGAAGAAGAA", nuclease_id="sp_cas9")
    assert rep.nuclease_id == "sp_cas9"
    assert len(rep.dot_bracket_spacer) == 20
    assert rep.structural_integrity_score >= 70.0
    assert rep.seed_accessibility_pct >= 60.0
    assert rep.scaffold_integrity_pct > 50.0


def test_palindromic_hairpin_triggers_warnings_and_rescues():
    # Strong 8-bp GC-rich inverted repeat inside the spacer forms a tight hairpin
    hairpin_guide = "GCGCGCGCAAAAGCGCGCGC"
    rep = predict_sgrna_folding(hairpin_guide, nuclease_id="sp_cas9", suggest_rescues=True)

    assert rep.spacer_self_delta_g <= -8.0
    assert rep.max_stem_length >= 5
    assert rep.structural_integrity_score < 78.0
    assert rep.folding_tier in ("MODERATE_HAIRPIN", "SEVERE_MISFOLD")
    assert len(rep.warnings) >= 1
    assert len(rep.rescue_suggestions) >= 1
    best_rescue = rep.rescue_suggestions[0]
    assert best_rescue.new_structural_score > rep.structural_integrity_score
    # Seed region (positions 11-20) remains untouched by distal 5' rescue
    assert best_rescue.mutated_guide_dna[10:] == hairpin_guide[10:]


def test_cas12a_5prime_direct_repeat_folding():
    rep = predict_sgrna_folding("GAGTCCGAGCAGAAGAAGAATTT", nuclease_id="cas12a_cpf1")
    assert rep.nuclease_id == "cas12a_cpf1"
    assert "Direct-Repeat" in rep.scaffold_name
    # For 5' PAM nuclease, scaffold precedes spacer
    assert rep.scaffold_range[0] == 0
    assert rep.spacer_range[0] == len(NUCLEASE_SCAFFOLD_PROFILES["cas12a_cpf1"]["scaffold_rna"])
    assert len(rep.dot_bracket_spacer) == 23


def test_short_invalid_guide_raises_value_error():
    with pytest.raises(ValueError):
        predict_sgrna_folding("ACGTACGT", nuclease_id="sp_cas9")
