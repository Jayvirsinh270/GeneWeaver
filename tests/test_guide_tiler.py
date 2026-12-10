"""
Unit Tests for Whole-Gene sgRNA Library Tiler & Golden-Gate Cloning QC.
"""

import pytest
from geneweaver.biology.gene_search import GENE_DATABASE
from geneweaver.biology.guide_tiler import tile_gene_entry, tile_sequence_sgrnas


def test_tile_gene_entry_ranks_both_strands_and_frameshift():
    rep = tile_gene_entry(GENE_DATABASE["HBB"], nuclease_id="sp_cas9", max_candidates=15)
    assert rep.sequence_length_bp == len(GENE_DATABASE["HBB"].target_exon_sequence)
    assert rep.total_pams_found > 0
    assert len(rep.candidates) >= 3
    assert rep.top_lead is not None
    assert rep.candidates[0].rank == 1
    assert rep.candidates[0].therapeutic_score >= rep.candidates[-1].therapeutic_score
    strands = {c.strand for c in rep.candidates}
    assert "(+)" in strands or "(-)" in strands
    assert all(0.0 <= c.frameshift_pct <= 100.0 for c in rep.candidates)


def test_tiler_detects_golden_gate_cloning_hazards():
    # Embed one guide with BsmBI site (CGTCTC) and one clean guide
    hazard_g = "AAACGTCTCGGGAAACCCAT"
    clean_g = "GAGTCCGAGCAGAAGAAGAA"
    seq = f"ACGTACGTACGT{hazard_g}AGGTTTTACGTACGTACGT{clean_g}AGGACGTACGTACGT"

    rep_all = tile_sequence_sgrnas(seq, target_name="CloningQC", require_cloning_clean=False)
    haz = next((c for c in rep_all.candidates if c.guide_seq == hazard_g), None)
    cln = next((c for c in rep_all.candidates if c.guide_seq == clean_g), None)
    assert haz is not None
    assert haz.cloning_compatible is False
    assert any("BsmBI" in h for h in haz.cloning_hazards)
    assert cln is not None
    assert cln.cloning_compatible is True

    rep_clean = tile_sequence_sgrnas(seq, target_name="CloningQC", require_cloning_clean=True)
    assert all(c.cloning_compatible for c in rep_clean.candidates)
    assert all(c.guide_seq != hazard_g for c in rep_clean.candidates)


def test_tiler_supports_cas12a_and_rejects_short_sequence():
    g23 = "GAGTCCGAGCAGAAGAAGAAGAA"
    seq = f"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
    seq_cas12 = f"{seq[:40]}TTTA{g23}{seq[40:]}"
    rep = tile_sequence_sgrnas(seq_cas12, target_name="Cas12aTest", nuclease_id="cas12a_cpf1", max_candidates=10)
    assert rep.nuclease_id == "cas12a_cpf1"
    assert any(c.guide_seq == g23 for c in rep.candidates)

    with pytest.raises(ValueError):
        tile_sequence_sgrnas("ACGTACGT")
