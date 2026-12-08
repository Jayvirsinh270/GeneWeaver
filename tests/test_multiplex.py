"""
Unit Tests for Multiplex CRISPR Compatibility, Interference & Chromosomal Translocation Analyzer.
"""

import pytest
from geneweaver.biology.multiplex import (
    MultiplexTargetInput,
    analyze_multiplex_panel,
    get_multiplex_clinical_cocktails,
)


def test_multiplex_cart_triple_ko_dsb_vs_dsb_free():
    cocktails = get_multiplex_clinical_cocktails()
    cart = cocktails["cart_triple_ko"]
    targets = [MultiplexTargetInput(**t) for t in cart["targets"]]

    dsb_rep = analyze_multiplex_panel(targets, nuclease_id="hifi_cas9", is_dsb_nuclease=True)
    free_rep = analyze_multiplex_panel(targets, nuclease_id="hifi_cas9", is_dsb_nuclease=False)

    assert dsb_rep.guide_count == 3
    assert len(dsb_rep.pairwise_risks) == 3
    assert len(dsb_rep.pairwise_matrix) == 3
    assert dsb_rep.translocation_risk_index > free_rep.translocation_risk_index
    assert free_rep.overall_safety_score > dsb_rep.overall_safety_score
    assert all(pr.interaction_type == "INTER_TRANSLOCATION" for pr in dsb_rep.pairwise_risks)


def test_multiplex_steric_collision_and_heterodimer_detection():
    g1 = "GAGTCCGAGCAGAAGAAGAA"
    # Embed 10-nt reverse complement of g1 inside g2 and place within 25 bp on same chrom
    g2 = "TTCTTCTTCTGCAAAAAAAA"
    targets = [
        MultiplexTargetInput(label="SiteA", guide_seq=g1, chromosome="chr11", cut_pos=5227000),
        MultiplexTargetInput(label="SiteB", guide_seq=g2, chromosome="chr11", cut_pos=5227025),
    ]
    rep = analyze_multiplex_panel(targets, nuclease_id="sp_cas9", is_dsb_nuclease=True)
    pr = rep.pairwise_risks[0]
    assert pr.interaction_type == "STERIC_COLLISION"
    assert pr.steric_distance_bp == 25
    assert pr.dimer_complementarity_bp >= 7
    assert pr.risk_tier == "HIGH_RISK"
    assert any("footprint" in m.lower() or "60 bp" in m for m in rep.mitigation_recommendations)
    assert any("complementarity" in m.lower() for m in rep.mitigation_recommendations)


def test_multiplex_aav_payload_and_validation():
    t1 = MultiplexTargetInput(label="G1", guide_seq="GAGTCCGAGCAGAAGAAGAA", chromosome="chr1", cut_pos=100)
    t2 = MultiplexTargetInput(label="G2", guide_seq="CTAACAGTTGCTTTTATCAC", chromosome="chr2", cut_pos=200)

    rep_sp = analyze_multiplex_panel([t1, t2], nuclease_id="sp_cas9", is_dsb_nuclease=True)
    rep_mini = analyze_multiplex_panel([t1, t2], nuclease_id="cas_mini", is_dsb_nuclease=True)
    assert rep_sp.aav_packaging_feasible is False
    assert rep_mini.aav_packaging_feasible is True

    with pytest.raises(ValueError):
        analyze_multiplex_panel([t1], nuclease_id="sp_cas9")
    with pytest.raises(ValueError):
        analyze_multiplex_panel([t1, MultiplexTargetInput(label="Bad", guide_seq="ACGT")], nuclease_id="sp_cas9")
