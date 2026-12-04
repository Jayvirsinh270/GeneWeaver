"""
Unit Tests for Batch Multi-Guide Genome Screening & Shared CFD Hit Scoring.
"""

from pathlib import Path
from geneweaver.biology.batch_screener import screen_guides_batch
from geneweaver.biology.cfd import score_hit_cfd


def test_score_hit_cfd_variants():
    guide = "GAGTCCGAGCAGAAGAAGAA"
    # Exact match with canonical AGG PAM -> 1.0
    assert score_hit_cfd(guide, guide + "AGG", pam_len=3, mismatches=0) == 1.0
    # High-fidelity nuclease suppresses mismatched off-targets
    std_off = score_hit_cfd(guide, "A" + guide[1:] + "AGG", pam_len=3, mismatches=1, nuclease_id="sp_cas9")
    hf_off = score_hit_cfd(guide, "A" + guide[1:] + "AGG", pam_len=3, mismatches=1, nuclease_id="sp_cas9_hf1")
    assert 0.0 < hf_off < std_off

    # 5' Cas12a PAM orientation
    g23 = "AAACCCGGGTTTAAACCCGGGTT"
    c12_score = score_hit_cfd(g23, "TTTA" + g23, pam_len=4, mismatches=0, nuclease_id="cas12a_cpf1", pam_orientation="5_PRIME")
    assert c12_score == 1.0

    # 1-nt DNA bulge hit applies bulge scaling
    bulge_score = score_hit_cfd(
        guide,
        guide[:5] + "A" + guide[5:] + "AGG",
        pam_len=3,
        mismatches=1,
        bulge_type="DNA_BULGE",
    )
    assert 0.0 < bulge_score < 1.0


def test_batch_screener_ranks_clean_guide_above_offtarget_heavy_guide():
    clean_guide = "GAGTCCGAGCAGAAGAAGAA"
    noisy_guide = "CTAACAGTTGCTTTTATCAC"

    # Build a genome with 1 exact target for clean_guide and 4 high-risk 1-mm off-targets for noisy_guide
    off_a = "A" + noisy_guide[1:] + "AGG"
    off_b = "T" + noisy_guide[1:] + "CGG"
    seq = (
        "ACGT" * 20
        + clean_guide + "AGG"
        + "TTTT" * 15
        + noisy_guide + "AGG"
        + ("CCCC" * 10 + off_a) * 2
        + ("AAAA" * 10 + off_b) * 2
    )

    report = screen_guides_batch(
        guides=[noisy_guide, clean_guide, clean_guide, "INVALID_SHORT"],
        sequence=seq,
        pam_motif="NGG",
        max_mismatches=2,
        nuclease_id="sp_cas9",
    )

    assert len(report.results) == 2
    assert "INVALID_SHORT" in report.rejected_guides
    assert report.top_lead is not None
    assert report.top_lead.guide_seq == clean_guide
    assert report.results[0].rank == 1
    assert report.results[1].rank == 2
    assert report.results[0].genome_specificity_index > report.results[1].genome_specificity_index
    assert report.results[1].high_risk_off_targets >= 4


def test_batch_screener_fasta_stream_and_cas12a(tmp_path: Path):
    g23_a = "GAGTCCGAGCAGAAGAAGAAGAA"
    g23_b = "CCTGCAGGCTCCACGGGTCCAAA"
    fasta = tmp_path / "batch_test.fa"
    fasta.write_text(
        f">chr1\n{'AAAA' * 25}TTTA{g23_a}{'CCCC' * 25}TTTC{g23_b}{'GGGG' * 25}\n",
        encoding="utf-8",
    )

    report = screen_guides_batch(
        guides=[g23_a, g23_b],
        fasta_path=str(fasta),
        pam_motif="TTTV",
        max_mismatches=2,
        nuclease_id="cas12a_cpf1",
    )
    assert report.nuclease_id == "cas12a_cpf1"
    assert report.total_bp_scanned > 200
    assert len(report.results) == 2
    assert all(r.exact_on_target_hits == 1 for r in report.results)
