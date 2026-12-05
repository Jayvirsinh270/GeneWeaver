"""
Unit, API, and Web UI tests for GeneWeaver's Post-Cut NHEJ/MMEJ Repair Predictor
and Wet-Lab Amplicon Sequencing (.fastq / .fastq.gz) Validator.
"""

import base64
import gzip
from pathlib import Path
import pytest
from fastapi import HTTPException
from streamlit.testing.v1 import AppTest

from geneweaver.api.app import (
    FastqAnalyzeRequest,
    IndelPredictRequest,
    analyze_fastq_endpoint,
    predict_repair_endpoint,
    root,
)
from geneweaver.biology.fastq_analyzer import (
    analyze_amplicon_reads,
    generate_demo_fastq_text,
    parse_fastq_records,
)
from geneweaver.biology.indel_predictor import (
    predict_repair_outcomes,
    resolve_locus_repair_context,
)
from geneweaver.parser.bit_encoder import get_reverse_complement

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "geneweaver" / "web" / "app.py")


def test_mmej_microhomology_detection_and_probability_normalization():
    # Cut at index 32 flanked closely by identical 'GGCC' 4-bp repeats across the DSB
    mmej_context = "CTGACTGATCGATCAGTAGCTACGGCCATGACTACGGCCGTACGATCGATCGACTAGCATCG"
    res = predict_repair_outcomes(
        target_context_dna=mmej_context,
        cut_index=32,
        cut_geometry="BLUNT",
    )

    assert pytest.approx(res.frameshift_pct + res.in_frame_pct, abs=0.1) == 100.0
    assert pytest.approx(res.mmej_share_pct + res.nhej_share_pct, abs=0.1) == 100.0
    assert res.mmej_share_pct > 20.0
    assert len(res.top_events) > 5

    mh_events = [ev for ev in res.top_events if ev.pathway == "MMEJ" and ev.microhomology_len >= 4]
    assert mh_events, "Expected 4-nt GGCC microhomology deletion event in top predicted alleles"
    assert mh_events[0].indel_size < 0


def test_templated_plus_one_t_vs_g_bias_and_cut_geometry():
    # Position cut_index - 1 == 'T' promotes higher +1 insertion share than 'G'
    base_left = "ACTGACTGACTGACTGACTG"
    base_right = "GCATGCATGCATGCATGCAT"
    res_t = predict_repair_outcomes(base_left + "T" + base_right, cut_index=21, cut_geometry="BLUNT")
    res_g = predict_repair_outcomes(base_left + "G" + base_right, cut_index=21, cut_geometry="BLUNT")

    plus1_t = res_t.indel_spectrum.get(1, 0.0)
    plus1_g = res_g.indel_spectrum.get(1, 0.0)
    assert plus1_t > plus1_g

    # Staggered Cas12a geometry reduces the blunt +1 insertion spike relative to SpCas9 blunt cleavage
    res_stagger = predict_repair_outcomes(base_left + "T" + base_right, cut_index=21, cut_geometry="STAGGERED_5NT_OVERHANG")
    assert res_stagger.indel_spectrum.get(1, 0.0) < plus1_t


def test_resolve_locus_repair_context_with_real_fasta(tmp_path):
    fasta = tmp_path / "chr_test.fa"
    up = "A" * 40
    locus = "GAGTCCGAGCAGAAGAAGAAGGG"
    dn = "C" * 40
    fasta.write_text(f">chr1\n{up}{locus}{dn}\n", encoding="utf-8")

    ctx, cut_idx, source = resolve_locus_repair_context(
        guide_seq="GAGTCCGAGCAGAAGAAGAA",
        pam_seq="NGG",
        fasta_path=str(fasta),
        chrom_name="chr1",
        cut_pos=40,
        locus_seq=locus,
        coord_offset=0,
        flank_bp=30,
    )
    assert "FASTA Locus" in source
    assert locus in ctx
    assert 30 < cut_idx < len(ctx) - 20


def test_fastq_and_gzip_parsing_alignment_and_hdr_quantification():
    ref = "ACTGACTGATCGTAGCTAGCTAGCATCGATCGAGAGTCCGAGCAGAAGAAGAAGGGCATGCATGCATGCATGCAT"
    cut_pos = 50  # Inside protospacer near end of 20-nt guide

    wt_seq = ref
    del4_seq = ref[:cut_pos - 2] + ref[cut_pos + 2:]  # -4 bp deletion
    ins1_seq = ref[:cut_pos] + "T" + ref[cut_pos:]      # +1 bp insertion
    hdr_donor = ref[:cut_pos] + "GAATTC" + ref[cut_pos:]  # EcoRI knock-in
    rc_del4_seq = get_reverse_complement(del4_seq)
    rc_wt_seq = get_reverse_complement(wt_seq)
    junk_seq = "TTTTTTTTGGGGGGGGCCCCCCCCAAAAAAAATTTTTTTT"

    def _fq(idx: int, seq: str, q_char: str = "I") -> str:
        return f"@READ_{idx}\n{seq}\n+\n{q_char * len(seq)}\n"

    # Build 14 reads: 3 WT (+1 RC WT), 3 DEL-4 (+1 RC DEL-4), 2 INS+1, 2 HDR, 1 Low-Q, 1 Unaligned
    fq_lines = []
    for i in range(3):
        fq_lines.append(_fq(i, wt_seq))
    fq_lines.append(_fq(3, rc_wt_seq))
    for i in range(4, 7):
        fq_lines.append(_fq(i, del4_seq))
    fq_lines.append(_fq(7, rc_del4_seq))
    for i in range(8, 10):
        fq_lines.append(_fq(i, ins1_seq))
    for i in range(10, 12):
        fq_lines.append(_fq(i, hdr_donor))
    fq_lines.append(_fq(12, wt_seq, q_char="#"))  # Q=2 low quality -> filtered
    fq_lines.append(_fq(13, junk_seq))            # Unaligned contaminant

    raw_text = "".join(fq_lines)
    gz_bytes = gzip.compress(raw_text.encode("utf-8"))

    parsed_plain = parse_fastq_records(raw_text)
    parsed_gz = parse_fastq_records(gz_bytes, filename="reads.fastq.gz")
    assert len(parsed_plain) == 14
    assert len(parsed_gz) == 14

    res = analyze_amplicon_reads(
        reads=parsed_gz,
        reference_amplicon=ref,
        cut_position_in_ref=cut_pos,
        hdr_donor_seq=hdr_donor,
        min_avg_phred=20.0,
        quant_window_bp=16,
    )

    assert res.total_reads == 14
    assert res.low_quality_reads == 1
    assert res.passed_qc_reads == 13
    assert res.unaligned_reads == 1
    assert res.aligned_reads == 12
    assert res.wt_reads == 4
    assert res.deletion_reads == 4
    assert res.insertion_reads == 2
    assert res.hdr_reads == 2
    assert res.frameshift_pct == 100.0  # Both -4 and +1 are out-of-frame!
    assert pytest.approx(res.editing_efficiency_pct, abs=0.1) == round((8 / 12) * 100.0, 2)


def test_demo_fastq_generator_and_predicted_observed_correlation():
    ref = "CTGACTGATCGATCAGTAGCTACGGCCATGACTACGGCCGTACGATCGATCGACTAGCATCG"
    pred = predict_repair_outcomes(ref, cut_index=32, cut_geometry="BLUNT")
    demo_txt = generate_demo_fastq_text(
        reference_amplicon=ref,
        cut_position_in_ref=32,
        prediction_result=pred,
        total_reads=600,
        editing_efficiency_target=0.75,
        seed=7,
    )
    reads = parse_fastq_records(demo_txt)
    res = analyze_amplicon_reads(
        reads=reads,
        reference_amplicon=ref,
        cut_position_in_ref=32,
        min_avg_phred=20.0,
        quant_window_bp=18,
        prediction_result=pred,
    )
    assert res.total_reads == 600
    assert res.low_quality_reads > 0
    assert res.editing_efficiency_pct > 55.0
    assert res.predicted_vs_observed_r is not None
    assert res.predicted_vs_observed_r > 0.55


def test_repair_and_fastq_rest_api_endpoints():
    meta = root()
    assert "nhej_mmej_indel_outcome_prediction" in meta["capabilities"]
    assert "wet_lab_amplicon_fastq_validation" in meta["capabilities"]

    pred_resp = predict_repair_endpoint(
        IndelPredictRequest(
            guide_sequence="GAGTCCGAGCAGAAGAAGAA",
            pam_motif="NGG",
            cut_geometry="BLUNT",
            top_k=8,
        )
    )
    assert pred_resp["frameshift_pct"] > 0
    assert len(pred_resp["top_events"]) == 8

    # Roundtrip analyze-fastq via gzip + base64
    ctx_dna = pred_resp["target_context_dna"]
    cut_pos = pred_resp["cut_index"]
    pred_obj = predict_repair_outcomes(ctx_dna, cut_index=cut_pos)
    fq_txt = generate_demo_fastq_text(ctx_dna, cut_pos, prediction_result=pred_obj, total_reads=120)
    b64_gz = base64.b64encode(gzip.compress(fq_txt.encode("utf-8"))).decode("ascii")

    fq_resp = analyze_fastq_endpoint(
        FastqAnalyzeRequest(
            reference_amplicon=ctx_dna,
            cut_position_in_ref=cut_pos,
            fastq_gzip_base64=b64_gz,
        )
    )
    assert fq_resp["total_reads"] == 120
    assert fq_resp["editing_efficiency_pct"] > 30.0
    assert fq_resp["predicted_vs_observed_r"] is not None

    with pytest.raises(HTTPException) as exc_info:
        predict_repair_endpoint(IndelPredictRequest())
    assert exc_info.value.status_code == 400


def test_streamlit_repair_and_fastq_workspace_ui():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    at.segmented_control(key="workspace_nav").set_value("🧪 Repair & FASTQ").run()
    assert not at.exception
    assert "last_indel_prediction" in at.session_state

    # Trigger MMEJ benchmark and Demo FASTQ generation callbacks
    at.button(key="repair_mmej_demo_btn").click().run()
    assert not at.exception
    assert at.session_state["last_indel_prediction"].mmej_share_pct > 20.0

    at.button(key="repair_demo_fastq_btn").click().run()
    assert not at.exception
    assert "demo_fastq_text" in at.session_state
