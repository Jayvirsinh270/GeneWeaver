"""
Unit & Integration Tests for the Science & Engine Credibility Sprint:
- Bidirectional (+) and (-) strand alignment (SpCas9 3' PAM & Cas12a 5' PAM)
- Exact parity between CpuAligner and Vectorized EngineRouter
- 1-nt DNA and RNA bulge detection + CFD bulge scoring
- High-Fidelity Cas9 variants (SpCas9-HF1, HiFi Cas9) & SpRY NRN PAM
- Bidirectional exon sgRNA discovery
- Live Speedup Race & Streamlit UI integration
"""

from pathlib import Path
from streamlit.testing.v1 import AppTest

from geneweaver.api.app import AlignRequest, align_target
from geneweaver.baseline.cpu_aligner import CpuAligner
from geneweaver.biology.cfd import calculate_cfd_score, extract_guide_and_pam_for_cfd
from geneweaver.biology.gene_search import GENE_DATABASE, TargetGeneEntry, extract_and_design_sgrnas_for_gene
from geneweaver.biology.nucleases import apply_nuclease_fidelity, get_supported_nucleases, normalize_guide_for_nuclease
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.optimizer import repair_and_optimize_guide
from geneweaver.cuda.router import EngineRouter, run_engine_speedup_race
from geneweaver.parser.bit_encoder import get_reverse_complement
from geneweaver.parser.mock_genome import generate_mock_chromosome, write_fasta


def test_bidirectional_strand_alignment_and_parity():
    guide = "GAGTCCGAGCAGAAGAAGAA"
    rc_target = get_reverse_complement(guide + "AGG")  # Should match on (-) strand

    spikes = [
        (80, guide + "AGG"),                           # (+) on-target
        (250, rc_target),                              # (-) on-target
        (420, get_reverse_complement(guide[:19] + "T" + "AGG")),  # (-) 1 mismatch
    ]
    seq = generate_mock_chromosome(700, spikes=spikes, seed=99)

    cpu = CpuAligner(target_guide=guide, pam_motif="NGG", max_mismatches=2, scan_reverse_strand=True)
    cpu_hits = cpu.align_sequence(seq, chrom_name="chrBi", start_offset=1000)

    vec_hits, backend = EngineRouter.align_sequence(
        sequence=seq,
        target_guide=guide,
        pam_motif="NGG",
        max_mismatches=2,
        scan_reverse_strand=True,
        chrom_name="chrBi",
        start_offset=1000,
    )

    assert backend in ("CUDA Shared-Mem GPU", "Vectorized SIMD Engine")

    cpu_keys = {(h.global_pos, h.strand, h.mismatches) for h in cpu_hits}
    vec_keys = {(h.global_pos, h.strand, h.mismatches) for h in vec_hits}
    assert cpu_keys == vec_keys
    assert (1080, "(+)", 0) in vec_keys
    assert (1250, "(-)", 0) in vec_keys
    assert (1420, "(-)", 1) in vec_keys


def test_bidirectional_5prime_cas12a_reverse_strand():
    guide = "GAGTCCGAGCAGAAGAAGAATTT"
    rc_cas12a = get_reverse_complement("TTTA" + guide)
    seq = "ACGTACGT" + rc_cas12a + "ACGTACGT"

    hits, _ = EngineRouter.align_sequence(
        sequence=seq,
        target_guide=guide,
        pam_motif="TTTV",
        max_mismatches=1,
        pam_orientation="5_PRIME",
        scan_reverse_strand=True,
        nuclease_id="cas12a_cpf1",
    )
    assert any(h.strand == "(-)" and h.mismatches == 0 and h.global_pos == 8 for h in hits)


def test_dna_and_rna_bulge_detection():
    guide = "GAGTCCGAGCAGAAGAAGAA"
    # 1-nt DNA bulge: insert 'C' after position 5 -> 21-nt target + AGG
    dna_bulge_locus = guide[:5] + "C" + guide[5:] + "AGG"
    # 1-nt RNA bulge: delete base at position 10 -> 19-nt target + TGG
    rna_bulge_locus = guide[:10] + guide[11:] + "TGG"

    seq = ("A" * 40) + dna_bulge_locus + ("C" * 50) + rna_bulge_locus + ("T" * 40)

    cpu_hits = CpuAligner(
        target_guide=guide,
        pam_motif="NGG",
        max_mismatches=2,
        include_bulges=True,
        scan_reverse_strand=True,
    ).align_sequence(seq)

    vec_hits, _ = EngineRouter.align_sequence(
        sequence=seq,
        target_guide=guide,
        pam_motif="NGG",
        max_mismatches=2,
        include_bulges=True,
        scan_reverse_strand=True,
    )

    cpu_bulges = {(h.global_pos, h.bulge_type) for h in cpu_hits if h.bulge_type != "NONE"}
    vec_bulges = {(h.global_pos, h.bulge_type) for h in vec_hits if h.bulge_type != "NONE"}
    assert cpu_bulges == vec_bulges
    assert any(b == "DNA_BULGE" for _, b in vec_bulges)
    assert any(b == "RNA_BULGE" for _, b in vec_bulges)

    # Verify CFD extraction helper handles bulge hits cleanly
    for h in vec_hits:
        g_aligned, p_aligned = extract_guide_and_pam_for_cfd(h.sequence, guide, 3, "3_PRIME", h.bulge_type)
        assert len(g_aligned) == 20
        score = calculate_cfd_score(guide, g_aligned, pam=p_aligned)
        assert 0.0 <= score <= 1.0


def test_hifi_and_spry_nuclease_variants():
    nucleases = get_supported_nucleases()
    assert "sp_cas9_hf1" in nucleases
    assert "hifi_cas9" in nucleases
    assert "spry_cas9" in nucleases

    # Exact on-target keeps full score even on HF1
    assert apply_nuclease_fidelity(1.0, mismatches=0, nuclease_id="sp_cas9_hf1") == 1.0
    # Off-target is strongly attenuated on HF1 & HiFi vs standard SpCas9
    std_off = apply_nuclease_fidelity(0.70, mismatches=2, nuclease_id="sp_cas9")
    hf1_off = apply_nuclease_fidelity(0.70, mismatches=2, nuclease_id="sp_cas9_hf1")
    hifi_off = apply_nuclease_fidelity(0.70, mismatches=2, nuclease_id="hifi_cas9")
    assert hf1_off < std_off * 0.25
    assert hifi_off < std_off * 0.30

    # SpRY NRN vs NYN PAM alignment and CFD scoring
    guide = "GAGTCCGAGCAGAAGAAGAA"
    seq_nrn = "TTTT" + guide + "AGA" + "TTTT"  # AGA matches NRN (R = A/G)
    seq_nyn = "TTTT" + guide + "ACA" + "TTTT"  # ACA matches NYN (Y = C/T), NOT NRN
    hits_nrn, _ = EngineRouter.align_sequence(
        sequence=seq_nrn,
        target_guide=guide,
        pam_motif="NRN",
        max_mismatches=1,
        nuclease_id="spry_cas9",
    )
    assert any(h.strand == "(+)" and h.mismatches == 0 for h in hits_nrn)

    hits_reject, _ = EngineRouter.align_sequence(
        sequence=seq_nyn,
        target_guide=guide,
        pam_motif="NRN",
        max_mismatches=1,
        nuclease_id="spry_cas9",
    )
    assert len(hits_reject) == 0

    hits_nyn, _ = EngineRouter.align_sequence(
        sequence=seq_nyn,
        target_guide=guide,
        pam_motif="NYN",
        max_mismatches=1,
        nuclease_id="spry_cas9",
    )
    assert any(h.strand == "(+)" and h.mismatches == 0 for h in hits_nyn)
    assert calculate_cfd_score(guide, guide, pam="AGA", nuclease_id="spry_cas9") > 0.5
    assert calculate_cfd_score(guide, guide, pam="ACA", nuclease_id="spry_cas9") > 0.4


def test_gene_search_discovers_antisense_strand_guides():
    # Construct exon containing ONLY an antisense (-) NGG guide (CCN... on + strand)
    guide = "GAGTCGTAGCAGAAGAAGAG"
    rev_slice = "TTTT" + get_reverse_complement(guide + "AGG") + "TTTT"
    entry = TargetGeneEntry(
        gene_symbol="SYNTH",
        disease_indication="Test",
        chromosome="chr1",
        locus_start=1,
        locus_end=100,
        strand="+",
        clinical_summary="Test",
        therapeutic_phase="Test",
        target_exon_sequence=rev_slice,
    )
    cands = extract_and_design_sgrnas_for_gene(entry, target_pam="NGG", max_candidates=3)
    assert len(cands) == 1
    assert cands[0].strand == "-"
    assert cands[0].guide_seq == guide


def test_speedup_race_and_api_bidirectional(tmp_path):
    guide = "GAGTCCGAGCAGAAGAAGAA"
    seq = generate_mock_chromosome(100_000, spikes=[(5000, guide + "AGG"), (25000, get_reverse_complement(guide + "AGG"))], seed=7)
    fasta_file = tmp_path / "race.fa"
    write_fasta(seq, str(fasta_file), header="chrRace")

    race = run_engine_speedup_race(
        fasta_path=str(fasta_file),
        target_guide=guide,
        pam_motif="NGG",
        max_mismatches=3,
        max_bp=100_000,
    )
    assert race.parity_verified is True
    assert race.accel_hits_count >= 2
    assert race.speedup_factor > 1.0

    # FastAPI endpoint returns bidirectional hits and engine_backend
    api_res = align_target(AlignRequest(
        guide_sequence=guide,
        pam_motif="NGG",
        target_dna_sequence=guide + "AGG" + "TTTT" + get_reverse_complement(guide + "AGG"),
        max_mismatches=1,
        nuclease_id="sp_cas9_hf1",
        scan_reverse_strand=True,
        include_bulges=False,
    ))
    strands = {h["strand"] for h in api_res["hits"]}
    assert "(+)" in strands and "(-)" in strands
    assert "engine_backend" in api_res


def test_web_ui_speedup_race_and_bulge_toggle():
    app_path = str(Path(__file__).resolve().parent.parent / "src" / "geneweaver" / "web" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()

    # Toggle bulge search in sidebar
    at.toggle(key="include_bulges_toggle").set_value(True).run()
    assert not at.exception

    # Execute Live Speedup Race in Exports & API workspace
    at.segmented_control(key="workspace_nav").set_value("📦 Exports & API").run()
    assert not at.exception
    at.button(key="run_speedup_race_btn").click().run()
    assert not at.exception
    race_res = at.session_state["speedup_race_res"]
    assert race_res.parity_verified is True
    assert race_res.speedup_factor > 1.0


def test_nuclease_aware_on_target_and_real_exon_optimizer():
    # 21-nt SaCas9 & 23-nt Cas12a should be scored validly rather than rejected as INVALID
    sa_score = evaluate_on_target_efficiency("GAGTCCGAGCAGAAGAAGAAG", "NNGRRT", nuclease_id="sa_cas9")
    assert sa_score.tier != "INVALID" and sa_score.score > 20.0

    cas12_score = evaluate_on_target_efficiency("GAGTCCGAGCAGAAGAAGAATTT", "TTTV", nuclease_id="cas12a_cpf1")
    assert cas12_score.tier != "INVALID" and cas12_score.score > 20.0

    assert len(normalize_guide_for_nuclease("GAGTCCGAGCAGAAGAAGAA", "sa_cas9")) == 21
    assert len(normalize_guide_for_nuclease("GAGTCCGAGCAGAAGAAGAA", "cas12a_cpf1")) == 23

    # Real locus_flank optimization selects a genuine PAM-anchored exon protospacer
    hbb_exon = GENE_DATABASE["HBB"].target_exon_sequence
    dossier = repair_and_optimize_guide("GAGTCCGAGCAGAAGAAGAA", pam="NGG", locus_flank=hbb_exon)
    real_shifts = [c for c in dossier.repaired_candidates if "Real Locus" in c.optimization_strategy]
    assert len(real_shifts) == 1
    assert real_shifts[0].guide_sequence != "GAGTCCGAGCAGAAGAAGAA"


def test_batch_screener_cas12a_on_target_parity():
    from geneweaver.biology.batch_screener import screen_guides_batch

    g_c12 = "GAGTCCGAGCAGAAGAAGAATTT"  # 23 nt Cas12a
    seq = f"ACGTACGTATTT{g_c12}TGCATGCA"
    rep = screen_guides_batch(
        guides=[g_c12],
        sequence=seq,
        nuclease_id="cas12a_cpf1",
        max_mismatches=1,
    )
    assert len(rep.results) == 1
    assert rep.results[0].on_target_tier != "INVALID"
    assert rep.results[0].on_target_score > 20.0
