"""
Unit Tests for Context-Aware PCR Primers, PDF XML Escaping, CLI Subcommands, and TUI CSV Export.
"""

import argparse
import csv
import json
from pathlib import Path
import pandas as pd

from geneweaver.biology.gene_search import GENE_DATABASE, extract_and_design_sgrnas_for_gene
from geneweaver.biology.primer import design_validation_primers, extract_flanking_from_fasta
from geneweaver.cli import (
    cmd_design_allele_guides,
    cmd_design_hdr,
    cmd_design_oligos,
    cmd_doctor,
    cmd_fold_sgrna,
    cmd_multiplex,
    cmd_scan,
    cmd_screen_batch,
    cmd_search_gene,
    cmd_tile_gene,
)
from geneweaver.tui.app import GeneWeaverApp
from geneweaver.web.pdf_report import generate_clinical_pdf_dossier


def test_extract_flanking_and_context_aware_primers(tmp_path: Path):
    up_dna = "ACGTACGTACGTGCATGCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG"
    target = "GAGTCCGAGCAGAAGAAGAATGG"
    down_dna = "TTGCAACGTACGTACGATCGATCGTAGCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGAT"
    fasta = tmp_path / "locus.fa"
    fasta.write_text(f">chr11\n{up_dna}{target}{down_dna}\n", encoding="utf-8")

    cut_pos = 5_000_000 + len(up_dna)
    up_ext, down_ext = extract_flanking_from_fasta(
        fasta_path=str(fasta),
        chrom_name="chr11",
        cut_pos=cut_pos,
        flank_bp=60,
        locus_len=len(target),
        coord_offset=5_000_000,
    )
    assert len(up_ext) >= 30
    assert len(down_ext) >= 30

    pset = design_validation_primers(
        chrom="chr11",
        cut_pos=cut_pos,
        locus_seq_23bp=target,
        flanking_upstream=up_ext,
        flanking_downstream=down_ext,
    )
    assert pset.flanking_source == "Genomic FASTA"
    assert len(pset.forward_primer) == 20
    assert len(pset.reverse_primer) == 20
    assert pset.tm_delta_c >= 0.0
    assert pset.self_dimer_risk in ("LOW", "MODERATE", "HIGH")
    assert pset.primer_quality_tier in ("CLINICAL_GRADE", "STANDARD", "OPTIMIZE")
    assert pset.amplicon_length_bp >= len(target) + 40


def test_synthetic_primer_fallback_qc_fields():
    pset = design_validation_primers("chr7", 142509211, "GAGTCCGAGCAGAAGAAGAATGG")
    assert pset.flanking_source == "Synthetic Locus"
    assert isinstance(pset.forward_gc_clamp, bool)
    assert isinstance(pset.reverse_gc_clamp, bool)
    assert pset.tm_delta_c == round(abs(pset.forward_tm - pset.reverse_tm), 1)


def test_pdf_dossier_escapes_xml_special_chars():
    metrics = {
        "disease_name": "Sickle Cell & <Beta-Thalassemia>",
        "guide_used": "GAGTCCGAGCAGAAGAAGAA",
        "pam_used": "NGG",
        "nuclease_name": "SpCas9 & HiFi",
        "backend_name": "Vectorized SIMD Engine",
        "on_target_score": 84.5,
        "on_target_tier": "OPTIMAL",
        "total_bp": 100000,
        "throughput_mbp": 25.4,
        "elapsed": 0.004,
        "total_candidates": 1,
        "plus_strand_count": 1,
        "minus_strand_count": 0,
        "bulge_hits_count": 0,
        "high_risk_count": 1,
        "exonic_hits_count": 1,
        "cancer_hallmark_hits_count": 0,
        "delivery_modality": "LNP & RNP",
        "cell_type": "HSC <Primary>",
        "fda_feasibility": 88.0,
        "feasibility_tier": "HIGH_FEASIBILITY",
    }
    df_hits = pd.DataFrame([{
        "Chromosome": "chr11",
        "Position": 5227000,
        "Strand": "(+)",
        "Bulge_Type": "NONE",
        "Mismatches": 0,
        "Hsu_Score": 1.0,
        "CFD_Score": 1.0,
        "Risk_Tier": "HIGH_RISK",
        "Gene_Symbol": "HBB & BCL11A",
        "Genomic_Feature": "Exon (Coding)",
        "Sequence": "GAGTCCGAGCAGAAGAAGAATGG",
    }])
    pdf_bytes = generate_clinical_pdf_dossier(metrics, df_hits)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_cli_scan_exports_csv_json_bed(tmp_path: Path):
    guide = "GAGTCCGAGCAGAAGAAGAA"
    fasta = tmp_path / "cli_test.fa"
    fasta.write_text(f">chr1\n{'ACGT' * 15}{guide}AGG{'TGCA' * 15}\n", encoding="utf-8")

    for ext in ("csv", "json", "bed"):
        out_file = tmp_path / f"hits.{ext}"
        args = argparse.Namespace(
            fasta=str(fasta),
            guide=guide,
            pam="NGG",
            nuclease="sp_cas9",
            mismatches=2,
            min_score=0.01,
            include_bulges=False,
            no_reverse_strand=False,
            chunk_size=50_000,
            output=str(out_file),
            tui=False,
            web=False,
        )
        cmd_scan(args)
        assert out_file.exists()

    json_rows = json.loads((tmp_path / "hits.json").read_text(encoding="utf-8"))
    assert len(json_rows) >= 1
    assert json_rows[0]["mismatches"] == 0

    bed_lines = (tmp_path / "hits.bed").read_text(encoding="utf-8").splitlines()
    assert len(bed_lines) >= 2
    assert bed_lines[1].startswith("chr1\t")

    with open(tmp_path / "hits.csv", "r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) >= 1


def test_cli_search_gene(capsys):
    args = argparse.Namespace(
        query="HBB",
        nuclease="sp_cas9",
        species="homo_sapiens",
        live=False,
        top=2,
    )
    cmd_search_gene(args)
    captured = capsys.readouterr()
    assert "HBB" in captured.out


def test_tui_export_candidates_csv(tmp_path: Path):
    out_csv = tmp_path / "tui_export.csv"
    app = GeneWeaverApp(target_guide="GAGTCCGAGCAGAAGAAGAA", export_path=str(out_csv))
    from geneweaver.baseline.cpu_aligner import OffTargetHit

    app.candidates = [
        OffTargetHit("chr7", 142509211, "(+)", 1, "GAGTCCGAGCAGTAGAAGAAGGG", 0.842, "HIGH_RISK"),
    ]
    written = app.export_candidates_csv()
    assert Path(written).exists()
    with open(written, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["Chromosome"] == "chr7"
    assert rows[0]["Position"] == "142509211"


def test_expanded_clinical_gene_database_and_new_cli_commands(tmp_path: Path, capsys):
    for sym in ("PTEN", "SOD1", "CCR5", "KRAS", "TRAC", "B2M"):
        assert sym in GENE_DATABASE
        cands = extract_and_design_sgrnas_for_gene(GENE_DATABASE[sym], max_candidates=2)
        assert len(cands) >= 1

    # Test CLI screen-batch
    g_clean = "GAGTCCGAGCAGAAGAAGAA"
    g_other = "CTAACAGTTGCTTTTATCAC"
    fasta = tmp_path / "batch_cli.fa"
    fasta.write_text(f">chr1\n{'ACGT' * 20}{g_clean}AGG{'TTTT' * 20}{g_other}AGG\n", encoding="utf-8")
    out_csv = tmp_path / "batch_out.csv"

    batch_args = argparse.Namespace(
        fasta=str(fasta),
        guides=f"{g_clean},{g_other}",
        guides_file="",
        pam="",
        nuclease="sp_cas9",
        mismatches=2,
        include_bulges=False,
        output=str(out_csv),
    )
    cmd_screen_batch(batch_args)
    assert out_csv.exists()
    with open(out_csv, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2

    # Test CLI multiplex
    mux_args = argparse.Namespace(
        cocktail="cart_triple_ko",
        guides="",
        nuclease="hifi_cas9",
        dsb_free=True,
    )
    cmd_multiplex(mux_args)
    out_txt = capsys.readouterr().out
    assert "Multiplex" in out_txt
    assert "DSB-Free" in out_txt

    # Test CLI tile-gene (CSV + JSON) and doctor
    tile_csv = tmp_path / "hbb_tiled.csv"
    tile_args = argparse.Namespace(
        target="HBB",
        nuclease="sp_cas9",
        pam="",
        top=8,
        clean_only=True,
        output=str(tile_csv),
    )
    cmd_tile_gene(tile_args)
    assert tile_csv.exists()
    with open(tile_csv, "r", encoding="utf-8") as fh:
        t_rows = list(csv.DictReader(fh))
    assert len(t_rows) >= 1

    cmd_doctor(argparse.Namespace())
    doc_out = capsys.readouterr().out
    assert "Diagnostics" in doc_out

    # Test CLI design-hdr with JSON and FASTA exports
    hdr_json = tmp_path / "hdr_donor.json"
    hdr_args = argparse.Namespace(
        preset="ecori_rflp_tag",
        context="",
        cut_index=None,
        edit_type="",
        desired="",
        offset=None,
        format="",
        frame=None,
        no_silent_shield=False,
        output=str(hdr_json),
    )
    cmd_design_hdr(hdr_args)
    hdr_out = capsys.readouterr().out
    assert "HDR Knock-In Donor Architect" in hdr_out
    assert "EcoRI" in hdr_out
    assert hdr_json.exists()
    hdr_data = json.loads(hdr_json.read_text(encoding="utf-8"))
    assert "GAATTC" in hdr_data["full_donor_seq"]

    # Test CLI design-oligos with JSON export
    oligo_json = tmp_path / "oligos.json"
    oligo_args = argparse.Namespace(
        guide="CTAACAGTTGCTTTTATCAC",
        vector="lenticrisprv2_bsmbi",
        nuclease="sp_cas9",
        rxns=4,
        no_u6_g=False,
        output=str(oligo_json),
    )
    cmd_design_oligos(oligo_args)
    oligo_out = capsys.readouterr().out
    assert "Cloning Oligo & RNP Architect" in oligo_out
    assert oligo_json.exists()
    oligo_data = json.loads(oligo_json.read_text(encoding="utf-8"))
    assert oligo_data["oligo"]["u6_5prime_g_prepended"] is True
    assert oligo_data["rnp_formulation"]["reaction_count"] == 4

    # Test CLI fold-sgrna with JSON export
    fold_json = tmp_path / "fold.json"
    cmd_fold_sgrna(argparse.Namespace(
        guide="GCGCGCGCAAAAGCGCGCGC",
        nuclease="sp_cas9",
        no_rescues=False,
        output=str(fold_json),
    ))
    fold_out = capsys.readouterr().out
    assert "Secondary Structure" in fold_out
    assert fold_json.exists()
    fold_data = json.loads(fold_json.read_text(encoding="utf-8"))
    assert fold_data["spacer_self_delta_g"] <= -8.0

    # Test CLI design-allele-guides with JSON export
    allele_json = tmp_path / "allele_guides.json"
    cmd_design_allele_guides(argparse.Namespace(
        preset="BRAF_rs113488022_V600E",
        dna="",
        snp_index=0,
        ref="A",
        alt="T",
        label="Custom",
        nucleases="sp_cas9,hifi_cas9",
        top=5,
        output=str(allele_json),
    ))
    allele_out = capsys.readouterr().out
    assert "Allele-Specific SNP Guide Designer" in allele_out
    assert allele_json.exists()
    allele_data = json.loads(allele_json.read_text(encoding="utf-8"))
    assert len(allele_data) >= 1

    # Verify cmd_scan --tui forwards nuclease, canonical PAM, fasta, and bulge flag
    captured_tui = {}

    class _FakeApp:
        def __init__(self, **kwargs):
            captured_tui.update(kwargs)

        def run(self):
            captured_tui["ran"] = True

    import geneweaver.tui.app as tui_mod
    orig_app = tui_mod.GeneWeaverApp
    tui_mod.GeneWeaverApp = _FakeApp
    try:
        cmd_scan(argparse.Namespace(
            web=False,
            tui=True,
            guide="GAGTCCGAGCAGAAGAAGAA",
            pam="",
            nuclease="cas12a_cpf1",
            fasta=str(fasta),
            include_bulges=True,
        ))
    finally:
        tui_mod.GeneWeaverApp = orig_app

    assert captured_tui["ran"] is True
    assert captured_tui["nuclease_id"] == "cas12a_cpf1"
    assert captured_tui["pam_motif"] == "TTTV"
    assert len(captured_tui["target_guide"]) == 23
    assert captured_tui["include_bulges"] is True


