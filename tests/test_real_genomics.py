"""
Unit & Integration Tests for Track #1: Real Genomics Data & Live Gene Lookup:
- BED / GTF / GFF3 interval parsing & O(log N) annotation priority
- Real Human Clinical Exon Panel FASTA & coordinate annotation
- Ensembl REST client JSON parsing, disk caching, and offline fallback
- Real Ensembl locus FASTA slice + offset coordinate mapping
- FastAPI Ensembl & live gene search endpoints + Streamlit Web UI integration
"""

import io
import json
from pathlib import Path
import urllib.error
from streamlit.testing.v1 import AppTest

from geneweaver.api.app import get_ensembl_gene_endpoint, search_genes
from geneweaver.biology import ensembl_client
from geneweaver.biology.annotator import (
    GenomicAnnotationIndex,
    annotate_genomic_locus,
    parse_annotation_file,
)
from geneweaver.biology.gene_search import (
    GENE_DATABASE,
    extract_and_design_sgrnas_for_gene,
    search_genes_with_ensembl,
)
from geneweaver.cuda.router import EngineRouter
from geneweaver.parser.fasta_streamer import FastaStreamer
from geneweaver.parser.reference_fetcher import (
    ReferenceManager,
    get_clinical_panel_annotation_index,
)


def test_bed_and_gtf_annotation_index_and_priority():
    bed_text = (
        "#track name=test\n"
        "chr7\t55019000\t55019500\tEGFR_Exon1\t1000\t+\n"
        "chr17\t7668400\t7687550\tTP53_Coding\t900\t-\n"
    )
    bed_idx = parse_annotation_file("panel.bed", bed_text)
    assert bed_idx.interval_count == 2

    ann_egfr = annotate_genomic_locus("chr7", 55019250, custom_index=bed_idx)
    assert ann_egfr.gene_symbol == "EGFR"
    assert ann_egfr.is_cancer_hallmark is True
    assert "BED" in ann_egfr.annotation_source

    gtf_text = (
        'chr12\thavana\tgene\t25205246\t25250936\t.\t-\t.\tgene_id "ENSG00000133703"; gene_name "KRAS";\n'
        'chr12\thavana\texon\t25245274\t25245395\t.\t-\t.\tgene_id "ENSG00000133703"; gene_name "KRAS";\n'
    )
    gtf_idx = parse_annotation_file("genes.gtf", gtf_text)
    assert gtf_idx.interval_count == 2

    # Overlapping exon must win over generic gene body
    ann_kras_exon = annotate_genomic_locus("chr12", 25245300, custom_index=gtf_idx)
    assert ann_kras_exon.gene_symbol == "KRAS"
    assert ann_kras_exon.feature_type == "Exon (Coding)"
    assert ann_kras_exon.is_cancer_hallmark is True

    ann_kras_intron = annotate_genomic_locus("chr12", 25210000, custom_index=gtf_idx)
    assert ann_kras_intron.gene_symbol == "KRAS"
    assert ann_kras_intron.feature_type == "Gene Body (Intron/Exon)"


def test_real_clinical_panel_fasta_and_alignment(tmp_path):
    mgr = ReferenceManager(data_dir=str(tmp_path))
    fasta_path = mgr.get_preset_path("real_clinical_panel")
    ann_idx = get_clinical_panel_annotation_index()

    assert Path(fasta_path).exists()
    assert ann_idx.interval_count >= 10

    # Scan the real HBB/BCL11A/EGFR panel with a real PAM-bearing HBB exon guide
    hbb_cands = extract_and_design_sgrnas_for_gene(GENE_DATABASE["HBB"], target_pam="NGG", max_candidates=1)
    assert len(hbb_cands) == 1
    guide_hbb = hbb_cands[0].guide_seq
    scan_res = EngineRouter.align_stream(
        streamer=FastaStreamer(chunk_size=100_000, overlap_bp=24),
        fasta_path=fasta_path,
        target_guide=guide_hbb,
        pam_motif="NGG",
        max_mismatches=1,
    )
    assert len(scan_res.hits) >= 1
    hbb_hit = next(h for h in scan_res.hits if h.mismatches == 0)
    ann = annotate_genomic_locus(hbb_hit.chrom_name, hbb_hit.global_pos, custom_index=ann_idx)
    assert ann.gene_symbol == "HBB"
    assert ann.feature_type == "Exon (Coding)"
    assert ann.annotation_source == "Real Clinical Exon Panel"


def test_ensembl_live_fetch_caching_and_offline_fallback(tmp_path, monkeypatch):
    fake_exon_dna = "ACGT" * 20 + "GAGTCCGAGCAGAAGAAGAATGG" + "CGTA" * 20

    def fake_urlopen(req, timeout=8.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "/lookup/symbol/homo_sapiens/VEGFA" in url:
            payload = {
                "id": "ENSG00000112715",
                "display_name": "VEGFA",
                "seq_region_name": "6",
                "start": 43770209,
                "end": 43786487,
                "strand": 1,
                "description": "vascular endothelial growth factor A",
                "Transcript": [{
                    "is_canonical": 1,
                    "Exon": [{"id": "ENSE00001", "start": 43770209, "end": 43770350}],
                }],
            }
        elif "/sequence/id/ENSE00001" in url:
            payload = {"id": "ENSE00001", "seq": fake_exon_dna}
        elif "/sequence/region/homo_sapiens/6:" in url:
            payload = {"seq": "ACGT" * 500 + fake_exon_dna + "TGCA" * 500}
        else:
            raise urllib.error.URLError("Not mocked")

        class _FakeResp:
            def __init__(self, body_bytes):
                self._buf = io.BytesIO(body_bytes)

            def read(self):
                return self._buf.read()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return _FakeResp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(ensembl_client.urllib.request, "urlopen", fake_urlopen)

    res_live = ensembl_client.fetch_ensembl_gene("VEGFA", species="homo_sapiens", cache_dir=str(tmp_path))
    assert res_live is not None
    assert res_live.source == "Ensembl Live"
    assert res_live.chromosome == "chr6"
    assert res_live.ensembl_id == "ENSG00000112715"
    assert len(res_live.exons) == 1

    # Fetch real locus FASTA slice
    mgr = ReferenceManager(data_dir=str(tmp_path / "refs"))
    entries = search_genes_with_ensembl("VEGFA", species="homo_sapiens", allow_live_ensembl=True, cache_dir=str(tmp_path))
    assert len(entries) == 1
    assert entries[0].source == "Ensembl Local Cache"
    fasta_path, coord_offset, ens_idx = mgr.get_ensembl_gene_locus(entries[0], flank_bp=1000, cache_dir=str(tmp_path))
    assert Path(fasta_path).exists()
    assert coord_offset > 43700000
    assert ens_idx.interval_count == 1

    # Now simulate offline network error: cached lookup must still succeed!
    def fail_urlopen(req, timeout=8.0):
        raise urllib.error.URLError("Offline")

    monkeypatch.setattr(ensembl_client.urllib.request, "urlopen", fail_urlopen)
    res_cached = ensembl_client.fetch_ensembl_gene("VEGFA", species="homo_sapiens", cache_dir=str(tmp_path))
    assert res_cached is not None
    assert res_cached.source == "Ensembl Local Cache"

    # Uncached gene when offline returns None gracefully
    assert ensembl_client.fetch_ensembl_gene("UNKNOWN_OFFLINE_GENE", cache_dir=str(tmp_path)) is None


def test_api_genes_and_ensembl_endpoint(tmp_path, monkeypatch):
    # Pre-populate cache in default cache dir? Better: monkeypatch fetch_ensembl_gene used by api.app
    fake_res = ensembl_client.EnsemblGeneFetchResult(
        gene_symbol="SOD1",
        ensembl_id="ENSG00000142168",
        species="homo_sapiens",
        chromosome="chr21",
        locus_start=31659622,
        locus_end=31668931,
        strand="+",
        description="superoxide dismutase 1",
        exon_sequence="ACGTACGTACGAGAGTCCGAGCAGAAGAAGAATGGACGTACGTACGTACGTACGT",
        exons=[
            ensembl_client.EnsemblExonFeature(
                chrom="chr21",
                start=31659621,
                end=31659800,
                feature_type="Exon (Coding)",
                gene_symbol="SOD1",
                gene_description="superoxide dismutase 1",
                strand="+",
            )
        ],
        source="Ensembl Local Cache",
    )
    monkeypatch.setattr(ensembl_client, "fetch_ensembl_gene", lambda sym, species="homo_sapiens": fake_res)

    out = get_ensembl_gene_endpoint("SOD1", species="homo_sapiens", nuclease_id="sp_cas9")
    assert out["gene_symbol"] == "SOD1"
    assert out["chromosome"] == "chr21"
    assert out["exon_count"] == 1
    assert len(out["recommended_guides"]) >= 1

    # Existing /api/v1/genes endpoint still works cleanly
    genes_out = search_genes(query="EGFR", species="homo_sapiens", live_ensembl=False)
    assert genes_out["count"] >= 1


def test_web_ui_clinical_panel_and_ensembl_controls():
    app_path = str(Path(__file__).resolve().parent.parent / "src" / "geneweaver" / "web" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()

    assert not at.exception
    # Switch preset to Real Human Clinical Gene Exon Panel and re-scan
    at.selectbox(key="preset_file_select").set_value("real_clinical_panel").run()
    assert not at.exception
    at.button(key="refresh_stale_btn").click().run()
    assert not at.exception
    df = at.session_state["df_hits"]
    assert "Annotation_Source" in df.columns
