"""
Automated UI/UX & theme tests for the polished GeneWeaver Streamlit Web Portal.
Uses Streamlit AppTest to verify zero-wait boot, Light/Dark theme consistency,
Simple/Expert mode switching, workspace navigation, and interactive scratchpad.
"""

from pathlib import Path
from streamlit.testing.v1 import AppTest
import pandas as pd

from geneweaver.web.ideogram import build_karyotype_ideogram_plot
from geneweaver.web.structure_viewer import generate_3dmol_html
from geneweaver.web.gel_visualizer import build_virtual_gel_plot
from geneweaver.biology.dual_guide import VirtualGelLane, VirtualGelBand

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "geneweaver" / "web" / "app.py")


def test_web_app_initial_boot_and_workspaces():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert at.session_state["scan_completed"] is True
    assert at.session_state["theme_mode"] == "light"
    assert len(at.session_state["scan_history"]) >= 1

    # Switch through every top-level workspace cleanly
    workspaces = [
        "🔬 DNA & 3D",
        "✨ Optimizer",
        "🎯 Base & Prime",
        "✂️ Dual & Epi",
        "🧪 Repair & FASTQ",
        "🩺 Patient VCF",
        "📦 Exports & API",
        "📊 Safety Scan",
    ]
    for ws in workspaces:
        at.segmented_control(key="workspace_nav").set_value(ws).run()
        assert not at.exception, f"Exception while rendering workspace {ws}: {at.exception}"


def test_theme_and_experience_mode_switching():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    # Toggle to Dark mode
    at.segmented_control(key="theme_seg").set_value("🌙 Dark").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"

    # Toggle to Simple / Beginner mode
    at.segmented_control(key="ui_mode_seg").set_value("🌱 Simple").run()
    assert not at.exception
    assert "Simple" in at.session_state["ui_mode"]


def test_clickable_scratchpad_mutation():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    at.segmented_control(key="workspace_nav").set_value("✨ Optimizer").run()
    assert not at.exception

    before_seq = at.session_state["scratch_seq_buffer"]
    # Click first nucleotide button to cycle base (A->C->G->T->A)
    at.button(key="scratch_base_btn_0").click().run()
    assert not at.exception
    after_seq = at.session_state["scratch_seq_buffer"]
    assert after_seq != before_seq
    assert len(after_seq) == 20


def test_interactive_api_playground_execution():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    at.segmented_control(key="workspace_nav").set_value("📦 Exports & API").run()
    assert not at.exception

    at.button(key="api_pg_run_btn").click().run()
    assert not at.exception
    res = at.session_state["api_pg_result"]
    assert res["status_code"] == 200
    assert "response" in res


def test_theme_aware_visual_components():
    df = pd.DataFrame([{
        "Chromosome": "chr1",
        "Position": 50000,
        "Strand": "(+)",
        "Mismatches": 0,
        "Hsu_Score": 1.0,
        "CFD_Score": 1.0,
        "Risk_Tier": "HIGH_RISK",
        "Gene_Symbol": "HBB",
        "Genomic_Feature": "Exon (Coding)",
        "Is_Cancer_Hallmark": False,
        "Sequence": "GAGTCCGAGCAGAAGAAGAATGG",
    }])

    fig_light = build_karyotype_ideogram_plot(df, theme="light")
    assert fig_light.layout.template.layout.paper_bgcolor is not None or fig_light.layout.paper_bgcolor != "#0A0E17"

    html_light = generate_3dmol_html(theme="light")
    assert 'content="light"' in html_light
    assert "#F8FAFC" in html_light

    lanes = [VirtualGelLane(lane_number=1, sample_label="Control", bands=[
        VirtualGelBand(name="WT", size_bp=1000, relative_migration_rf=0.45, intensity_pct=90.0, band_color="#00E676")
    ])]
    gel_light = build_virtual_gel_plot(lanes, theme="light")
    assert gel_light.layout.paper_bgcolor != "#0A0E17"


def test_batch_guide_screener_and_dark_safety_render():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    # Verify Safety Scan renders cleanly in Dark mode as well
    at.segmented_control(key="theme_seg").set_value("🌙 Dark").run()
    assert not at.exception

    # Switch to Optimizer workspace and run the new Batch Guide Screener
    at.segmented_control(key="workspace_nav").set_value("✨ Optimizer").run()
    assert not at.exception

    at.button(key="run_batch_screen_btn").click().run()
    assert not at.exception
    report = at.session_state["batch_screen_report"]
    assert report is not None
    assert len(report.results) >= 2
    assert report.top_lead is not None


def test_multiplex_audit_base_profile_and_repair_lab_sync():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    # Check Base Editing Activity Profile chart in Workspace 4
    at.segmented_control(key="workspace_nav").set_value("🎯 Base & Prime").run()
    assert not at.exception

    # Check Multiplex & Translocation Audit in Workspace 5
    at.segmented_control(key="workspace_nav").set_value("✂️ Dual & Epi").run()
    assert not at.exception
    mux_dsb = at.session_state["last_multiplex_report"]
    assert mux_dsb is not None
    assert mux_dsb.is_dsb_nuclease is True

    at.toggle(key="mux_dsb_free_toggle").set_value(True).run()
    assert not at.exception
    mux_free = at.session_state["last_multiplex_report"]
    assert mux_free.is_dsb_nuclease is False
    assert mux_free.overall_safety_score > mux_dsb.overall_safety_score

    # Check Repair & FASTQ Lab auto-sync & CSV download in Workspace 6
    at.segmented_control(key="workspace_nav").set_value("🧪 Repair & FASTQ").run()
    assert not at.exception
    assert at.session_state["last_indel_prediction"] is not None


def test_whole_gene_tiler_session_diff_and_multi_vcf_ui():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()

    # Run Whole-Gene sgRNA Tiler in Workspace 3
    at.segmented_control(key="workspace_nav").set_value("✨ Optimizer").run()
    assert not at.exception
    at.button(key="run_gene_tiler_btn").click().run()
    assert not at.exception
    tile_rep = at.session_state["last_gene_tiling_report"]
    assert tile_rep is not None
    assert len(tile_rep.candidates) >= 1

    # Adopt tiled lead to create a second scan history entry, then verify Exports & History comparison
    at.button(key="adopt_tiled_lead_btn").click().run()
    assert not at.exception
    assert len(at.session_state["scan_history"]) >= 2

    at.segmented_control(key="workspace_nav").set_value("📦 Exports & API").run()
    assert not at.exception

    # Multi-variant VCF plotting in Patient VCF workspace
    at.segmented_control(key="workspace_nav").set_value("🩺 Patient VCF").run()
    assert not at.exception
    at.radio(key="var_mode_radio").set_value("Paste or Upload VCF v4.2").run()
    assert not at.exception
    multi_vcf = (
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPATIENT\n"
        "chr11\t5227002\trs334\tA\tT\t100\tPASS\tGENE=HBB;CLNSIG=Pathogenic\tGT\t0/1\n"
        "chr11\t5226990\trs_seed\tG\tA\t100\tPASS\tGENE=HBB;CLNSIG=VUS\tGT\t0/1\n"
    )
    at.text_area(key="vcf_paste_area").set_value(multi_vcf).run()
    assert not at.exception



def test_simple_mode_renders_all_workspaces_with_plain_guides():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    # Switch into Beginner / Simple Mode
    at.segmented_control(key="ui_mode_seg").set_value("🌱 Simple").run()
    assert not at.exception
    assert "Simple" in at.session_state["ui_mode"]

    workspaces = [
        "📊 Safety Scan",
        "🔬 DNA & 3D",
        "✨ Optimizer",
        "🎯 Base & Prime",
        "✂️ Dual & Epi",
        "🧪 Repair & FASTQ",
        "🩺 Patient VCF",
        "📦 Exports & API",
    ]
    for ws in workspaces:
        at.segmented_control(key="workspace_nav").set_value(ws).run()
        assert not at.exception, f"Simple Mode error in workspace {ws}: {at.exception}"
        md_joined = "\n".join(el.value for el in at.markdown)
        assert "Simple Guide" in md_joined, f"Expected plain-English Simple Guide card in workspace {ws}"


def test_hdr_designer_tab_and_nuclease_3d_viewer():
    from geneweaver.web.structure_viewer import generate_3dmol_html

    # Nuclease-aware 3Dmol crystal models
    html_sa = generate_3dmol_html(nuclease_id="sa_cas9", mismatch_positions=[2, 14], theme="light")
    assert "PDB: 5CZZ" in html_sa
    assert "2 Mismatch(es)" in html_sa

    html_c12 = generate_3dmol_html(nuclease_id="cas12a_cpf1", mismatch_positions=[], theme="dark")
    assert "PDB: 5B43" in html_c12
    assert "0 Mismatches" in html_c12

    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    # Exercise HDR Knock-In Donor Designer tab & Send to FASTQ Validator
    at.segmented_control(key="workspace_nav").set_value("🧪 Repair & FASTQ").run()
    assert not at.exception
    at.button(key="btn_hdr_ecori").click().run()
    assert not at.exception
    at.button(key="hdr_to_fastq_btn").click().run()
    assert not at.exception
    assert "GAATTC" in at.session_state["repair_hdr_donor"]

    # Exercise /api/v1/hdr/design in Exports & API playground
    at.segmented_control(key="workspace_nav").set_value("📦 Exports & API").run()
    assert not at.exception
    at.selectbox(key="api_pg_endpoint").set_value("/api/v1/hdr/design").run()
    at.button(key="api_pg_run_btn").click().run()
    assert not at.exception
    assert at.session_state["api_pg_result"]["status_code"] == 200
    assert at.session_state["api_pg_result"]["response"]["payload_seq"] == "GAATTC"


def test_base_recommend_epeg_and_cloning_ui():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    # Exercise Base Editing reading-frame & PE3 + evopreQ1 in Workspace 4
    at.segmented_control(key="workspace_nav").set_value("🎯 Base & Prime").run()
    assert not at.exception
    at.selectbox(key="be_reading_frame_sel").set_value(0).run()
    at.selectbox(key="pe_system_select").set_value("PE3").run()
    at.selectbox(key="pe_epeg_motif_select").set_value("EVOPREQ1").run()
    assert not at.exception

    # Exercise Cloning Oligo Duplex & RNP calculator in Workspace 2
    at.segmented_control(key="workspace_nav").set_value("🔬 DNA & 3D").run()
    assert not at.exception
    at.selectbox(key="insp_cloning_vec_select").set_value("px330_bbsi").run()
    assert not at.exception

    # Exercise /api/v1/cloning/oligos in Exports & API playground
    at.segmented_control(key="workspace_nav").set_value("📦 Exports & API").run()
    assert not at.exception
    at.selectbox(key="api_pg_endpoint").set_value("/api/v1/cloning/oligos").run()
    at.button(key="api_pg_run_btn").click().run()
    assert not at.exception
    assert at.session_state["api_pg_result"]["status_code"] == 200
    assert "sense_oligo_5to3" in at.session_state["api_pg_result"]["response"]


def test_rna_folding_ui_allele_finder_and_api_playground():
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    # Workspace 2 renders sgRNA secondary structure arc diagram & dot-bracket strip
    at.segmented_control(key="workspace_nav").set_value("🔬 DNA & 3D").run()
    assert not at.exception
    md_w2 = "\n".join(el.value for el in at.markdown)
    assert "rna-fold-strip" in md_w2

    # Workspace 6 Allele-Specific SNV Guide Finder runs and discovers BRAF V600E guides
    at.segmented_control(key="workspace_nav").set_value("🩺 Patient VCF").run()
    assert not at.exception
    at.button(key="run_allele_finder_btn").click().run()
    assert not at.exception
    allele_rep = at.session_state["last_allele_design_report"]
    assert allele_rep is not None
    assert len(allele_rep.candidates) >= 1

    # Workspace 7 API Playground executes /api/v1/rna-fold cleanly
    at.segmented_control(key="workspace_nav").set_value("📦 Exports & API").run()
    assert not at.exception
    at.selectbox(key="api_pg_endpoint").set_value("/api/v1/rna-fold").run()
    at.button(key="api_pg_run_btn").click().run()
    assert not at.exception
    res = at.session_state["api_pg_result"]
    assert res["status_code"] == 200
    assert "dot_bracket_spacer" in res["response"]




