"""
Unit Tests for Textual TUI & Telemetry Widgets.
"""

from pathlib import Path
import pytest
from geneweaver.tui.telemetry import HardwareMonitor, GpuDeviceStats
from geneweaver.tui.app import AlignmentVisualizer, GeneWeaverApp
from geneweaver.baseline.cpu_aligner import OffTargetHit

def test_hardware_monitor_query():
    monitor = HardwareMonitor(device_ids=[0, 1])
    stats = monitor.query_stats()
    assert len(stats) >= 1
    s0 = stats[0]
    assert s0.utilization_pct >= 0.0
    assert s0.vram_total_gb > 0.0
    assert s0.temperature_c > 0

def test_alignment_visualizer_rendering():
    viz = AlignmentVisualizer()
    hit = OffTargetHit(
        chrom_name="chr7",
        global_pos=142509211,
        strand="(+)",
        mismatches=1,
        sequence="GAGTCCGAGCAGTAGAAGAAGGG",
        hsu_score=0.842,
        risk_tier="HIGH_RISK"
    )
    viz.selected_hit = hit
    panel = viz.render()
    assert panel is not None
    assert "chr7:142,509,211" in str(panel.title)

def test_app_instantiation():
    app = GeneWeaverApp(target_guide="GAGTCCGAGCAGAAGAAGAA")
    assert app.TITLE is not None
    assert app.target_guide == "GAGTCCGAGCAGAAGAAGAA"


def test_tui_filter_and_fasta_scan(tmp_path):
    guide = "GAGTCCGAGCAGAAGAAGAA"
    fasta = tmp_path / "tui_scan.fa"
    fasta.write_text(
        f">chr1\n{'ACGT' * 15}{guide}AGG{'TTTT' * 15}A{guide[1:]}AGG{'CCCC' * 15}AAA{guide[3:]}AGG\n",
        encoding="utf-8",
    )
    app = GeneWeaverApp(target_guide=guide, fasta_path=str(fasta))
    found = app.run_fasta_scan()
    assert found >= 2
    assert app.total_bp > 100

    all_hits = app.filtered_candidates()
    app.action_cycle_filter()
    assert app.risk_filter == "HIGH_RISK"
    high_only = app.filtered_candidates()
    assert all(h.risk_tier == "HIGH_RISK" for h in high_only)
    assert len(high_only) <= len(all_hits)

    app.action_cycle_filter()
    assert app.risk_filter == "MODERATE+"
    app.action_cycle_filter()
    assert app.risk_filter == "ALL"

    # Test cycling nucleases updates PAM and guide length cleanly
    assert app.nuclease_id == "sp_cas9"
    app.action_cycle_nuclease()
    assert app.nuclease_id == "hifi_cas9"
    app.action_cycle_nuclease()
    assert app.nuclease_id == "sa_cas9"
    assert app.pam_motif == "NNGRRT"
    assert len(app.target_guide) == 21
    app.action_cycle_nuclease()
    assert app.nuclease_id == "cas12a_cpf1"
    assert app.pam_motif == "TTTV"
    assert len(app.target_guide) == 23

    # Test cycling clinical presets preserves active nuclease guide length
    app.action_cycle_preset()
    assert app.active_preset_name == "Casgevy (BCL11A)"
    assert len(app.target_guide) == 23

    # Test sort cycling (s) and bulge toggle (b)
    assert app.sort_mode == "HSU_DESC"
    app.action_cycle_sort()
    assert app.sort_mode == "MM_ASC"
    sorted_mm = app.filtered_candidates()
    assert sorted_mm[0].mismatches <= sorted_mm[-1].mismatches
    app.action_cycle_sort()
    assert app.sort_mode == "POS_ASC"

    assert app.include_bulges is False
    app.action_toggle_bulges()
    assert app.include_bulges is True

    out_csv = tmp_path / "tui_export.csv"
    written = app.export_candidates_csv(str(out_csv))
    assert written == str(out_csv)
    assert out_csv.exists()

    bed_path = app.export_candidates_bed(str(tmp_path / "tui_export.csv"))
    assert bed_path.endswith(".bed")
    assert Path(bed_path).exists()


def test_tui_mounted_guide_telemetry_and_pause_resume(tmp_path):
    import asyncio
    from textual.widgets import Label

    async def _run():
        app = GeneWeaverApp(
            target_guide="GAGTCCGAGCAGAAGAAGAA",
            export_path=str(tmp_path / "mounted.csv"),
        )
        async with app.run_test() as pilot:
            await pilot.pause()
            inspector = app.query_one(AlignmentVisualizer)
            assert len(inspector.dot_bracket) == 20
            bar_text = str(app.query_one("#guide_telemetry_bar", Label).render())
            assert "RNA Fold" in bar_text

            app.action_toggle_pause()
            await pilot.pause()
            assert "PAUSED" in str(app.query_one("#progress_label", Label).content)
            app.action_toggle_pause()
            await pilot.pause()
            assert "Nuc:" in str(app.query_one("#progress_label", Label).content)

            await pilot.press("q")

    asyncio.run(_run())


