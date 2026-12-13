"""
GeneWeaver Terminal User Interface (TUI) Dashboard.
Reactive, high-performance terminal interface powered by Textual and Rich.
Displays real-time NVML GPU hardware dials, chunking progress, and color-coded DNA visualizers.
"""

import asyncio
import csv
import os
from typing import List, Optional
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Header, Footer, ProgressBar, DataTable, Static, Label
from textual.reactive import reactive
from rich.text import Text
from rich.panel import Panel

from geneweaver.tui.telemetry import HardwareMonitor
from geneweaver.baseline.cpu_aligner import OffTargetHit


class GpuTelemetryCard(Static):
    """Renders real-time VRAM, SM core utilization, and temperature for a GPU."""
    gpu_util = reactive(0.0)
    vram_percent = reactive(0.0)
    vram_used_gb = reactive(0.0)
    vram_total_gb = reactive(24.0)
    temp_c = reactive(0)
    power_watts = reactive(0.0)
    is_simulated = reactive(False)

    def __init__(self, device_id: int, name: str = "NVIDIA GPU", **kwargs):
        super().__init__(**kwargs)
        self.device_id = device_id
        self.gpu_name = name

    def render(self) -> Text:
        bar_len = 16
        filled = int((self.gpu_util / 100.0) * bar_len)
        bar = "█" * filled + "░" * (bar_len - filled)

        sim_tag = " (Simulated)" if self.is_simulated else ""
        text = Text()
        text.append(f"GPU {self.device_id}: ", style="bold cyan")
        text.append(f"{self.gpu_name}{sim_tag}\n", style="white")
        text.append(f"Core Utilization: [{bar}] ", style="dim")
        text.append(f"{self.gpu_util:5.1f}% ", style="bold yellow")
        text.append("| Temp: ", style="dim")
        text.append(f"{self.temp_c}°C ", style="bold red")
        text.append("| VRAM: ", style="dim")
        text.append(f"{self.vram_used_gb:.1f}/{self.vram_total_gb:.1f} GB ({self.vram_percent:.1f}%)", style="bold green")
        return text


class AlignmentVisualizer(Static):
    """Displays base-by-base DNA mismatch inspector with Rich ANSI styling."""
    target_guide = reactive("GAGTCCGAGCAGAAGAAGAA")
    pam_motif = reactive("NGG")
    seed_start = reactive(11)
    seed_end = reactive(20)
    dot_bracket = reactive("")
    selected_hit: reactive[Optional[OffTargetHit]] = reactive(None)

    def render(self) -> Panel:
        if not self.selected_hit:
            return Panel(
                "[dim]Select an off-target candidate row from the table above to inspect mutations.[/dim]",
                title="DNA Mismatch Inspector",
                border_style="cyan",
            )

        hit = self.selected_hit
        seq = hit.sequence
        guide = self.target_guide
        g_len = len(guide)
        pam_len = len(self.pam_motif)

        t_text = Text("Target (5'-3'):  ", style="bold cyan")
        for idx, b in enumerate(guide):
            pos = idx + 1
            b_style = "bold bright_magenta" if self.seed_start <= pos <= self.seed_end else "bold cyan"
            t_text.append(f"{b} ", style=b_style)
        t_text.append(" [ ", style="dim")
        t_text.append(" ".join(self.pam_motif), style="bold green")
        t_text.append(" ]", style="dim")

        m_text = Text("Match Status:    ", style="dim")
        for i in range(g_len):
            if i < len(seq) and seq[i] == guide[i]:
                m_text.append("| ", style="cyan")
            else:
                m_text.append("X ", style="bold red")
        m_text.append("   " + " ".join("|" for _ in range(pam_len)), style="dim green")

        l_text = Text("Locus Hit:       ", style="bold white")
        for i in range(g_len):
            if i < len(seq):
                base = seq[i]
                if base == guide[i]:
                    l_text.append(f"{base} ", style="bold cyan")
                else:
                    l_text.append(f"{base}", style="bold white on red")
                    l_text.append(" ")
            else:
                l_text.append("? ")
        l_text.append(" [ ", style="dim")
        pam_str = seq[g_len:g_len + pam_len] if len(seq) >= g_len + pam_len else self.pam_motif
        l_text.append(" ".join(pam_str), style="bold green")
        l_text.append(" ]", style="dim")

        bulge_tag = f" | Bulge: {hit.bulge_type}" if hit.bulge_type != "NONE" else ""
        coord_info = Text(
            f"\nLocus: {hit.chrom_name}:{hit.global_pos:,} {hit.strand} | "
            f"Mismatches: {hit.mismatches}{bulge_tag} | Hsu-Zhang Score: {hit.hsu_score:.4f} ({hit.risk_tier})",
            style="bold yellow",
        )

        combined = Text()
        combined.append(t_text)
        if self.dot_bracket and len(self.dot_bracket) == g_len:
            fold_t = Text("\nRNA Fold (5'-3'):", style="dim")
            for ch in self.dot_bracket:
                fold_t.append(f" {ch}", style="bold yellow" if ch in "()" else "dim")
            combined.append(fold_t)
        combined.append("\n")
        combined.append(m_text)
        combined.append("\n")
        combined.append(l_text)
        combined.append(coord_info)

        return Panel(combined, title=f"Off-Target Detail: {hit.chrom_name}:{hit.global_pos:,}", border_style="magenta")


class GeneWeaverApp(App):
    """Master Textual Application for GeneWeaver."""
    TITLE = "GeneWeaver: GPU-Accelerated CRISPR Alignment Engine"
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("space", "toggle_pause", "Pause/Resume"),
        ("f", "cycle_filter", "Filter Risk"),
        ("s", "cycle_sort", "Sort Order"),
        ("b", "toggle_bulges", "Toggle Bulges"),
        ("n", "cycle_nuclease", "Switch Nuclease"),
        ("p", "cycle_preset", "Cycle Preset"),
        ("r", "run_scan", "Scan FASTA"),
        ("e", "export_csv", "Export CSV"),
        ("x", "export_bed", "Export BED"),
    ]

    CSS = """
    Screen {
        background: #0A0E17;
        color: #F0F6FC;
    }
    #telemetry_deck {
        layout: horizontal;
        height: 6;
        border: solid #30363D;
        background: #161B22;
        padding: 0 1;
        margin-bottom: 1;
    }
    GpuTelemetryCard {
        width: 1fr;
        padding: 0 1;
    }
    #progress_container {
        height: 5;
        border: solid #30363D;
        background: #161B22;
        padding: 0 1;
        margin-bottom: 1;
    }
    #table_container {
        height: 12;
        border: solid #30363D;
        background: #161B22;
        margin-bottom: 1;
    }
    #inspector_container {
        height: 8;
    }
    """

    scanned_bp = reactive(0)
    total_bp = reactive(1_000_000)
    is_paused = reactive(False)
    risk_filter = reactive("ALL")
    sort_mode = reactive("HSU_DESC")
    include_bulges = reactive(False)
    nuclease_id = reactive("sp_cas9")
    active_preset_name = reactive("Benchmark")

    _FILTER_MODES = ("ALL", "HIGH_RISK", "MODERATE+")
    _SORT_MODES = ("HSU_DESC", "MM_ASC", "POS_ASC")
    _NUCLEASE_CYCLE = ("sp_cas9", "hifi_cas9", "sa_cas9", "cas12a_cpf1")
    _PRESET_CYCLE = (
        ("Benchmark", "GAGTCCGAGCAGAAGAAGAA", "NGG"),
        ("Casgevy (BCL11A)", "CTAACAGTTGCTTTTATCAC", "AGG"),
        ("NTLA-2001 (TTR)", "TCTTGTTTTCGCTGCAGAAA", "TGG"),
        ("BRAF V600E", "GGTGATTTTGGTCTAGCTAC", "AGG"),
    )

    def __init__(
        self,
        target_guide: str = "GAGTCCGAGCAGAAGAAGAA",
        pam_motif: str = "NGG",
        export_path: str = "geneweaver_export.csv",
        fasta_path: str = "data/benchmark_1000000_bp.fa",
        nuclease_id: str = "sp_cas9",
        include_bulges: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target_guide = target_guide
        self.pam_motif = pam_motif
        self.export_path = export_path
        self.fasta_path = fasta_path
        self.nuclease_id = nuclease_id
        self.include_bulges = include_bulges
        self.monitor = HardwareMonitor(device_ids=[0, 1])
        self.candidates: List[OffTargetHit] = []
        self.visible_candidates: List[OffTargetHit] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="telemetry_deck"):
            yield GpuTelemetryCard(device_id=0, name="RTX 4090", id="gpu_card_0")
            yield GpuTelemetryCard(device_id=1, name="RTX 4090", id="gpu_card_1")

        with Vertical(id="progress_container"):
            yield Label("[bold white]Whole-Genome Alignment Progress[/bold white]", id="progress_label")
            yield Label("", id="guide_telemetry_bar")
            yield ProgressBar(total=100, show_eta=True, id="main_progress")

        with Vertical(id="table_container"):
            yield DataTable(id="candidate_table")

        with Vertical(id="inspector_container"):
            yield AlignmentVisualizer(id="dna_inspector")

        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("Locus Coordinate", "Strand", "Bulge", "Mismatches", "Hsu-Zhang Score", "Risk Tier", "Sequence")
        table.cursor_type = "row"

        sample_hits = [
            OffTargetHit("chr7", 142509211, "(+)", 1, "GAGTCCGAGCAGTAGAAGAAGGG", 0.842, "HIGH_RISK"),
            OffTargetHit("chr3", 84112904, "(-)", 2, "AAGTCCGAGCAGTAGAAGAATGG", 0.485, "MODERATE_RISK"),
            OffTargetHit("chr11", 2410512, "(+)", 2, "GAGTCCGAGCAGTAGAAGATGGG", 0.391, "MODERATE_RISK"),
            OffTargetHit("chrX", 49182340, "(+)", 3, "TAGTCCGAGCAGTAGAAGAAAGG", 0.114, "LOW_RISK"),
        ]
        self.candidates = sample_hits
        self._apply_filter_and_refresh_table()

        inspector = self.query_one(AlignmentVisualizer)
        inspector.target_guide = self.target_guide
        inspector.pam_motif = self.pam_motif
        self._refresh_guide_telemetry()

        self.run_worker(self._telemetry_worker, thread=True)

    def _refresh_guide_telemetry(self) -> None:
        """Updates the biophysical guide strip and AlignmentVisualizer fold overlay."""
        try:
            from geneweaver.biology.on_target import evaluate_on_target_efficiency
            from geneweaver.biology.rna_folding import predict_sgrna_folding

            ot = evaluate_on_target_efficiency(self.target_guide, self.pam_motif, nuclease_id=self.nuclease_id)
            fold = predict_sgrna_folding(self.target_guide, nuclease_id=self.nuclease_id, suggest_rescues=False)
            bar = self.query_one("#guide_telemetry_bar", Label)
            fold_color = "green" if fold.structural_integrity_score >= 78 else ("yellow" if fold.structural_integrity_score >= 52 else "red")
            bar.update(
                f"[dim]Guide:[/dim] [bold cyan]{self.target_guide}[/bold cyan] ([magenta]{self.pam_motif}[/magenta]) · "
                f"Doench: [bold green]{ot.score}/100[/bold green] · GC: [bold]{ot.gc_content_pct}%[/bold] · "
                f"Tm: [bold]{ot.melting_temp_c}°C[/bold] · "
                f"RNA Fold: [{fold_color}]{fold.structural_integrity_score}/100 ({fold.spacer_self_delta_g:+.1f} kcal/mol)[/{fold_color}] · "
                f"Seed Access: [bold]{fold.seed_accessibility_pct}%[/bold]"
            )
            inspector = self.query_one(AlignmentVisualizer)
            inspector.dot_bracket = fold.dot_bracket_spacer
        except Exception:
            pass

    def filtered_candidates(self) -> List[OffTargetHit]:
        """Returns candidates matching the active risk filter and sort order."""
        if self.risk_filter == "HIGH_RISK":
            items = [h for h in self.candidates if h.risk_tier == "HIGH_RISK"]
        elif self.risk_filter == "MODERATE+":
            items = [h for h in self.candidates if h.risk_tier in ("HIGH_RISK", "MODERATE_RISK")]
        else:
            items = list(self.candidates)

        if self.sort_mode == "MM_ASC":
            items.sort(key=lambda h: (h.mismatches, -h.hsu_score))
        elif self.sort_mode == "POS_ASC":
            items.sort(key=lambda h: (h.chrom_name, h.global_pos))
        else:
            items.sort(key=lambda h: h.hsu_score, reverse=True)
        return items

    def _apply_filter_and_refresh_table(self) -> None:
        """Populates the DataTable with filtered hits and updates the AlignmentVisualizer."""
        self.visible_candidates = self.filtered_candidates()
        high_n = sum(1 for h in self.candidates if h.risk_tier == "HIGH_RISK")
        mod_n = sum(1 for h in self.candidates if h.risk_tier == "MODERATE_RISK")
        low_n = len(self.candidates) - high_n - mod_n
        bulge_tag = "[green]ON[/green]" if self.include_bulges else "[dim]OFF[/dim]"
        try:
            table = self.query_one(DataTable)
            table.clear()
            for h in self.visible_candidates:
                table.add_row(
                    f"{h.chrom_name}:{h.global_pos:,}",
                    h.strand,
                    h.bulge_type,
                    str(h.mismatches),
                    f"{h.hsu_score:.4f}",
                    h.risk_tier,
                    h.sequence,
                )
            inspector = self.query_one(AlignmentVisualizer)
            inspector.selected_hit = self.visible_candidates[0] if self.visible_candidates else None
            label = self.query_one("#progress_label", Label)
            label.update(
                f"[bold white]Candidates[/bold white] [cyan]{len(self.visible_candidates)}[/cyan]/{len(self.candidates)} "
                f"([red]H:{high_n}[/red] [yellow]M:{mod_n}[/yellow] [green]L:{low_n}[/green]) · "
                f"Preset: [green]{self.active_preset_name}[/green] · "
                f"Nuc: [magenta]{self.nuclease_id}[/magenta] · "
                f"Filter: [yellow]{self.risk_filter}[/yellow] · "
                f"Sort: [cyan]{self.sort_mode}[/cyan] · Bulges: {bulge_tag}"
            )
        except Exception:
            pass

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """When user clicks or presses Enter on a row, update DNA inspector."""
        row_idx = event.cursor_row
        if 0 <= row_idx < len(self.visible_candidates):
            inspector = self.query_one(AlignmentVisualizer)
            inspector.selected_hit = self.visible_candidates[row_idx]

    def run_fasta_scan(self, fasta_path: Optional[str] = None, max_mismatches: int = 4) -> int:
        """Runs an EngineRouter scan against `fasta_path` and loads discovered hits into `self.candidates`."""
        target_fa = fasta_path or self.fasta_path
        if not target_fa or not os.path.exists(target_fa):
            return 0
        from geneweaver.biology.nucleases import get_supported_nucleases
        from geneweaver.cuda.router import EngineRouter
        from geneweaver.parser.fasta_streamer import FastaStreamer

        nuc = get_supported_nucleases().get(self.nuclease_id)
        pam_orient = nuc.pam_orientation if nuc else "3_PRIME"
        streamer = FastaStreamer(chunk_size=250_000, overlap_bp=max(24, len(self.target_guide) + len(self.pam_motif)))
        res = EngineRouter.align_stream(
            streamer=streamer,
            fasta_path=target_fa,
            target_guide=self.target_guide,
            pam_motif=self.pam_motif,
            max_mismatches=max_mismatches,
            pam_orientation=pam_orient,
            include_bulges=self.include_bulges,
            nuclease_id=self.nuclease_id,
        )
        res.hits.sort(key=lambda h: h.hsu_score, reverse=True)
        self.candidates = res.hits[:200]
        self.total_bp = res.metrics.total_base_pairs
        self.scanned_bp = res.metrics.total_base_pairs
        self._apply_filter_and_refresh_table()
        try:
            self.query_one("#main_progress", ProgressBar).update(total=100, progress=100)
        except Exception:
            pass
        return len(self.candidates)

    def action_cycle_filter(self) -> None:
        """Cycles the active risk filter between ALL, HIGH_RISK, and MODERATE+."""
        idx = self._FILTER_MODES.index(self.risk_filter) if self.risk_filter in self._FILTER_MODES else 0
        self.risk_filter = self._FILTER_MODES[(idx + 1) % len(self._FILTER_MODES)]
        self._apply_filter_and_refresh_table()

    def action_cycle_sort(self) -> None:
        """Cycles candidate table sort order between Hsu Score, Mismatches, and Position."""
        idx = self._SORT_MODES.index(self.sort_mode) if self.sort_mode in self._SORT_MODES else 0
        self.sort_mode = self._SORT_MODES[(idx + 1) % len(self._SORT_MODES)]
        self._apply_filter_and_refresh_table()

    def action_toggle_bulges(self) -> None:
        """Toggles 1-nt DNA/RNA bulge alignment mode for subsequent scans."""
        self.include_bulges = not self.include_bulges
        self._apply_filter_and_refresh_table()

    def action_cycle_nuclease(self) -> None:
        """Cycles the active CRISPR endonuclease system and adjusts guide/PAM defaults."""
        from geneweaver.biology.nucleases import get_supported_nucleases, normalize_guide_for_nuclease

        idx = self._NUCLEASE_CYCLE.index(self.nuclease_id) if self.nuclease_id in self._NUCLEASE_CYCLE else 0
        self.nuclease_id = self._NUCLEASE_CYCLE[(idx + 1) % len(self._NUCLEASE_CYCLE)]
        nuc = get_supported_nucleases()[self.nuclease_id]
        self.pam_motif = nuc.canonical_pam
        self.target_guide = normalize_guide_for_nuclease(self.target_guide, self.nuclease_id)
        try:
            inspector = self.query_one(AlignmentVisualizer)
            inspector.target_guide = self.target_guide
            inspector.pam_motif = self.pam_motif
            inspector.seed_start, inspector.seed_end = nuc.seed_region_range
        except Exception:
            pass
        self._apply_filter_and_refresh_table()
        self._refresh_guide_telemetry()

    def action_cycle_preset(self) -> None:
        """Cycles through clinical CRISPR target presets and updates the active guide/PAM."""
        from geneweaver.biology.nucleases import normalize_guide_for_nuclease

        names = [p[0] for p in self._PRESET_CYCLE]
        idx = names.index(self.active_preset_name) if self.active_preset_name in names else -1
        name, guide_20, pam = self._PRESET_CYCLE[(idx + 1) % len(self._PRESET_CYCLE)]
        self.active_preset_name = name
        self.target_guide = normalize_guide_for_nuclease(guide_20, self.nuclease_id)
        self.pam_motif = pam
        try:
            inspector = self.query_one(AlignmentVisualizer)
            inspector.target_guide = self.target_guide
            inspector.pam_motif = self.pam_motif
        except Exception:
            pass
        self._apply_filter_and_refresh_table()
        self._refresh_guide_telemetry()

    def action_run_scan(self) -> None:
        """Executes a live scan against the configured FASTA path."""
        count = self.run_fasta_scan()
        self.notify(f"Scanned {self.fasta_path}: loaded {count} hit(s).", title="FASTA Scan Complete")

    async def _telemetry_worker(self) -> None:
        """Continuous background thread updating GPU gauges."""
        while self.is_running:
            stats = self.monitor.query_stats()
            if len(stats) > 0:
                card0 = self.query_one("#gpu_card_0", GpuTelemetryCard)
                s0 = stats[0]
                card0.gpu_util = s0.utilization_pct
                card0.vram_percent = s0.vram_percent
                card0.vram_used_gb = s0.vram_used_gb
                card0.vram_total_gb = s0.vram_total_gb
                card0.temp_c = s0.temperature_c
                card0.is_simulated = s0.is_simulated

            if len(stats) > 1:
                card1 = self.query_one("#gpu_card_1", GpuTelemetryCard)
                s1 = stats[1]
                card1.gpu_util = s1.utilization_pct
                card1.vram_percent = s1.vram_percent
                card1.vram_used_gb = s1.vram_used_gb
                card1.vram_total_gb = s1.vram_total_gb
                card1.temp_c = s1.temperature_c
                card1.is_simulated = s1.is_simulated

            await asyncio.sleep(0.15)

    def action_toggle_pause(self) -> None:
        self.is_paused = not self.is_paused
        label = self.query_one("#progress_label", Label)
        if self.is_paused:
            label.update("[bold yellow]Whole-Genome Alignment [PAUSED][/bold yellow]")
        else:
            self._apply_filter_and_refresh_table()

    def export_candidates_bed(self, output_path: Optional[str] = None) -> str:
        """Writes current candidate hits to UCSC BED format and returns the written file path."""
        base = os.path.splitext(output_path or self.export_path)[0] + ".bed"
        with open(base, "w", encoding="utf-8") as fh:
            fh.write(f"#track name=GeneWeaver_OffTargets description='CRISPR Hits for {self.target_guide}' useScore=1\n")
            for h in self.candidates:
                end = h.global_pos + len(h.sequence)
                score_int = int(round(h.hsu_score * 1000))
                strand_char = "-" if "-" in h.strand else "+"
                fh.write(f"{h.chrom_name}\t{h.global_pos}\t{end}\t{h.risk_tier}_M{h.mismatches}\t{score_int}\t{strand_char}\n")
        return base

    def action_export_bed(self) -> None:
        written = self.export_candidates_bed()
        self.notify(
            f"Exported {len(self.candidates)} candidate off-target hit(s) to '{written}'!",
            title="UCSC BED Exported",
        )

    def export_candidates_csv(self, output_path: Optional[str] = None) -> str:
        """Writes current candidate hits to CSV and returns the written file path."""
        target = output_path or self.export_path
        with open(target, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Chromosome", "Position", "Strand", "Bulge_Type", "Mismatches", "Hsu_Score", "Risk_Tier", "Sequence"])
            for h in self.candidates:
                writer.writerow([
                    h.chrom_name, h.global_pos, h.strand, h.bulge_type,
                    h.mismatches, round(h.hsu_score, 4), h.risk_tier, h.sequence,
                ])
        return target

    def action_export_csv(self) -> None:
        written = self.export_candidates_csv()
        self.notify(
            f"Exported {len(self.candidates)} candidate off-target hit(s) to '{written}'!",
            title="Export Completed",
        )
