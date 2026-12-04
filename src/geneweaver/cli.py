"""
GeneWeaver Unified Command-Line Interface (CLI).
Provides entry points for CPU benchmarks, accelerated multi-nuclease alignment scans,
gene/Ensembl sgRNA discovery, REST API server, TUI dashboard, and Web GUI.
"""

import argparse
import csv
import json
import os
import subprocess
import sys

# Ensure project root and src/ are in sys.path
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("src"))


def _export_scan_results(hits, output_path: str, guide: str) -> None:
    """Exports CLI scan hits to CSV, JSON, or UCSC BED based on file extension."""
    ext = os.path.splitext(output_path)[1].lower()
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if ext == ".json":
        payload = [
            {
                "chromosome": h.chrom_name,
                "position": h.global_pos,
                "strand": h.strand,
                "bulge_type": h.bulge_type,
                "mismatches": h.mismatches,
                "hsu_score": round(h.hsu_score, 4),
                "risk_tier": h.risk_tier,
                "sequence": h.sequence,
            }
            for h in hits
        ]
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    elif ext == ".bed":
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(
                f"#track name=GeneWeaver_OffTargets description='CRISPR Hits for {guide}' useScore=1\n"
            )
            for h in hits:
                end = h.global_pos + len(h.sequence)
                score_int = int(round(h.hsu_score * 1000))
                strand_char = "-" if "-" in h.strand else "+"
                fh.write(
                    f"{h.chrom_name}\t{h.global_pos}\t{end}\t"
                    f"{h.risk_tier}_M{h.mismatches}\t{score_int}\t{strand_char}\n"
                )
    else:
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "Chromosome", "Position", "Strand", "Bulge_Type",
                "Mismatches", "Hsu_Score", "Risk_Tier", "Sequence",
            ])
            for h in hits:
                writer.writerow([
                    h.chrom_name, h.global_pos, h.strand, h.bulge_type,
                    h.mismatches, round(h.hsu_score, 4), h.risk_tier, h.sequence,
                ])


def cmd_benchmark_cpu(args):
    """Executes Phase 1 CPU baseline benchmark."""
    from benchmarks.run_cpu_baseline import run_benchmark

    run_benchmark(
        length_bp=args.length,
        chunk_size=args.chunk_size,
        guide=args.guide,
        repeats=getattr(args, "repeats", 3),
        warmups=getattr(args, "warmups", 1),
        seed=getattr(args, "seed", 42),
        output_json=getattr(args, "output_json", ""),
    )


def cmd_scan(args):
    """Executes CRISPR off-target alignment scan via Web, TUI, or accelerated headless EngineRouter."""
    if args.web:
        print("[GeneWeaver] Launching Modern Web GUI Dashboard...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "src/geneweaver/web/app.py"])
        return

    if args.tui:
        print("[GeneWeaver] Launching Textual Terminal TUI Dashboard...")
        from geneweaver.tui.app import GeneWeaverApp

        app = GeneWeaverApp(target_guide=args.guide, pam_motif=args.pam)
        app.run()
        return

    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.nucleases import get_supported_nucleases
    from geneweaver.biology.on_target import evaluate_on_target_efficiency
    from geneweaver.cuda.router import EngineRouter
    from geneweaver.parser.fasta_streamer import FastaStreamer
    from geneweaver.parser.validator import (
        validate_and_clean_guide,
        validate_and_clean_pam,
        validate_fasta_file,
    )

    console = Console()
    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(args.nuclease, nuc_dict["sp_cas9"])
    pam = args.pam if args.pam else nuc.canonical_pam

    clean_guide = validate_and_clean_guide(args.guide, expected_length=nuc.guide_length_nt)
    clean_pam = validate_and_clean_pam(pam)
    validate_fasta_file(args.fasta)

    streamer = FastaStreamer(
        chunk_size=args.chunk_size,
        overlap_bp=max(24, nuc.guide_length_nt + len(clean_pam)),
    )
    scan_res = EngineRouter.align_stream(
        streamer=streamer,
        fasta_path=args.fasta,
        target_guide=clean_guide,
        pam_motif=clean_pam,
        max_mismatches=args.mismatches,
        pam_orientation=nuc.pam_orientation,
        scan_reverse_strand=not args.no_reverse_strand,
        include_bulges=args.include_bulges,
        nuclease_id=nuc.id,
    )

    hits = [h for h in scan_res.hits if h.hsu_score >= args.min_score]
    hits.sort(key=lambda h: h.hsu_score, reverse=True)
    m = scan_res.metrics
    on_target = evaluate_on_target_efficiency(clean_guide, clean_pam)

    console.print(
        Panel.fit(
            f"[bold cyan]GeneWeaver Alignment Scan Complete[/bold cyan]\n"
            f"Backend: [bold green]{scan_res.backend_name}[/bold green] | "
            f"Nuclease: [bold]{nuc.name}[/bold] ({clean_pam})\n"
            f"Sequence: [bold]{m.total_base_pairs:,} bp[/bold] in [bold yellow]{m.elapsed_seconds:.3f}s[/bold yellow] "
            f"([bold]{m.throughput_mbp_per_sec:.2f} Mbp/s[/bold])\n"
            f"On-Target Score: [bold]{on_target.score}/100 ({on_target.tier})[/bold] | "
            f"Filtered Hits: [bold]{len(hits)}[/bold] (High Risk: [bold red]{sum(1 for h in hits if h.risk_tier == 'HIGH_RISK')}[/bold red])",
            border_style="cyan",
        )
    )

    if hits:
        table = Table(title="Top CRISPR Alignment Candidates", border_style="blue")
        table.add_column("Locus", style="cyan")
        table.add_column("Strand", justify="center")
        table.add_column("Bulge", justify="center")
        table.add_column("MM", justify="right")
        table.add_column("Hsu Score", justify="right", style="bold")
        table.add_column("Risk Tier", justify="center")
        table.add_column("Sequence", style="dim")

        tier_styles = {
            "HIGH_RISK": "[bold red]HIGH_RISK[/bold red]",
            "MODERATE_RISK": "[bold yellow]MODERATE_RISK[/bold yellow]",
            "LOW_RISK": "[cyan]LOW_RISK[/cyan]",
            "BENIGN": "[green]BENIGN[/green]",
        }
        for h in hits[:15]:
            table.add_row(
                f"{h.chrom_name}:{h.global_pos:,}",
                h.strand,
                h.bulge_type,
                str(h.mismatches),
                f"{h.hsu_score:.4f}",
                tier_styles.get(h.risk_tier, h.risk_tier),
                h.sequence,
            )
        console.print(table)

    if args.output:
        _export_scan_results(hits, args.output, clean_guide)
        console.print(f"[bold green]Exported {len(hits)} hit(s) to {args.output}[/bold green]")


def cmd_search_gene(args):
    """Searches curated clinical genes or live Ensembl REST API and designs lead sgRNAs."""
    from rich.console import Console
    from rich.table import Table
    from geneweaver.biology.gene_search import (
        extract_and_design_sgrnas_for_gene,
        search_genes_with_ensembl,
    )
    from geneweaver.biology.nucleases import get_supported_nucleases

    console = Console()
    nuc_dict = get_supported_nucleases()
    nuc = nuc_dict.get(args.nuclease, nuc_dict["sp_cas9"])
    matches = search_genes_with_ensembl(
        args.query, species=args.species, allow_live_ensembl=args.live
    )

    if not matches:
        console.print(f"[yellow]No matching targets found for '{args.query}'.[/yellow]")
        return

    for entry in matches[:3]:
        cands = extract_and_design_sgrnas_for_gene(
            entry,
            target_pam=nuc.canonical_pam,
            max_candidates=args.top,
            pam_orientation=nuc.pam_orientation,
            guide_length=nuc.guide_length_nt,
        )
        table = Table(
            title=f"{entry.gene_symbol} ({entry.chromosome}) — {entry.disease_indication} [{entry.source}]",
            border_style="green",
        )
        table.add_column("Rank", justify="right")
        table.add_column("Guide Spacer", style="bold cyan")
        table.add_column("PAM", style="magenta")
        table.add_column("Strand", justify="center")
        table.add_column("Doench '16", justify="right")
        table.add_column("GC%", justify="right")
        table.add_column("Tm (°C)", justify="right")
        for c in cands:
            table.add_row(
                str(c.rank),
                c.guide_seq,
                c.pam,
                c.strand,
                f"{c.on_target_score} ({c.on_target_tier})",
                f"{c.gc_pct}%",
                f"{c.melting_temp}°C",
            )
        console.print(table)


def cmd_serve_api(args):
    """Starts the GeneWeaver FastAPI REST microservice via Uvicorn."""
    import uvicorn

    print(f"[GeneWeaver] Starting FastAPI REST Microservice at http://{args.host}:{args.port} ...")
    uvicorn.run("geneweaver.api.app:app", host=args.host, port=args.port, reload=args.reload)


def main():
    parser = argparse.ArgumentParser(
        prog="geneweaver",
        description="GeneWeaver: GPU-Accelerated CRISPR Off-Target Alignment Engine",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Subcommand: benchmark-cpu
    p_bench = subparsers.add_parser("benchmark-cpu", help="Run Phase 1 CPU Baseline Benchmark")
    p_bench.add_argument("--length", type=int, default=1_000_000, help="Benchmark sequence length in bp")
    p_bench.add_argument("--chunk-size", type=int, default=250_000, help="Streaming chunk size")
    p_bench.add_argument("--guide", type=str, default="GAGTCCGAGCAGAAGAAGAA", help="Target guide 20nt")
    p_bench.add_argument("--repeats", type=int, default=3, help="Number of measured runs")
    p_bench.add_argument("--warmups", type=int, default=1, help="Number of warm-up runs")
    p_bench.add_argument("--seed", type=int, default=42, help="Synthetic genome random seed")
    p_bench.add_argument("--output-json", type=str, default="", help="JSON benchmark report path")

    # Subcommand: scan
    p_scan = subparsers.add_parser("scan", help="Run alignment scan")
    p_scan.add_argument("--fasta", type=str, default="data/benchmark_1000000_bp.fa", help="Path to FASTA file")
    p_scan.add_argument("--guide", type=str, default="GAGTCCGAGCAGAAGAAGAA", help="Target guide spacer")
    p_scan.add_argument("--pam", type=str, default="", help="PAM motif (defaults to nuclease canonical PAM)")
    p_scan.add_argument("--nuclease", type=str, default="sp_cas9", help="Nuclease ID (sp_cas9, hifi_cas9, spry_cas9, cas12a_cpf1, sa_cas9, cas_mini)")
    p_scan.add_argument("--mismatches", type=int, default=4, help="Max mismatches (0-6)")
    p_scan.add_argument("--min-score", type=float, default=0.01, help="Min Hsu-Zhang score filter")
    p_scan.add_argument("--include-bulges", action="store_true", help="Include 1-nt DNA/RNA bulge alignments")
    p_scan.add_argument("--no-reverse-strand", action="store_true", help="Scan (+) sense strand only")
    p_scan.add_argument("--chunk-size", type=int, default=5_000_000, help="Genomic chunk size")
    p_scan.add_argument("--output", type=str, default="", help="Optional export file path (.csv, .json, or .bed)")
    p_scan.add_argument("--tui", action="store_true", help="Launch interactive Terminal TUI")
    p_scan.add_argument("--web", action="store_true", help="Launch interactive Web GUI")

    # Subcommand: search-gene
    p_gene = subparsers.add_parser("search-gene", help="Search genes/diseases and auto-design lead sgRNAs")
    p_gene.add_argument("query", type=str, help="Gene symbol or disease indication (e.g., HBB, EGFR, Huntington)")
    p_gene.add_argument("--nuclease", type=str, default="sp_cas9", help="Nuclease system ID")
    p_gene.add_argument("--species", type=str, default="homo_sapiens", help="Ensembl species name")
    p_gene.add_argument("--live", action="store_true", help="Allow live Ensembl REST API query on miss")
    p_gene.add_argument("--top", type=int, default=5, help="Max designed sgRNAs per gene")

    # Subcommand: serve-api
    p_api = subparsers.add_parser("serve-api", help="Launch GeneWeaver FastAPI REST service")
    p_api.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    p_api.add_argument("--port", type=int, default=8000, help="Bind port")
    p_api.add_argument("--reload", action="store_true", help="Enable hot reload")

    args = parser.parse_args()
    if args.command == "benchmark-cpu":
        cmd_benchmark_cpu(args)
    elif args.command == "scan":
        cmd_scan(args)
    elif args.command == "search-gene":
        cmd_search_gene(args)
    elif args.command == "serve-api":
        cmd_serve_api(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
