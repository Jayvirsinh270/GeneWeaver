"""
Phase 1: CPU Baseline Alignment Benchmark Runner.
Executes pure Python and BioPython sequence alignment to establish the baseline
performance metric against which Week 2 GPU acceleration will be evaluated.
"""

import sys
import os
import json
import hashlib
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

# Ensure src/ is on Python search path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import argparse
from geneweaver.parser.mock_genome import generate_mock_chromosome, write_fasta
from geneweaver.parser.fasta_streamer import FastaStreamer
from geneweaver.baseline.cpu_aligner import CpuAligner
from geneweaver.cuda.kernels import CUDA_AVAILABLE
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

def _package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not-installed"


def _environment_metadata() -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "cuda_available": CUDA_AVAILABLE,
        "numpy": _package_version("numpy"),
        "numba": _package_version("numba"),
        "biopython": _package_version("biopython"),
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fasta_file:
        for chunk in iter(lambda: fasta_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_benchmark(
    length_bp: int = 1_000_000,
    chunk_size: int = 250_000,
    guide: str = "GAGTCCGAGCAGAAGAAGAA",
    repeats: int = 3,
    warmups: int = 1,
    seed: int = 42,
    output_json: str = "",
):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if warmups < 0:
        raise ValueError("warmups must be non-negative")

    console.print(Panel.fit(
        "[bold cyan]GeneWeaver Phase 1: CPU Baseline Benchmark[/bold cyan]\n"
        "[dim]Reproducible pure-Python sliding-window baseline[/dim]\n"
        "[yellow]Synthetic genome benchmark - not a clinical or real-genome validation[/yellow]",
        border_style="cyan"
    ))

    # Step 1: Generate Mock Synthetic Chromosome with Injected Spikes
    console.print(f"[bold yellow]1. Generating synthetic benchmark genome ({length_bp:,} bp)...[/bold yellow]")
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    fasta_path = os.path.join(data_dir, f"benchmark_{length_bp}_bp.fa")

    # Injected ground-truth spikes with predetermined mismatches
    known_spikes = [
        (150_000, guide + "AGG"),                             # 0 mismatches (On-target)
        (350_000, guide[:19] + "T" + "AGG"),                   # 1 mismatch (Seed pos 20)
        (550_000, "A" + guide[1:] + "AGG"),                   # 1 mismatch (Distal pos 1)
        (750_000, "A" + guide[1:9] + "T" + guide[10:] + "AGG") # 2 mismatches (Pos 1 & 10)
    ]
    # Filter spikes that fit within requested length
    valid_spikes = [(pos, seq) for pos, seq in known_spikes if pos + len(seq) <= length_bp]

    raw_seq = generate_mock_chromosome(length_bp, spikes=valid_spikes, seed=seed)
    write_fasta(raw_seq, fasta_path, header="chr_benchmark_phase1")
    console.print(f"   [green]Saved FASTA to: {fasta_path}[/green] with {len(valid_spikes)} ground-truth spikes.")

    # Step 2: Initialize FastaStreamer and CpuAligner
    console.print(f"[bold yellow]2. Initializing BioPython FastaStreamer (Chunk Size: {chunk_size:,} bp, Overlap: 22 bp)...[/bold yellow]")
    streamer = FastaStreamer(chunk_size=chunk_size, overlap_bp=22)
    aligner = CpuAligner(target_guide=guide, pam_motif="NGG", max_mismatches=4)

    # Step 3: Warm up and execute repeated alignment scans
    console.print(
        f"[bold yellow]3. Executing {warmups} warm-up and {repeats} measured CPU scans "
        f"over {length_bp:,} bp...[/bold yellow]"
    )
    hits = []
    elapsed_runs = []
    throughput_runs = []
    candidate_runs = []
    high_risk_runs = []
    metrics = None

    for run_index in range(warmups + repeats):
        start = time.perf_counter()
        run_hits, run_metrics = aligner.benchmark_chunk_stream(streamer, fasta_path)
        elapsed = time.perf_counter() - start

        if run_index >= warmups:
            hits = run_hits
            metrics = run_metrics
            elapsed_runs.append(elapsed)
            throughput_runs.append((length_bp / 1_000_000.0) / elapsed)
            candidate_runs.append(run_metrics.total_candidates_found)
            high_risk_runs.append(run_metrics.high_risk_count)

    mean_elapsed = statistics.mean(elapsed_runs)
    median_elapsed = statistics.median(elapsed_runs)
    stdev_elapsed = statistics.pstdev(elapsed_runs) if len(elapsed_runs) > 1 else 0.0
    mean_throughput = statistics.mean(throughput_runs)
    median_throughput = statistics.median(throughput_runs)

    detected_positions = {hit.global_pos for hit in hits}
    missing_spikes = [position for position, _ in valid_spikes if position not in detected_positions]
    if missing_spikes:
        raise RuntimeError(
            f"Benchmark ground-truth failure; missing spike positions: {missing_spikes}"
        )

    # Step 4: Display Benchmark Results Table
    console.print("\n[bold green]✓ CPU Baseline Scan Complete![/bold green]\n")

    metrics_table = Table(title="[bold white]Phase 1: CPU Baseline Performance Metrics[/bold white]", border_style="blue")
    metrics_table.add_column("Metric", style="cyan", justify="left")
    metrics_table.add_column("Measured Value", style="bold yellow", justify="right")
    metrics_table.add_column("Benchmark Target Notes", style="dim white", justify="left")

    metrics_table.add_row("Total Base Pairs", f"{metrics.total_base_pairs:,} bp", "Mock chromosome size")
    metrics_table.add_row("Elapsed Time", f"{metrics.elapsed_seconds:.3f} seconds", "Pure Python CPU execution")
    metrics_table.add_row("Mean Repeated Elapsed", f"{mean_elapsed:.3f} seconds", f"{repeats} measured runs")
    metrics_table.add_row("Median Repeated Elapsed", f"{median_elapsed:.3f} seconds", "Warm-ups excluded")
    metrics_table.add_row("Elapsed Std. Deviation", f"{stdev_elapsed:.3f} seconds", "Population standard deviation")
    metrics_table.add_row("Mean Throughput", f"{mean_throughput:.3f} Mbp/s", "Measured-repeat mean")
    metrics_table.add_row("Median Throughput", f"{median_throughput:.3f} Mbp/s", "Measured-repeat median")
    metrics_table.add_row("Ground-Truth Spikes", f"{len(valid_spikes)} / {len(valid_spikes)}", "All expected positions detected")
    metrics_table.add_row("Throughput (bp/s)", f"{metrics.throughput_bp_per_sec:,.0f} bp/s", "Base pairs processed / sec")
    metrics_table.add_row("Throughput (Mbp/s)", f"{metrics.throughput_mbp_per_sec:.3f} Mbp/s", "Industry comparison standard")
    metrics_table.add_row("Candidates Found", f"{metrics.total_candidates_found:,}", f"Hits with <= 4 mismatches")
    metrics_table.add_row("High-Risk Hits (S >= 0.5)", f"{metrics.high_risk_count:,}", "Severe off-target mutations")

    console.print(metrics_table)

    # Display Top Hits Table
    if hits:
        hits_table = Table(title="[bold white]Sample Detected Off-Target Candidates[/bold white]", border_style="magenta")
        hits_table.add_column("Locus Coordinate", style="cyan")
        hits_table.add_column("Strand", style="dim")
        hits_table.add_column("Mismatches", style="yellow", justify="center")
        hits_table.add_column("Hsu-Zhang Score", style="bold green", justify="right")
        hits_table.add_column("Risk Tier", style="bold")
        hits_table.add_column("Aligned 23-bp Sequence", style="white")

        for h in hits[:10]:
            risk_style = "bold red" if h.risk_tier == "HIGH_RISK" else ("yellow" if h.risk_tier == "MODERATE_RISK" else "green")
            hits_table.add_row(
                f"{h.chrom_name}:{h.global_pos:,}",
                h.strand,
                str(h.mismatches),
                f"{h.hsu_score:.4f}",
                f"[{risk_style}]{h.risk_tier}[/{risk_style}]",
                h.sequence
            )
        console.print(hits_table)

    benchmark_report = {
        "benchmark": "GeneWeaver CPU Baseline",
        "synthetic": True,
        "clinical_validation": False,
        "configuration": {
            "length_bp": length_bp,
            "chunk_size": chunk_size,
            "guide": guide,
            "pam": "NGG",
            "max_mismatches": 4,
            "seed": seed,
            "warmups": warmups,
            "repeats": repeats,
        },
        "environment": _environment_metadata(),
        "input": {
            "fasta_path": fasta_path,
            "sha256": _sha256(fasta_path),
            "ground_truth_positions": [position for position, _ in valid_spikes],
        },
        "results": {
            "elapsed_seconds_runs": elapsed_runs,
            "throughput_mbp_per_sec_runs": throughput_runs,
            "candidate_count_runs": candidate_runs,
            "high_risk_count_runs": high_risk_runs,
            "mean_elapsed_seconds": mean_elapsed,
            "median_elapsed_seconds": median_elapsed,
            "elapsed_seconds_pstdev": stdev_elapsed,
            "mean_throughput_mbp_per_sec": mean_throughput,
            "median_throughput_mbp_per_sec": median_throughput,
            "ground_truth_verified": True,
        },
    }

    if output_json:
        os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as report_file:
            json.dump(benchmark_report, report_file, indent=2)
        console.print(f"[green]Benchmark JSON written to: {output_json}[/green]")

    return metrics

def main():
    parser = argparse.ArgumentParser(description="GeneWeaver Phase 1: CPU Baseline Benchmark")
    parser.add_argument("--length", type=int, default=1_000_000, help="Genome sequence length in bp (default: 1,000,000)")
    parser.add_argument("--chunk-size", type=int, default=250_000, help="Streaming chunk size (default: 250,000)")
    parser.add_argument("--guide", type=str, default="GAGTCCGAGCAGAAGAAGAA", help="Target guide 20nt")
    parser.add_argument("--repeats", type=int, default=3, help="Number of measured runs")
    parser.add_argument("--warmups", type=int, default=1, help="Number of warm-up runs")
    parser.add_argument("--seed", type=int, default=42, help="Synthetic genome random seed")
    parser.add_argument(
        "--output-json",
        type=str,
        default="benchmarks/results/cpu_baseline.json",
        help="JSON benchmark report path",
    )
    args = parser.parse_args()

    run_benchmark(
        length_bp=args.length,
        chunk_size=args.chunk_size,
        guide=args.guide,
        repeats=args.repeats,
        warmups=args.warmups,
        seed=args.seed,
        output_json=args.output_json,
    )

if __name__ == "__main__":
    main()
