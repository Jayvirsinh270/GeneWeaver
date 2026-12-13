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
        from geneweaver.biology.nucleases import get_supported_nucleases, normalize_guide_for_nuclease
        from geneweaver.tui.app import GeneWeaverApp

        nuc_dict = get_supported_nucleases()
        nuc = nuc_dict.get(args.nuclease, nuc_dict["sp_cas9"])
        pam = args.pam if args.pam else nuc.canonical_pam
        guide = normalize_guide_for_nuclease(args.guide, nuc.id)
        app = GeneWeaverApp(
            target_guide=guide,
            pam_motif=pam,
            fasta_path=args.fasta,
            nuclease_id=nuc.id,
            include_bulges=args.include_bulges,
        )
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
    on_target = evaluate_on_target_efficiency(clean_guide, clean_pam, nuclease_id=nuc.id)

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
            nuclease_id=nuc.id,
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


def cmd_screen_batch(args):
    """Screens multiple candidate sgRNAs in batch against a FASTA file and prints a ranked Rich table."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.batch_screener import screen_guides_batch

    console = Console()
    guides = []
    if args.guides_file:
        with open(args.guides_file, "r", encoding="utf-8") as fh:
            guides.extend(line.strip() for line in fh if line.strip())
    if args.guides:
        guides.extend(g.strip() for g in args.guides.split(",") if g.strip())

    report = screen_guides_batch(
        guides=guides,
        fasta_path=args.fasta,
        pam_motif=args.pam or None,
        max_mismatches=args.mismatches,
        nuclease_id=args.nuclease,
        include_bulges=args.include_bulges,
    )

    console.print(Panel.fit(f"[bold cyan]Batch Multi-Guide Screen[/bold cyan]\n{report.executive_summary}", border_style="cyan"))
    table = Table(title="Ranked Candidate Guide Leaderboard", border_style="green")
    table.add_column("Rank", justify="right")
    table.add_column("Guide Spacer", style="bold cyan")
    table.add_column("Composite", justify="right", style="bold green")
    table.add_column("Specificity", justify="right")
    table.add_column("On-Target", justify="right")
    table.add_column("Off-Targets", justify="right")
    table.add_column("High Risk", justify="right", style="bold red")
    table.add_column("Verdict")

    for r in report.results:
        table.add_row(
            str(r.rank),
            r.guide_seq,
            f"{r.composite_lead_score:.1f}",
            f"{r.genome_specificity_index:.1f}",
            f"{r.on_target_score:.1f}",
            str(r.total_off_targets),
            str(r.high_risk_off_targets),
            r.clinical_verdict,
        )
    console.print(table)

    if args.output:
        parent = os.path.dirname(args.output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if args.output.lower().endswith(".json"):
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump([r.__dict__ for r in report.results], fh, indent=2)
        else:
            with open(args.output, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([
                    "Rank", "Guide_Seq", "Composite_Score", "Specificity_Index",
                    "On_Target_Score", "Total_Off_Targets", "High_Risk_Off", "Clinical_Verdict",
                ])
                for r in report.results:
                    writer.writerow([
                        r.rank, r.guide_seq, r.composite_lead_score, r.genome_specificity_index,
                        r.on_target_score, r.total_off_targets, r.high_risk_off_targets, r.clinical_verdict,
                    ])
        console.print(f"[bold green]Exported batch leaderboard to {args.output}[/bold green]")


def cmd_multiplex(args):
    """Evaluates multiplex CRISPR cocktail compatibility and chromosomal translocation risk."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.multiplex import (
        MultiplexTargetInput,
        analyze_multiplex_panel,
        get_multiplex_clinical_cocktails,
    )

    console = Console()
    cocktails = get_multiplex_clinical_cocktails()
    if args.cocktail in cocktails:
        c = cocktails[args.cocktail]
        targets = [MultiplexTargetInput(**t) for t in c["targets"]]
        nuclease_id = args.nuclease or c["nuclease_id"]
    else:
        raw_items = [g.strip() for g in args.guides.split(",") if g.strip()]
        targets = [
            MultiplexTargetInput(label=f"Target-{i+1}", guide_seq=g, chromosome=f"chr{i+1}", cut_pos=1_000_000 + i * 100)
            for i, g in enumerate(raw_items)
        ]
        nuclease_id = args.nuclease or "sp_cas9"

    rep = analyze_multiplex_panel(targets, nuclease_id=nuclease_id, is_dsb_nuclease=not args.dsb_free)
    console.print(
        Panel.fit(
            f"[bold cyan]Multiplex Translocation & Compatibility Audit[/bold cyan]\n"
            f"{rep.executive_summary}\n"
            f"Tm Spread: {rep.tm_spread_c}°C | Payload: {rep.estimated_payload_kb} kb "
            f"(AAV {'OK' if rep.aav_packaging_feasible else 'Exceeds 4.7 kb'})",
            border_style="magenta",
        )
    )
    table = Table(title="Pairwise Interaction & Rearrangement Matrix", border_style="yellow")
    table.add_column("Pair", style="cyan")
    table.add_column("Interaction Type")
    table.add_column("Hazard Score", justify="right", style="bold")
    table.add_column("Dimer (bp)", justify="right")
    table.add_column("Tier", justify="center")
    for pr in rep.pairwise_risks:
        table.add_row(
            pr.pair_label,
            pr.interaction_type,
            f"{pr.translocation_risk_score:.1f}/100",
            str(pr.dimer_complementarity_bp),
            pr.risk_tier,
        )
    console.print(table)


def cmd_tile_gene(args):
    """Tiles a gene or FASTA/sequence for all PAM-anchored sgRNAs ranked by efficacy, frameshift KO & cloning QC."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.gene_search import GENE_DATABASE
    from geneweaver.biology.guide_tiler import tile_sequence_sgrnas

    console = Console()
    key = args.target.upper().strip()
    if os.path.exists(args.target):
        with open(args.target, "r", encoding="utf-8", errors="replace") as fh:
            seq = "".join(ln.strip() for ln in fh if not ln.startswith(">"))
        target_name = os.path.basename(args.target)
    elif key in GENE_DATABASE:
        entry = GENE_DATABASE[key]
        seq = entry.target_exon_sequence
        target_name = f"{entry.gene_symbol} ({entry.chromosome})"
    else:
        seq = args.target
        target_name = "Custom Sequence"

    rep = tile_sequence_sgrnas(
        sequence=seq,
        target_name=target_name,
        nuclease_id=args.nuclease,
        pam_motif=args.pam or None,
        max_candidates=args.top,
        require_cloning_clean=args.clean_only,
    )

    console.print(Panel.fit(f"[bold cyan]Whole-Gene sgRNA Tiler[/bold cyan]\n{rep.executive_summary}", border_style="cyan"))
    table = Table(title=f"Top Tiled sgRNA Leads ({rep.nuclease_name})", border_style="green")
    table.add_column("Rank", justify="right")
    table.add_column("Guide Spacer", style="bold cyan")
    table.add_column("PAM", style="magenta")
    table.add_column("Strand", justify="center")
    table.add_column("Score", justify="right", style="bold green")
    table.add_column("Doench '16", justify="right")
    table.add_column("Frameshift%", justify="right")
    table.add_column("Cloning QC", justify="center")

    for c in rep.candidates:
        qc_str = "[green]CLEAN[/green]" if c.cloning_compatible else "[yellow]HAZARD[/yellow]"
        table.add_row(
            str(c.rank),
            c.guide_seq,
            c.pam,
            c.strand,
            f"{c.therapeutic_score:.1f}",
            f"{c.on_target_score:.1f}",
            f"{c.frameshift_pct:.1f}%",
            qc_str,
        )
    console.print(table)

    if args.output:
        parent = os.path.dirname(args.output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if args.output.lower().endswith(".json"):
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump([c.__dict__ for c in rep.candidates], fh, indent=2)
        else:
            with open(args.output, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([
                    "Rank", "Guide_Seq", "PAM", "Strand", "Cut_Pos", "CDS_Pct",
                    "Therapeutic_Score", "On_Target", "Frameshift_Pct", "Cloning_Compatible",
                ])
                for c in rep.candidates:
                    writer.writerow([
                        c.rank, c.guide_seq, c.pam, c.strand, c.cut_pos, c.cds_position_pct,
                        c.therapeutic_score, c.on_target_score, c.frameshift_pct, c.cloning_compatible,
                    ])
        console.print(f"[bold green]Exported {len(rep.candidates)} tiled guide(s) to {args.output}[/bold green]")


def cmd_design_hdr(args):
    """Designs an HDR ssODN/dsDNA knock-in donor with silent PAM shield and RFLP screening."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.hdr_designer import design_hdr_donor, get_clinical_hdr_benchmarks

    console = Console()
    benchmarks = get_clinical_hdr_benchmarks()
    if args.context:
        ctx = args.context
        cut_idx = args.cut_index if args.cut_index is not None else len(ctx) // 2
        edit_type = args.edit_type
        desired = args.desired
        offset = args.offset
        fmt = args.format
        frame = args.frame
    else:
        b = benchmarks.get(args.preset, benchmarks["hbb_sickle_correction"])
        ctx = str(b["context_dna"])
        cut_idx = int(b["cut_index"])
        edit_type = args.edit_type or str(b["edit_type"])
        desired = args.desired or str(b["desired_seq"])
        offset = args.offset if args.offset is not None else int(b["edit_offset"])
        fmt = args.format or str(b["donor_format"])
        frame = args.frame if args.frame is not None else b["reading_frame_offset"]

    res = design_hdr_donor(
        target_context_dna=ctx,
        cut_index=cut_idx,
        edit_type=edit_type,
        desired_sequence=desired,
        edit_offset_from_cut=offset,
        donor_format=fmt,
        silent_pam_block=not args.no_silent_shield,
        reading_frame_offset=frame,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]HDR Knock-In Donor Architect[/bold cyan]\n"
            f"Format: [bold]{res.donor_format}[/bold] ({res.total_donor_length_bp} nt) | "
            f"Predicted HDR: [bold green]{res.predicted_hdr_efficiency_pct}%[/bold green] ({res.hdr_quality_tier})\n"
            f"PAM Shield: [bold]{'ACTIVE' if res.re_cut_risk_prevented else 'UNSHIELDED'}[/bold] — {res.silent_mutation.mechanism}",
            border_style="cyan",
        )
    )

    table = Table(title="Donor Template Blueprint", border_style="green")
    table.add_column("Segment", style="cyan")
    table.add_column("Length", justify="right")
    table.add_column("GC%", justify="right")
    table.add_column("5' -> 3' Sequence", style="bold")
    table.add_row("Left Homology Arm", f"{len(res.left_arm_seq)} nt", f"{res.left_arm_gc_pct}%", res.left_arm_seq)
    table.add_row(f"Edit ({res.edit_type})", f"{len(res.payload_seq)} nt", "-", res.payload_seq or f"[DEL]")
    table.add_row("Right Homology Arm", f"{len(res.right_arm_seq)} nt", f"{res.right_arm_gc_pct}%", res.right_arm_seq)
    console.print(table)

    if res.diagnostic_enzymes:
        rflp_str = ", ".join(f"{d.enzyme} ({d.change_type}: {d.wt_count}->{d.hdr_count})" for d in res.diagnostic_enzymes)
        console.print(f"[bold magenta]Diagnostic RFLP Sites:[/bold magenta] {rflp_str}")

    if args.output:
        parent = os.path.dirname(args.output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        out_l = args.output.lower()
        if out_l.endswith(".json"):
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "donor_format": res.donor_format,
                        "total_donor_length_bp": res.total_donor_length_bp,
                        "predicted_hdr_efficiency_pct": res.predicted_hdr_efficiency_pct,
                        "full_donor_seq": res.full_donor_seq,
                        "antisense_donor_seq": res.antisense_donor_seq,
                        "silent_mutation": res.silent_mutation.__dict__,
                    },
                    fh,
                    indent=2,
                )
        elif out_l.endswith((".fa", ".fasta")):
            with open(args.output, "w", encoding="utf-8") as fh:
                fh.write(f">GeneWeaver_HDR_Sense\n{res.full_donor_seq}\n>GeneWeaver_HDR_Antisense\n{res.antisense_donor_seq}\n")
        else:
            with open(args.output, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Format", "Length_nt", "HDR_Est_Pct", "Sense_Donor", "Antisense_Donor"])
                writer.writerow([res.donor_format, res.total_donor_length_bp, res.predicted_hdr_efficiency_pct, res.full_donor_seq, res.antisense_donor_seq])
        console.print(f"[bold green]Exported HDR donor template to {args.output}[/bold green]")


def cmd_design_oligos(args):
    """Designs Golden Gate cloning oligo duplexes and RNP stoichiometry for a guide."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.cloning_designer import calculate_rnp_formulation, design_cloning_oligos

    console = Console()
    oligo = design_cloning_oligos(
        guide_seq=args.guide,
        vector_id=args.vector,
        nuclease_id=args.nuclease,
        enforce_u6_g=not args.no_u6_g,
    )
    rnp = calculate_rnp_formulation(
        nuclease_id=args.nuclease,
        reaction_count=args.rxns,
    )

    qc_tag = "[bold green]CLONING COMPATIBLE[/bold green]" if oligo.cloning_compatible else "[bold yellow]CHECK WARNINGS[/bold yellow]"
    console.print(
        Panel.fit(
            f"[bold cyan]Wet-Lab Cloning Oligo & RNP Architect[/bold cyan]\n"
            f"Vector: [bold]{oligo.vector_name}[/bold] ({oligo.restriction_enzyme}) | QC: {qc_tag}\n"
            f"Nuclease: [bold]{oligo.nuclease_name}[/bold] | U6 5'-G Prepended: [bold]{'Yes' if oligo.u6_5prime_g_prepended else 'No'}[/bold]",
            border_style="cyan",
        )
    )

    table = Table(title="Synthesizable Oligo Pair & RNP Mix", border_style="green")
    table.add_column("Item", style="cyan")
    table.add_column("Details", style="bold")
    table.add_row(f"Sense Oligo ({oligo.sense_length_nt} nt)", oligo.sense_oligo_5to3)
    table.add_row(f"Antisense Oligo ({oligo.antisense_length_nt} nt)", oligo.antisense_oligo_5to3)
    table.add_row("Spacer GC / Tm", f"{oligo.sense_gc_pct}% GC | {oligo.sense_tm_c}°C")
    table.add_row(
        f"RNP Mix ({rnp.reaction_count} rxn + {rnp.overage_pct:.0f}% overage)",
        f"Cas: {rnp.cas_protein_ul} uL ({rnp.cas_mass_ug} ug) + sgRNA: {rnp.sgrna_ul} uL + 10x Buf: {rnp.buffer_10x_ul} uL + H2O: {rnp.water_ul} uL",
    )
    console.print(table)
    for w in oligo.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")

    if args.output:
        parent = os.path.dirname(args.output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if args.output.lower().endswith(".json"):
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "oligo": oligo.__dict__,
                        "rnp_formulation": rnp.__dict__,
                    },
                    fh,
                    indent=2,
                )
        else:
            with open(args.output, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow([
                    "Guide_Seq", "Vector", "Enzyme", "Sense_Oligo_5to3",
                    "Antisense_Oligo_5to3", "U6_5G_Added", "Cloning_Compatible",
                ])
                writer.writerow([
                    oligo.guide_seq, oligo.vector_name, oligo.restriction_enzyme,
                    oligo.sense_oligo_5to3, oligo.antisense_oligo_5to3,
                    oligo.u6_5prime_g_prepended, oligo.cloning_compatible,
                ])
        console.print(f"[bold green]Exported cloning oligos to {args.output}[/bold green]")


def cmd_fold_sgrna(args):
    """Predicts sgRNA/crRNA thermodynamic folding, seed accessibility & scaffold integrity."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.rna_folding import predict_sgrna_folding

    console = Console()
    rep = predict_sgrna_folding(
        guide_dna=args.guide,
        nuclease_id=args.nuclease,
        suggest_rescues=not args.no_rescues,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]sgRNA Secondary Structure & Scaffold Integrity[/bold cyan]\n"
            f"Nuclease: [bold]{rep.nuclease_name}[/bold] | Tier: [bold]{rep.folding_tier}[/bold] ({rep.structural_integrity_score}/100)\n"
            f"Spacer Self ΔG: [bold]{rep.spacer_self_delta_g:.2f} kcal/mol[/bold] | "
            f"Seed Accessibility: [bold green]{rep.seed_accessibility_pct}%[/bold green] | "
            f"Scaffold Integrity: [bold]{rep.scaffold_integrity_pct}%[/bold]\n"
            f"Spacer Fold: [bold magenta]{rep.dot_bracket_spacer}[/bold magenta]",
            border_style="cyan",
        )
    )
    for w in rep.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")

    if rep.rescue_suggestions:
        table = Table(title="5'-Distal Hairpin Rescue Mutations", border_style="green")
        table.add_column("Mutation", style="cyan")
        table.add_column("Rescued Guide", style="bold")
        table.add_column("New ΔG", justify="right")
        table.add_column("New Score", justify="right", style="green")
        table.add_column("Gain", justify="right")
        for r in rep.rescue_suggestions:
            table.add_row(
                r.mutation_label,
                r.mutated_guide_dna,
                f"{r.new_delta_g_kcal:.2f}",
                f"{r.new_structural_score}/100",
                f"+{r.score_gain}",
            )
        console.print(table)

    if args.output:
        parent = os.path.dirname(args.output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "guide_dna": rep.guide_dna,
                    "nuclease_id": rep.nuclease_id,
                    "dot_bracket_spacer": rep.dot_bracket_spacer,
                    "spacer_self_delta_g": rep.spacer_self_delta_g,
                    "seed_accessibility_pct": rep.seed_accessibility_pct,
                    "scaffold_integrity_pct": rep.scaffold_integrity_pct,
                    "structural_integrity_score": rep.structural_integrity_score,
                    "folding_tier": rep.folding_tier,
                    "warnings": rep.warnings,
                    "rescue_suggestions": [r.__dict__ for r in rep.rescue_suggestions],
                },
                fh,
                indent=2,
            )
        console.print(f"[bold green]Exported RNA folding report to {args.output}[/bold green]")


def cmd_design_allele_guides(args):
    """Designs allele-specific CRISPR guides targeting a patient SNV across nucleases."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver.biology.variant_analyzer import (
        design_allele_specific_guides_for_variant,
        get_allele_specific_snp_windows,
    )

    console = Console()
    windows = get_allele_specific_snp_windows()
    if args.dna:
        ref_dna = args.dna
        snp_idx = args.snp_index
        ref_b = args.ref
        alt_b = args.alt
        label = args.label
    else:
        w = windows.get(args.preset, windows["BRAF_rs113488022_V600E"])
        ref_dna = str(w["ref_dna"])
        snp_idx = int(w["snp_index"])
        ref_b = str(w["ref_base"])
        alt_b = str(w["alt_base"])
        label = str(w["label"])

    nucs = [n.strip() for n in args.nucleases.split(",") if n.strip()] if args.nucleases else None
    rep = design_allele_specific_guides_for_variant(
        reference_dna_window=ref_dna,
        snp_index=snp_idx,
        ref_base=ref_b,
        alt_base=alt_b,
        variant_label=label,
        nuclease_ids=nucs,
        max_candidates=args.top,
    )

    console.print(Panel.fit(f"[bold cyan]Allele-Specific SNP Guide Designer[/bold cyan]\n{rep.summary}", border_style="cyan"))
    table = Table(title=f"Top Mutant-Selective Guides ({rep.variant_label})", border_style="green")
    table.add_column("Rank", justify="right")
    table.add_column("Nuclease", style="magenta")
    table.add_column("Guide Spacer", style="bold cyan")
    table.add_column("PAM")
    table.add_column("Mechanism")
    table.add_column("Mut%", justify="right")
    table.add_column("WT%", justify="right")
    table.add_column("Selectivity", justify="right", style="bold green")
    for c in rep.candidates:
        table.add_row(
            str(c.rank),
            c.nuclease_name,
            c.guide_seq,
            c.pam,
            c.mechanism,
            f"{c.mutant_cut_pct}%",
            f"{c.wildtype_cut_pct}%",
            f"{c.allele_selectivity_ratio}x",
        )
    console.print(table)

    if args.output:
        parent = os.path.dirname(args.output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump([c.__dict__ for c in rep.candidates], fh, indent=2)
        console.print(f"[bold green]Exported allele-specific guides to {args.output}[/bold green]")


def cmd_doctor(_args):
    """Prints GeneWeaver environment, backend, dependency, and hardware diagnostics."""
    import platform
    import importlib
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from geneweaver import __version__
    from geneweaver.cuda.kernels import CUDA_AVAILABLE
    from geneweaver.tui.telemetry import HardwareMonitor

    console = Console()
    console.print(
        Panel.fit(
            f"[bold cyan]GeneWeaver v{__version__} System Diagnostics[/bold cyan]\n"
            f"Python {platform.python_version()} on {platform.system()} {platform.release()}\n"
            f"CUDA Hardware Acceleration: "
            + ("[bold green]ONLINE[/bold green]" if CUDA_AVAILABLE else "[bold yellow]Vectorized SIMD Fallback[/bold yellow]"),
            border_style="cyan",
        )
    )

    table = Table(title="Runtime Stack & Hardware Health", border_style="blue")
    table.add_column("Component", style="cyan")
    table.add_column("Version / Status", style="bold")
    for pkg in ("numpy", "numba", "pandas", "fastapi", "streamlit", "textual", "plotly", "reportlab"):
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            table.add_row(pkg, f"[green]{ver}[/green]")
        except ImportError:
            table.add_row(pkg, "[red]missing[/red]")

    gpu_stats = HardwareMonitor(device_ids=[0]).query_stats()
    if gpu_stats:
        g0 = gpu_stats[0]
        table.add_row("GPU 0 Telemetry", f"{g0.name} ({'Simulated' if g0.is_simulated else 'NVML Live'}) · {g0.vram_total_gb:.1f} GB")
    console.print(table)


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

    # Subcommand: screen-batch
    p_batch = subparsers.add_parser("screen-batch", help="Screen and rank multiple candidate sgRNAs in batch")
    p_batch.add_argument("--fasta", type=str, default="data/benchmark_1000000_bp.fa", help="Path to FASTA file")
    p_batch.add_argument("--guides", type=str, default="", help="Comma-separated candidate guide spacers")
    p_batch.add_argument("--guides-file", type=str, default="", help="Optional text file with one guide spacer per line")
    p_batch.add_argument("--pam", type=str, default="", help="Optional PAM motif")
    p_batch.add_argument("--nuclease", type=str, default="sp_cas9", help="Nuclease system ID")
    p_batch.add_argument("--mismatches", type=int, default=4, help="Max mismatches (0-6)")
    p_batch.add_argument("--include-bulges", action="store_true", help="Include 1-nt bulges")
    p_batch.add_argument("--output", type=str, default="", help="Optional export file path (.csv or .json)")

    # Subcommand: multiplex
    p_mux = subparsers.add_parser("multiplex", help="Audit multiplex CRISPR cocktail translocation & interference risk")
    p_mux.add_argument("--cocktail", type=str, default="cart_triple_ko", help="Preset cocktail key (cart_triple_ko, hbf_dual_reactivation, cis_steric_hbb)")
    p_mux.add_argument("--guides", type=str, default="", help="Optional comma-separated custom guide spacers (overrides --cocktail if unknown key)")
    p_mux.add_argument("--nuclease", type=str, default="", help="Override nuclease ID")
    p_mux.add_argument("--dsb-free", action="store_true", help="Simulate DSB-free base editing / nickase mode")

    # Subcommand: tile-gene
    p_tile = subparsers.add_parser("tile-gene", help="Tile a gene or DNA sequence for PAM-anchored sgRNAs")
    p_tile.add_argument("target", type=str, help="Clinical gene symbol (e.g. HBB, TRAC, B2M), FASTA path, or DNA string")
    p_tile.add_argument("--nuclease", type=str, default="sp_cas9", help="Nuclease system ID")
    p_tile.add_argument("--pam", type=str, default="", help="Optional PAM motif override")
    p_tile.add_argument("--top", type=int, default=15, help="Maximum ranked candidates")
    p_tile.add_argument("--clean-only", action="store_true", help="Exclude guides with BsmBI/BsaI/TTTT sites")
    p_tile.add_argument("--output", type=str, default="", help="Optional export file path (.csv or .json)")

    # Subcommand: design-hdr
    p_hdr = subparsers.add_parser("design-hdr", help="Design HDR ssODN/dsDNA donor templates with silent PAM shields")
    p_hdr.add_argument("--preset", type=str, default="hbb_sickle_correction", help="Benchmark preset (hbb_sickle_correction, ecori_rflp_tag, hibit_epitope_tag)")
    p_hdr.add_argument("--context", type=str, default="", help="Custom target DNA context (>= 40 nt)")
    p_hdr.add_argument("--cut-index", type=int, default=None, help="0-based DSB cut index in --context")
    p_hdr.add_argument("--edit-type", type=str, default="", help="SUBSTITUTION, INSERTION, or DELETION")
    p_hdr.add_argument("--desired", type=str, default="", help="Replacement or inserted sequence")
    p_hdr.add_argument("--offset", type=int, default=None, help="Cut-to-edit offset in bp")
    p_hdr.add_argument("--format", type=str, default="", help="ASYMMETRIC_SSODN, SYMMETRIC_SSODN, or DSDNA_CASSETTE")
    p_hdr.add_argument("--frame", type=int, default=None, help="Coding reading frame offset (0, 1, 2)")
    p_hdr.add_argument("--no-silent-shield", action="store_true", help="Disable silent PAM-blocking mutation")
    p_hdr.add_argument("--output", type=str, default="", help="Optional export file (.json, .fa, or .csv)")

    # Subcommand: design-oligos
    p_oligo = subparsers.add_parser("design-oligos", help="Design Golden Gate cloning oligos & RNP stoichiometry")
    p_oligo.add_argument("--guide", type=str, default="GAGTCCGAGCAGAAGAAGAA", help="Target guide spacer")
    p_oligo.add_argument("--vector", type=str, default="lenticrisprv2_bsmbi", help="Vector ID (lenticrisprv2_bsmbi, px330_bbsi, pu6_pegrna_bsai, cas12a_py010_bsmbi, t7_ivt_rnp)")
    p_oligo.add_argument("--nuclease", type=str, default="sp_cas9", help="Nuclease system ID")
    p_oligo.add_argument("--rxns", type=int, default=4, help="Number of RNP complexing reactions")
    p_oligo.add_argument("--no-u6-g", action="store_true", help="Disable automatic U6 5'-G overhang addition")
    p_oligo.add_argument("--output", type=str, default="", help="Optional export file (.csv or .json)")

    # Subcommand: fold-sgrna
    p_fold = subparsers.add_parser("fold-sgrna", help="Predict sgRNA secondary structure, ΔG & scaffold integrity")
    p_fold.add_argument("--guide", type=str, default="GAGTCCGAGCAGAAGAAGAA", help="Guide spacer DNA sequence")
    p_fold.add_argument("--nuclease", type=str, default="sp_cas9", help="Nuclease system ID")
    p_fold.add_argument("--no-rescues", action="store_true", help="Skip 5'-distal hairpin rescue search")
    p_fold.add_argument("--output", type=str, default="", help="Optional JSON export path")

    # Subcommand: design-allele-guides
    p_allele = subparsers.add_parser("design-allele-guides", help="Design mutant-selective guides spanning a patient SNV")
    p_allele.add_argument("--preset", type=str, default="BRAF_rs113488022_V600E", help="Curated SNP window key")
    p_allele.add_argument("--dna", type=str, default="", help="Custom wildtype flanking DNA (>=28 nt)")
    p_allele.add_argument("--snp-index", type=int, default=0, help="0-based SNP index in --dna")
    p_allele.add_argument("--ref", type=str, default="A", help="Wildtype base")
    p_allele.add_argument("--alt", type=str, default="T", help="Mutant base")
    p_allele.add_argument("--label", type=str, default="Custom SNV", help="Variant label")
    p_allele.add_argument("--nucleases", type=str, default="", help="Comma-separated nuclease IDs")
    p_allele.add_argument("--top", type=int, default=10, help="Max ranked candidates")
    p_allele.add_argument("--output", type=str, default="", help="Optional JSON export path")

    # Subcommand: doctor
    subparsers.add_parser("doctor", help="Inspect runtime dependencies, CUDA backend & hardware telemetry")

    args = parser.parse_args()
    if args.command == "benchmark-cpu":
        cmd_benchmark_cpu(args)
    elif args.command == "scan":
        cmd_scan(args)
    elif args.command == "search-gene":
        cmd_search_gene(args)
    elif args.command == "serve-api":
        cmd_serve_api(args)
    elif args.command == "screen-batch":
        cmd_screen_batch(args)
    elif args.command == "multiplex":
        cmd_multiplex(args)
    elif args.command == "tile-gene":
        cmd_tile_gene(args)
    elif args.command == "design-hdr":
        cmd_design_hdr(args)
    elif args.command == "design-oligos":
        cmd_design_oligos(args)
    elif args.command == "fold-sgrna":
        cmd_fold_sgrna(args)
    elif args.command == "design-allele-guides":
        cmd_design_allele_guides(args)
    elif args.command == "doctor":
        cmd_doctor(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
