"""
Reference Genome Manager & Preset Provider.
Manages synthetic benchmark datasets, an offline Real Human Clinical Exon Panel (GRCh38),
and live Ensembl genomic locus slices with matching BED/exon annotation indexes.
"""

import os
from typing import Dict, Optional, Tuple
from geneweaver.biology.annotator import GenomicAnnotationIndex
from geneweaver.biology.ensembl_client import DEFAULT_CACHE_DIR, fetch_ensembl_locus_fasta
from geneweaver.biology.gene_search import GENE_DATABASE, TargetGeneEntry
from geneweaver.parser.mock_genome import generate_mock_chromosome, write_fasta

REFERENCE_DIR = os.path.abspath("data/references")

# Preset catalog
PRESETS: Dict[str, dict] = {
    "real_clinical_panel": {
        "name": "Real Human Clinical Gene Exon Panel (GRCh38 Multi-Gene)",
        "filename": "real_clinical_exons_grch38.fa",
        "length_bp": 50_000,
        "is_synthetic": False,
    },
    "synthetic_1mb": {
        "name": "Synthetic Benchmark (1 Mbp - Rapid Demo)",
        "filename": "benchmark_1mb.fa",
        "length_bp": 1_000_000,
        "is_synthetic": True,
    },
    "synthetic_10mb": {
        "name": "Synthetic Stress Test (10 Mbp - Heavy Load)",
        "filename": "benchmark_10mb.fa",
        "length_bp": 10_000_000,
        "is_synthetic": True,
    },
    "synthetic_50mb": {
        "name": "Chromosome-Scale Benchmark (50 Mbp)",
        "filename": "benchmark_50mb.fa",
        "length_bp": 50_000_000,
        "is_synthetic": True,
    },
}


def _mutate_base(c: str) -> str:
    """Returns a guaranteed nucleotide mismatch for synthetic spike injection."""
    mapping = {"A": "G", "C": "T", "G": "A", "T": "C"}
    return mapping.get(c.upper(), "C")


def build_real_clinical_panel_fasta(output_path: str) -> Tuple[str, GenomicAnnotationIndex]:
    """
    Constructs a multi-chromosome FASTA containing real curated human gene exons
    from GENE_DATABASE spaced inside realistic intronic/intergenic flanks, along with
    a matching GenomicAnnotationIndex for exact coordinate-to-gene resolution.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    index = GenomicAnnotationIndex(source_label="Curated GRCh38 Exon Panel")

    # Build a clean multi-FASTA where each clinical gene sits on its real chromosome slice
    # with offset coordinates aligned to the start of that slice
    flank = "GCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG" * 8  # 496 bp flank
    total_written = 0

    with open(output_path, "w", encoding="utf-8") as fh:
        for idx_g, (sym, entry) in enumerate(GENE_DATABASE.items()):
            seq_slice = flank + entry.target_exon_sequence.upper() + flank
            # Record exact 0-indexed exon bounds within this chromosome contig
            contig_name = f"{entry.chromosome}_{sym}"
            exon_start = len(flank)
            exon_end = exon_start + len(entry.target_exon_sequence)
            index.add_interval(
                chrom=contig_name,
                start=exon_start,
                end=exon_end,
                feature_type="Exon (Coding)",
                gene_symbol=sym,
                gene_description=entry.clinical_summary,
                source="Real Clinical Exon Panel",
            )
            fh.write(f">{contig_name} gene={sym} indication={entry.disease_indication}\n")
            for i in range(0, len(seq_slice), 80):
                fh.write(seq_slice[i:i + 80] + "\n")
            total_written += len(seq_slice)

    PRESETS["real_clinical_panel"]["length_bp"] = total_written
    return output_path, index


def get_clinical_panel_annotation_index() -> GenomicAnnotationIndex:
    """Builds the annotation index matching `real_clinical_panel`."""
    index = GenomicAnnotationIndex(source_label="Real Clinical Exon Panel")
    flank_len = len("GCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG" * 8)
    for sym, entry in GENE_DATABASE.items():
        index.add_interval(
            chrom=f"{entry.chromosome}_{sym}",
            start=flank_len,
            end=flank_len + len(entry.target_exon_sequence),
            feature_type="Exon (Coding)",
            gene_symbol=sym,
            gene_description=entry.clinical_summary,
            source="Real Clinical Exon Panel",
        )
    return index


class ReferenceManager:
    """Manages local availability of reference genomes, real exon panels, and Ensembl slices."""

    def __init__(self, data_dir: str = REFERENCE_DIR):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)

    def get_preset_path(self, preset_key: str, default_guide: str = "GAGTCCGAGCAGAAGAAGAA") -> str:
        """Retrieves path to a preset FASTA file, generating/caching it locally if absent."""
        if preset_key not in PRESETS:
            preset_key = "synthetic_1mb"

        info = PRESETS[preset_key]
        if preset_key == "real_clinical_panel":
            target_path = os.path.join(self.data_dir, info["filename"])
            if not (os.path.exists(target_path) and os.path.getsize(target_path) > 0):
                build_real_clinical_panel_fasta(target_path)
            else:
                # Refresh approximate length_bp from disk
                info["length_bp"] = os.path.getsize(target_path)
            return target_path

        safe_guide = "".join(c for c in default_guide.upper() if c in "ACGT")[:12] or "GAGTCCGAGCAG"
        base, ext = os.path.splitext(info["filename"])
        if safe_guide == "GAGTCCGAGCAG":
            target_path = os.path.join(self.data_dir, info["filename"])
        else:
            target_path = os.path.join(self.data_dir, f"{base}_{safe_guide}{ext}")

        if os.path.exists(target_path) and os.path.getsize(target_path) > 0:
            return target_path

        length = info["length_bp"]
        g = (default_guide.upper() + "A" * 20)[:20]
        spikes = [
            (min(50_000, length // 10), g + "AGG"),
            (min(150_000, length // 5), _mutate_base(g[0]) + g[1:] + "AGG"),
            (min(300_000, length // 3), g[:18] + _mutate_base(g[18]) + g[19:] + "AGG"),
            (min(550_000, length // 2), g[0] + _mutate_base(g[1]) + g[2:11] + _mutate_base(g[11]) + g[12:] + "AGG"),
            (min(800_000, int(length * 0.8)), _mutate_base(g[0]) + g[1:8] + _mutate_base(g[8]) + g[9:17] + _mutate_base(g[17]) + g[18:] + "AGG"),
        ]
        valid_spikes = [(pos, seq) for pos, seq in spikes if pos + len(seq) <= length]

        seq = generate_mock_chromosome(length_bp=length, spikes=valid_spikes, seed=42)
        write_fasta(seq, target_path, header=f"chr_{preset_key}")
        return target_path

    def get_ensembl_gene_locus(
        self,
        gene_entry: TargetGeneEntry,
        flank_bp: int = 10_000,
        cache_dir: str = DEFAULT_CACHE_DIR,
    ) -> Tuple[str, int, GenomicAnnotationIndex]:
        """
        Fetches a real genomic FASTA slice around `gene_entry` from Ensembl (or builds an offline
        exon slice fallback if unreachable). Returns `(fasta_path, coord_offset, annotation_index)`.
        """
        fetched = fetch_ensembl_locus_fasta(
            gene_symbol=gene_entry.gene_symbol,
            chrom=gene_entry.chromosome,
            locus_start=gene_entry.locus_start,
            locus_end=gene_entry.locus_end,
            flank_bp=flank_bp,
            species=gene_entry.species,
            cache_dir=cache_dir,
        )
        if fetched is not None:
            fasta_path, reg_start, norm_chrom = fetched
            if gene_entry.exons:
                idx = GenomicAnnotationIndex.from_ensembl_exons(
                    gene_entry.exons,
                    source_label=f"Ensembl {gene_entry.species}",
                )
            else:
                idx = GenomicAnnotationIndex(source_label=f"Ensembl {gene_entry.species}")
                idx.add_interval(
                    chrom=norm_chrom,
                    start=max(0, gene_entry.locus_start - 1),
                    end=gene_entry.locus_end,
                    feature_type="Exon (Coding)",
                    gene_symbol=gene_entry.gene_symbol,
                    gene_description=gene_entry.clinical_summary,
                )
            return fasta_path, reg_start - 1, idx

        # Offline fallback: write gene_entry.target_exon_sequence as FASTA
        os.makedirs(self.data_dir, exist_ok=True)
        fallback_path = os.path.join(self.data_dir, f"locus_{gene_entry.gene_symbol.upper()}.fa")
        write_fasta(gene_entry.target_exon_sequence, fallback_path, header=gene_entry.chromosome)
        idx = GenomicAnnotationIndex(source_label="Curated Exon Sequence")
        idx.add_interval(
            chrom=gene_entry.chromosome,
            start=0,
            end=len(gene_entry.target_exon_sequence),
            feature_type="Exon (Coding)",
            gene_symbol=gene_entry.gene_symbol,
            gene_description=gene_entry.clinical_summary,
        )
        return fallback_path, 0, idx

    def list_available_presets(self) -> Dict[str, str]:
        """Returns catalog of presets for UI select boxes."""
        return {k: v["name"] for k, v in PRESETS.items()}
