"""
Unified GeneWeaver Compute Engine Router & Head-to-Head Speedup Benchmarker.
Routes genomic alignment scans to the optimal available hardware backend:
1. CUDA Shared-Memory GPU Kernel (when CUDA hardware is online & standard SpCas9 NGG)
2. Vectorized NumPy SIMD Engine (C-speed byte masking across (+) & (-) strands + bulges)
3. Pure-Python Baseline (`CpuAligner`, used as reference for empirical speedup races)
"""

from dataclasses import dataclass
import time
from typing import List, Tuple
import numpy as np

from geneweaver.baseline.cpu_aligner import AlignmentMetrics, CpuAligner, OffTargetHit
from geneweaver.biology.nucleases import apply_nuclease_fidelity
from geneweaver.cuda.kernels import CUDA_AVAILABLE
from geneweaver.cuda.shared_mem_kernel import launch_shared_memory_kernel
from geneweaver.cuda.vectorized import vectorized_align_bytes
from geneweaver.parser.fasta_streamer import FastaStreamer


@dataclass
class EngineScanResult:
    """Result bundle returned by EngineRouter.align_stream."""
    hits: List[OffTargetHit]
    metrics: AlignmentMetrics
    backend_name: str


@dataclass
class SpeedupRaceResult:
    """Empirical head-to-head comparison between Pure-Python CPU Baseline and Accelerated Engine."""
    sequence_bp: int
    cpu_seconds: float
    accel_seconds: float
    cpu_mbp_per_sec: float
    accel_mbp_per_sec: float
    speedup_factor: float
    cpu_hits_count: int
    accel_hits_count: int
    parity_verified: bool
    accel_backend_name: str


class EngineRouter:
    """Dispatches CRISPR alignment across CUDA GPU or Vectorized SIMD backends."""

    @staticmethod
    def select_backend(
        guide_len: int,
        pam_motif: str,
        pam_orientation: str,
        include_bulges: bool,
    ) -> str:
        """Selects the fastest exact backend compatible with the scan parameters."""
        if (
            CUDA_AVAILABLE
            and guide_len == 20
            and pam_motif.upper() == "NGG"
            and pam_orientation.upper() == "3_PRIME"
            and not include_bulges
        ):
            return "CUDA Shared-Mem GPU"
        return "Vectorized SIMD Engine"

    @classmethod
    def align_sequence(
        cls,
        sequence: str,
        target_guide: str,
        pam_motif: str = "NGG",
        max_mismatches: int = 4,
        pam_orientation: str = "3_PRIME",
        scan_reverse_strand: bool = True,
        include_bulges: bool = False,
        nuclease_id: str = "sp_cas9",
        chrom_name: str = "chr1",
        start_offset: int = 0,
    ) -> Tuple[List[OffTargetHit], str]:
        """Aligns an in-memory sequence string using the optimal backend."""
        seq_u = sequence.upper()
        guide_u = target_guide.upper()
        pam_u = pam_motif.upper()
        backend = cls.select_backend(len(guide_u), pam_u, pam_orientation, include_bulges)

        seq_bytes = np.frombuffer(seq_u.encode("ascii"), dtype=np.uint8)
        if backend == "CUDA Shared-Mem GPU":
            guide_bytes = np.frombuffer(guide_u.encode("ascii"), dtype=np.uint8)
            hits = launch_shared_memory_kernel(
                genome_bytes=seq_bytes,
                target_guide_bytes=guide_bytes,
                max_mismatches=max_mismatches,
                chrom_name=chrom_name,
                global_offset=start_offset,
                scan_reverse_strand=scan_reverse_strand,
            )
            if nuclease_id != "sp_cas9":
                from geneweaver.biology.hsu_zhang import classify_risk_tier
                for h in hits:
                    h.hsu_score = apply_nuclease_fidelity(h.hsu_score, h.mismatches, nuclease_id, h.bulge_type)
                    h.risk_tier = classify_risk_tier(h.hsu_score)
            return hits, backend

        hits = vectorized_align_bytes(
            genome_bytes=seq_bytes,
            target_guide=guide_u,
            pam_motif=pam_u,
            max_mismatches=max_mismatches,
            pam_orientation=pam_orientation,
            scan_reverse_strand=scan_reverse_strand,
            include_bulges=include_bulges,
            nuclease_id=nuclease_id,
            chrom_name=chrom_name,
            global_offset=start_offset,
        )
        return hits, backend

    @classmethod
    def align_stream(
        cls,
        streamer: FastaStreamer,
        fasta_path: str,
        target_guide: str,
        pam_motif: str = "NGG",
        max_mismatches: int = 4,
        pam_orientation: str = "3_PRIME",
        scan_reverse_strand: bool = True,
        include_bulges: bool = False,
        nuclease_id: str = "sp_cas9",
    ) -> EngineScanResult:
        """Streams a FASTA file through the optimal backend with seam deduplication."""
        all_hits: List[OffTargetHit] = []
        total_bp = 0
        backend_used = cls.select_backend(len(target_guide), pam_motif, pam_orientation, include_bulges)
        t_start = time.perf_counter()

        for chunk in streamer.stream_chunks(fasta_path):
            chunk_hits, backend_used = cls.align_sequence(
                sequence=chunk.sequence,
                target_guide=target_guide,
                pam_motif=pam_motif,
                max_mismatches=max_mismatches,
                pam_orientation=pam_orientation,
                scan_reverse_strand=scan_reverse_strand,
                include_bulges=include_bulges,
                nuclease_id=nuclease_id,
                chrom_name=chunk.chrom_name,
                start_offset=chunk.global_start,
            )

            if not chunk.is_last and chunk.overlap_len > 0:
                boundary = chunk.global_start + chunk.core_length
                chunk_hits = [h for h in chunk_hits if h.global_pos < boundary]

            all_hits.extend(chunk_hits)
            total_bp += chunk.core_length

        elapsed = time.perf_counter() - t_start
        throughput_bps = total_bp / elapsed if elapsed > 0 else 0.0
        throughput_mbps = (total_bp / 1_000_000.0) / elapsed if elapsed > 0 else 0.0
        high_risk = sum(1 for h in all_hits if h.risk_tier == "HIGH_RISK")

        metrics = AlignmentMetrics(
            total_base_pairs=total_bp,
            elapsed_seconds=elapsed,
            throughput_bp_per_sec=throughput_bps,
            throughput_mbp_per_sec=throughput_mbps,
            total_candidates_found=len(all_hits),
            high_risk_count=high_risk,
        )
        return EngineScanResult(hits=all_hits, metrics=metrics, backend_name=backend_used)


def run_engine_speedup_race(
    fasta_path: str,
    target_guide: str,
    pam_motif: str = "NGG",
    max_mismatches: int = 4,
    pam_orientation: str = "3_PRIME",
    nuclease_id: str = "sp_cas9",
    max_bp: int = 500_000,
) -> SpeedupRaceResult:
    """
    Runs a live head-to-head race on up to `max_bp` from `fasta_path`:
    Pure-Python `CpuAligner` vs. Accelerated `EngineRouter`, verifying exact hit parity.
    """
    streamer = FastaStreamer(chunk_size=max_bp, overlap_bp=0)
    first_chunk = next(streamer.stream_chunks(fasta_path))
    seq_slice = first_chunk.sequence[:max_bp]
    n_bp = len(seq_slice)

    # 1. Pure-Python Baseline
    cpu_aligner = CpuAligner(
        target_guide=target_guide,
        pam_motif=pam_motif,
        max_mismatches=max_mismatches,
        pam_orientation=pam_orientation,
        scan_reverse_strand=True,
        include_bulges=False,
        nuclease_id=nuclease_id,
    )
    t0 = time.perf_counter()
    cpu_hits = cpu_aligner.align_sequence(seq_slice, chrom_name=first_chunk.chrom_name, start_offset=0)
    cpu_s = max(1e-6, time.perf_counter() - t0)

    # 2. Accelerated Engine (Vectorized SIMD or CUDA Shared-Mem)
    t1 = time.perf_counter()
    accel_hits, backend_name = EngineRouter.align_sequence(
        sequence=seq_slice,
        target_guide=target_guide,
        pam_motif=pam_motif,
        max_mismatches=max_mismatches,
        pam_orientation=pam_orientation,
        scan_reverse_strand=True,
        include_bulges=False,
        nuclease_id=nuclease_id,
        chrom_name=first_chunk.chrom_name,
        start_offset=0,
    )
    accel_s = max(1e-6, time.perf_counter() - t1)

    cpu_keys = {(h.global_pos, h.strand, h.mismatches) for h in cpu_hits}
    accel_keys = {(h.global_pos, h.strand, h.mismatches) for h in accel_hits}

    return SpeedupRaceResult(
        sequence_bp=n_bp,
        cpu_seconds=round(cpu_s, 4),
        accel_seconds=round(accel_s, 4),
        cpu_mbp_per_sec=round((n_bp / 1e6) / cpu_s, 2),
        accel_mbp_per_sec=round((n_bp / 1e6) / accel_s, 2),
        speedup_factor=round(cpu_s / accel_s, 1),
        cpu_hits_count=len(cpu_hits),
        accel_hits_count=len(accel_hits),
        parity_verified=(cpu_keys == accel_keys),
        accel_backend_name=backend_name,
    )
