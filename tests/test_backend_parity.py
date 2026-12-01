"""Backend parity matrix for CPU, NumPy/SIMD, and optional CUDA alignment."""

import numpy as np
import pytest

from geneweaver.baseline.cpu_aligner import CpuAligner
from geneweaver.cuda.kernels import CUDA_AVAILABLE
from geneweaver.cuda.router import EngineRouter
from geneweaver.cuda.shared_mem_kernel import launch_shared_memory_kernel
from geneweaver.cuda.vectorized import vectorized_align_bytes
from geneweaver.parser.bit_encoder import get_reverse_complement


GUIDE = "GAGTCCGAGCAGAAGAAGAA"


def hit_key(hits):
    return {
        (hit.global_pos, hit.strand, hit.mismatches, hit.bulge_type)
        for hit in hits
    }


@pytest.mark.parametrize(
    ("case_name", "sequence", "guide", "pam", "pam_orientation", "bulges"),
    [
        (
            "spcas9-forward-reverse",
            (
                "AAAAC" + GUIDE + "AGG" + "C" * 40
                + get_reverse_complement(GUIDE[:19] + "T" + "AGG") + "TTTT"
            ),
            GUIDE,
            "NGG",
            "3_PRIME",
            False,
        ),
        (
            "cas12a-5prime",
            "ACGT" + "TTTA" + "GAGTCCGAGCAGAAGAAGAATTT" + "ACGT",
            "GAGTCCGAGCAGAAGAAGAATTT",
            "TTTV",
            "5_PRIME",
            False,
        ),
        (
            "dna-rna-bulges",
            (
                "A" * 40
                + GUIDE[:5] + "C" + GUIDE[5:] + "AGG"
                + "C" * 50
                + GUIDE[:10] + GUIDE[11:] + "TGG"
                + "T" * 40
            ),
            GUIDE,
            "NGG",
            "3_PRIME",
            True,
        ),
        (
            "iupac-nrn-pam",
            "TTTT" + GUIDE + "AGA" + "TTTT",
            GUIDE,
            "NRN",
            "3_PRIME",
            False,
        ),
    ],
)
def test_cpu_vectorized_backend_parity(
    case_name,
    sequence,
    guide,
    pam,
    pam_orientation,
    bulges,
):
    cpu_hits = CpuAligner(
        target_guide=guide,
        pam_motif=pam,
        max_mismatches=2,
        pam_orientation=pam_orientation,
        scan_reverse_strand=True,
        include_bulges=bulges,
    ).align_sequence(sequence, chrom_name="chrParity")

    sequence_bytes = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    vector_hits = vectorized_align_bytes(
        genome_bytes=sequence_bytes,
        target_guide=guide,
        pam_motif=pam,
        max_mismatches=2,
        pam_orientation=pam_orientation,
        scan_reverse_strand=True,
        include_bulges=bulges,
        chrom_name="chrParity",
    )

    router_hits, backend = EngineRouter.align_sequence(
        sequence=sequence,
        target_guide=guide,
        pam_motif=pam,
        max_mismatches=2,
        pam_orientation=pam_orientation,
        scan_reverse_strand=True,
        include_bulges=bulges,
        chrom_name="chrParity",
    )

    cpu_keys = hit_key(cpu_hits)
    vector_keys = hit_key(vector_hits)
    router_keys = hit_key(router_hits)

    assert vector_keys == cpu_keys, (
        f"{case_name}: NumPy/SIMD parity mismatch\n"
        f"CPU only: {cpu_keys - vector_keys}\n"
        f"Vector only: {vector_keys - cpu_keys}"
    )
    assert router_keys == cpu_keys, (
        f"{case_name}: router parity mismatch via {backend}\n"
        f"CPU only: {cpu_keys - router_keys}\n"
        f"Router only: {router_keys - cpu_keys}"
    )


@pytest.mark.skipif(
    not CUDA_AVAILABLE,
    reason="CUDA device/Numba CUDA runtime is unavailable",
)
@pytest.mark.parametrize(
    ("sequence", "reverse_strand"),
    [
        (
            "AAAA" + GUIDE + "AGG" + "C" * 40
            + get_reverse_complement(GUIDE[:19] + "T" + "AGG") + "TTTT",
            True,
        ),
        ("AAAA" + GUIDE + "AGG" + "C" * 100, False),
    ],
)
def test_cuda_shared_memory_backend_parity(sequence, reverse_strand):
    cpu_hits = CpuAligner(
        target_guide=GUIDE,
        pam_motif="NGG",
        max_mismatches=2,
        scan_reverse_strand=reverse_strand,
    ).align_sequence(sequence, chrom_name="chrCUDA")

    guide_bytes = np.frombuffer(GUIDE.encode("ascii"), dtype=np.uint8)
    sequence_bytes = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    cuda_hits = launch_shared_memory_kernel(
        genome_bytes=sequence_bytes,
        target_guide_bytes=guide_bytes,
        max_mismatches=2,
        chrom_name="chrCUDA",
        scan_reverse_strand=reverse_strand,
    )

    assert hit_key(cuda_hits) == hit_key(cpu_hits)
