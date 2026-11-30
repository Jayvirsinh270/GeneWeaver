"""
Live Ensembl REST API Client & Local Genomic Cache.
Fetches real gene metadata, canonical exon structures, exon DNA sequences,
and flanking genomic locus slices across Human (GRCh38), Mouse (GRCm39),
Zebrafish (GRCz11), and Rat (mRatBN7.2) with local disk caching and graceful offline fallback.
"""

from dataclasses import dataclass
import json
import os
import re
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request


ENSEMBL_REST_BASE = "https://rest.ensembl.org"
DEFAULT_CACHE_DIR = os.path.abspath("data/cache/ensembl")

SUPPORTED_SPECIES: Dict[str, str] = {
    "homo_sapiens": "Human (GRCh38)",
    "mus_musculus": "Mouse (GRCm39)",
    "danio_rerio": "Zebrafish (GRCz11)",
    "rattus_norvegicus": "Rat (mRatBN7.2)",
}


@dataclass
class EnsemblExonFeature:
    """Represents a real annotated exon or gene interval fetched from Ensembl."""
    chrom: str
    start: int          # 0-indexed start for internal/BED compatibility
    end: int            # Exclusive end
    feature_type: str   # e.g., 'Exon (Coding)', 'Gene Body'
    gene_symbol: str
    gene_description: str
    strand: str


@dataclass
class EnsemblGeneFetchResult:
    """Structured result from live or cached Ensembl gene lookup."""
    gene_symbol: str
    ensembl_id: str
    species: str
    chromosome: str
    locus_start: int
    locus_end: int
    strand: str
    description: str
    exon_sequence: str
    exons: List[EnsemblExonFeature]
    source: str  # 'Ensembl Live' or 'Ensembl Local Cache'


def _sanitize_key(val: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", val.strip())


def _http_get_json(url: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "GeneWeaver-CRISPR-Suite/2.5",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_chrom(seq_region_name: str) -> str:
    s = str(seq_region_name).strip()
    return s if s.lower().startswith("chr") else f"chr{s}"


def fetch_ensembl_gene(
    gene_symbol: str,
    species: str = "homo_sapiens",
    cache_dir: str = DEFAULT_CACHE_DIR,
    timeout: float = 8.0,
) -> Optional[EnsemblGeneFetchResult]:
    """
    Fetches real gene coordinates, canonical exon intervals, and target exon sequence
    from the Ensembl REST API (or local cache if previously downloaded).
    Returns None gracefully if the symbol is not found or the network is unavailable.
    """
    sym = gene_symbol.strip().upper()
    if not sym or not re.match(r"^[A-Za-z0-9_.-]{1,32}$", sym):
        return None

    sp = species.lower().strip()
    if sp not in SUPPORTED_SPECIES:
        sp = "homo_sapiens"

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{_sanitize_key(sp)}_{_sanitize_key(sym)}.json")

    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                cached = json.load(fh)
            exons = [EnsemblExonFeature(**e) for e in cached.get("exons", [])]
            return EnsemblGeneFetchResult(
                gene_symbol=cached["gene_symbol"],
                ensembl_id=cached["ensembl_id"],
                species=cached["species"],
                chromosome=cached["chromosome"],
                locus_start=cached["locus_start"],
                locus_end=cached["locus_end"],
                strand=cached["strand"],
                description=cached["description"],
                exon_sequence=cached["exon_sequence"],
                exons=exons,
                source="Ensembl Local Cache",
            )
        except Exception:
            pass

    try:
        lookup_url = f"{ENSEMBL_REST_BASE}/lookup/symbol/{urllib.parse.quote(sp)}/{urllib.parse.quote(sym)}?expand=1"
        gene_data = _http_get_json(lookup_url, timeout=timeout)
    except Exception:
        return None

    ensembl_id = gene_data.get("id", "")
    if not ensembl_id:
        return None

    chrom_raw = str(gene_data.get("seq_region_name", "1"))
    chrom = _normalize_chrom(chrom_raw)
    g_start = int(gene_data.get("start", 1))
    g_end = int(gene_data.get("end", g_start + 1000))
    strand_num = int(gene_data.get("strand", 1))
    strand_sym = "+" if strand_num >= 0 else "-"
    desc = str(gene_data.get("description") or f"Ensembl {SUPPORTED_SPECIES[sp]} gene {sym}")
    desc = re.sub(r"\s*\[Source:.*?\]", "", desc).strip()

    # Identify canonical transcript (or longest protein-coding transcript) & collect exons
    transcripts = gene_data.get("Transcript", []) or []
    canonical = next((t for t in transcripts if t.get("is_canonical")), None)
    if canonical is None and transcripts:
        canonical = max(transcripts, key=lambda t: len(t.get("Exon", []) or []))

    exons_list: List[EnsemblExonFeature] = []
    target_exon_id: Optional[str] = None
    best_exon_len = -1

    if canonical:
        for ex in canonical.get("Exon", []) or []:
            ex_s = max(0, int(ex.get("start", g_start)) - 1)
            ex_e = int(ex.get("end", ex_s + 100))
            exons_list.append(EnsemblExonFeature(
                chrom=chrom,
                start=ex_s,
                end=ex_e,
                feature_type="Exon (Coding)",
                gene_symbol=sym,
                gene_description=desc,
                strand=strand_sym,
            ))
            ex_len = ex_e - ex_s
            # Prefer a moderate-length coding exon (~120-400 bp) for crisp sgRNA auto-design
            if target_exon_id is None or (80 <= ex_len <= 500 and not (80 <= best_exon_len <= 500)) or (ex_len > best_exon_len and best_exon_len < 80):
                target_exon_id = ex.get("id")
                best_exon_len = ex_len

    if not exons_list:
        exons_list.append(EnsemblExonFeature(
            chrom=chrom,
            start=max(0, g_start - 1),
            end=g_end,
            feature_type="Exon (Coding)",
            gene_symbol=sym,
            gene_description=desc,
            strand=strand_sym,
        ))

    # Fetch real DNA sequence for the selected target exon (or first 400 bp of gene)
    seq_target_id = target_exon_id or ensembl_id
    exon_seq = ""
    try:
        seq_url = f"{ENSEMBL_REST_BASE}/sequence/id/{urllib.parse.quote(seq_target_id)}"
        seq_data = _http_get_json(seq_url, timeout=timeout)
        raw_seq = str(seq_data.get("seq", "")).upper()
        # Keep up to 600 nt clean ACGT for rapid sgRNA scanning
        exon_seq = re.sub(r"[^ACGT]", "N", raw_seq)[:600]
    except Exception:
        exon_seq = ""

    if len(exon_seq) < 30:
        return None

    payload = {
        "gene_symbol": str(gene_data.get("display_name") or sym).upper(),
        "ensembl_id": ensembl_id,
        "species": sp,
        "chromosome": chrom,
        "locus_start": g_start,
        "locus_end": g_end,
        "strand": strand_sym,
        "description": desc,
        "exon_sequence": exon_seq,
        "exons": [e.__dict__ for e in exons_list],
    }
    try:
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    except Exception:
        pass

    return EnsemblGeneFetchResult(
        gene_symbol=payload["gene_symbol"],
        ensembl_id=ensembl_id,
        species=sp,
        chromosome=chrom,
        locus_start=g_start,
        locus_end=g_end,
        strand=strand_sym,
        description=desc,
        exon_sequence=exon_seq,
        exons=exons_list,
        source="Ensembl Live",
    )


def fetch_ensembl_locus_fasta(
    gene_symbol: str,
    chrom: str,
    locus_start: int,
    locus_end: int,
    flank_bp: int = 10_000,
    species: str = "homo_sapiens",
    cache_dir: str = DEFAULT_CACHE_DIR,
    timeout: float = 10.0,
) -> Optional[Tuple[str, int, str]]:
    """
    Fetches and caches a real genomic FASTA slice around `locus_start..locus_end` (+/- `flank_bp`)
    from the Ensembl REST region endpoint.
    Returns `(fasta_path, region_start_1based, chrom)` or None if offline/unavailable.
    """
    sp = species.lower().strip()
    region_chrom = re.sub(r"^chr", "", chrom, flags=re.IGNORECASE)
    reg_start = max(1, int(locus_start) - int(flank_bp))
    # Cap window to 80 Kbp for snappy browser responsiveness
    reg_end = min(reg_start + 80_000, int(locus_end) + int(flank_bp))

    os.makedirs(cache_dir, exist_ok=True)
    norm_chrom = _normalize_chrom(region_chrom)
    fasta_path = os.path.join(
        cache_dir,
        f"{_sanitize_key(sp)}_{_sanitize_key(gene_symbol.upper())}_{norm_chrom}_{reg_start}_{reg_end}.fa",
    )
    if os.path.exists(fasta_path) and os.path.getsize(fasta_path) > 0:
        return fasta_path, reg_start, norm_chrom

    try:
        region_str = f"{region_chrom}:{reg_start}..{reg_end}:1"
        url = f"{ENSEMBL_REST_BASE}/sequence/region/{urllib.parse.quote(sp)}/{urllib.parse.quote(region_str, safe='.:')}"
        data = _http_get_json(url, timeout=timeout)
        dna = re.sub(r"[^ACGTN]", "N", str(data.get("seq", "")).upper())
        if len(dna) < 100:
            return None
        with open(fasta_path, "w", encoding="utf-8") as fh:
            fh.write(f">{norm_chrom} Ensembl:{sp}:{norm_chrom}:{reg_start}-{reg_end} gene={gene_symbol.upper()}\n")
            for i in range(0, len(dna), 80):
                fh.write(dna[i:i + 80] + "\n")
        return fasta_path, reg_start, norm_chrom
    except Exception:
        return None
