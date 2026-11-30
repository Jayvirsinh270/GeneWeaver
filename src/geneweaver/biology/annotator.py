"""
Genomic Context & Gene Locus Annotation Engine for CRISPR Off-Targeting.
Supports:
1. Custom or Ensembl-backed BED / GTF / GFF3 interval overlays (O(log N) lookup via bisect).
2. Curated human GRCh38 clinical and cancer hallmark loci.
3. Deterministic fallback mapping for unannotated synthetic regions.
"""

from bisect import bisect_right
from dataclasses import dataclass
import re
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class GenomicAnnotation:
    """Genomic locus feature annotation."""
    feature_type: str         # 'Exon (Coding)', 'Promoter / 5\' UTR', 'Intron', 'Intergenic Desert'
    gene_symbol: str          # Associated gene symbol or locus ID
    gene_description: str     # Clinical description
    is_cancer_hallmark: bool  # True if gene is a tumor suppressor or proto-oncogene
    clinical_risk: str        # 'CRITICAL_CONSEQUENCE', 'MODERATE_CONSEQUENCE', 'LOW_CONSEQUENCE', 'BENIGN_DESERT'
    annotation_source: str = "Curated / Heuristic"


CANCER_HALLMARK_GENES = {
    "TP53", "BRCA1", "BRCA2", "PTEN", "BRAF", "MYC", "RB1", "EGFR", "KRAS",
    "NRAS", "PIK3CA", "APC", "ATM", "ALK", "RET", "ERBB2", "JAK2", "VHL",
}

# Curated human reference gene coordinates (GRCh38)
KNOWN_CRITICAL_LOCI = [
    {"chrom": "chr17", "start": 7668402, "end": 7687550, "gene": "TP53", "desc": "Cellular tumor suppressor p53 (Guardian of Genome)", "cancer": True},
    {"chrom": "chr17", "start": 43044295, "end": 43170245, "gene": "BRCA1", "desc": "Breast cancer type 1 DNA repair protein", "cancer": True},
    {"chrom": "chr10", "start": 87863113, "end": 87971930, "gene": "PTEN", "desc": "Phosphatase and tensin homolog (Tumor suppressor)", "cancer": True},
    {"chrom": "chr7", "start": 140719327, "end": 140924928, "gene": "BRAF", "desc": "B-Raf proto-oncogene serine/threonine kinase", "cancer": True},
    {"chrom": "chr7", "start": 55019017, "end": 55211628, "gene": "EGFR", "desc": "Epidermal growth factor receptor tyrosine kinase", "cancer": True},
    {"chrom": "chr8", "start": 127735434, "end": 127742951, "gene": "MYC", "desc": "Myc proto-oncogene transcription factor", "cancer": True},
    {"chrom": "chr13", "start": 48303728, "end": 48481890, "gene": "RB1", "desc": "Retinoblastoma tumor suppressor 1", "cancer": True},
    {"chrom": "chr12", "start": 25205246, "end": 25250936, "gene": "KRAS", "desc": "KRAS proto-oncogene GTPase", "cancer": True},
    {"chrom": "chr2", "start": 60451000, "end": 60555000, "gene": "BCL11A", "desc": "B-cell lymphoma/leukemia 11A zinc finger protein", "cancer": False},
    {"chrom": "chr18", "start": 31591765, "end": 31599023, "gene": "TTR", "desc": "Transthyretin amyloid precursor protein", "cancer": False},
    {"chrom": "chr11", "start": 5225464, "end": 5227071, "gene": "HBB", "desc": "Hemoglobin subunit beta (Sickle cell / Beta-thalassemia)", "cancer": False},
    {"chrom": "chr4", "start": 3074681, "end": 3243960, "gene": "HTT", "desc": "Huntingtin gene (Huntington's disease locus)", "cancer": False},
    {"chrom": "chr1", "start": 55039447, "end": 55064852, "gene": "PCSK9", "desc": "Proprotein convertase subtilisin/kexin type 9 (LDL regulation)", "cancer": False},
    {"chrom": "chr7", "start": 117465784, "end": 117715971, "gene": "CFTR", "desc": "Cystic fibrosis transmembrane conductance regulator", "cancer": False},
    {"chrom": "chr2", "start": 241849881, "end": 241858908, "gene": "PDCD1", "desc": "Programmed cell death protein 1 (PD-1 immune checkpoint)", "cancer": False},
    {"chrom": "chrX", "start": 31097677, "end": 33339441, "gene": "DMD", "desc": "Dystrophin structural muscle protein", "cancer": False},
    {"chrom": "chr6", "start": 43770209, "end": 43786487, "gene": "VEGFA", "desc": "Vascular endothelial growth factor A", "cancer": False},
    {"chrom": "chr21", "start": 31659622, "end": 31668931, "gene": "SOD1", "desc": "Superoxide dismutase 1 (ALS locus)", "cancer": False},
    {"chrom": "chr3", "start": 46370142, "end": 46376206, "gene": "CCR5", "desc": "C-C chemokine receptor type 5 (HIV co-receptor)", "cancer": False},
]


@dataclass
class _IntervalRecord:
    start: int
    end: int
    priority: int
    feature_type: str
    gene_symbol: str
    gene_description: str
    is_cancer_hallmark: bool
    source: str


def _normalize_chrom_name(chrom: str) -> str:
    c = chrom.strip().lower()
    if c == "mt":
        c = "m"
    return c if c.startswith("chr") else f"chr{c}"


def _classify_feature_priority(raw_feat: str) -> Tuple[str, int]:
    f = raw_feat.lower()
    if any(k in f for k in ("cds", "exon", "coding")):
        return "Exon (Coding)", 4
    if any(k in f for k in ("utr", "promoter", "tss", "enhancer")):
        return "Promoter / 5' UTR", 3
    if "intron" in f:
        return "Intron", 2
    if any(k in f for k in ("gene", "transcript", "mrna")):
        return "Gene Body (Intron/Exon)", 1
    return raw_feat or "Exon (Coding)", 2


class GenomicAnnotationIndex:
    """Interval index for fast BED, GTF, GFF3, and Ensembl exon locus lookups."""

    def __init__(self, source_label: str = "Custom Track"):
        self.source_label = source_label
        self._by_chrom: Dict[str, List[_IntervalRecord]] = {}
        self._starts_by_chrom: Dict[str, List[int]] = {}
        self._dirty = False
        self.interval_count = 0

    def add_interval(
        self,
        chrom: str,
        start: int,
        end: int,
        feature_type: str = "Exon (Coding)",
        gene_symbol: str = "Annotated",
        gene_description: str = "",
        is_cancer_hallmark: Optional[bool] = None,
        source: Optional[str] = None,
    ) -> None:
        norm_c = _normalize_chrom_name(chrom)
        mapped_feat, prio = _classify_feature_priority(feature_type)
        sym = gene_symbol.strip() or "Annotated"
        cancer = is_cancer_hallmark if is_cancer_hallmark is not None else (sym.upper() in CANCER_HALLMARK_GENES)
        rec = _IntervalRecord(
            start=min(int(start), int(end)),
            end=max(int(start), int(end)),
            priority=prio,
            feature_type=mapped_feat,
            gene_symbol=sym,
            gene_description=gene_description or f"{mapped_feat} in {sym}",
            is_cancer_hallmark=cancer,
            source=source or self.source_label,
        )
        self._by_chrom.setdefault(norm_c, []).append(rec)
        self.interval_count += 1
        self._dirty = True

    def _finalize(self) -> None:
        if not self._dirty:
            return
        for c, recs in self._by_chrom.items():
            recs.sort(key=lambda r: (r.start, -r.priority, r.end))
            self._starts_by_chrom[c] = [r.start for r in recs]
        self._dirty = False

    def lookup(self, chrom: str, position: int) -> Optional[GenomicAnnotation]:
        self._finalize()
        norm_c = _normalize_chrom_name(chrom)
        recs = self._by_chrom.get(norm_c)
        if not recs:
            return None

        starts = self._starts_by_chrom[norm_c]
        idx = bisect_right(starts, position)
        best: Optional[_IntervalRecord] = None

        # Scan backward through intervals whose start <= position
        for j in range(idx - 1, -1, -1):
            rec = recs[j]
            if rec.end >= position:
                if best is None or rec.priority > best.priority:
                    best = rec
            elif position - rec.start > 2_000_000:
                break

        if best is None:
            return None

        if best.is_cancer_hallmark:
            clin_risk = "CRITICAL_CONSEQUENCE"
        elif "Exon" in best.feature_type or "Promoter" in best.feature_type:
            clin_risk = "MODERATE_CONSEQUENCE"
        else:
            clin_risk = "LOW_CONSEQUENCE"

        return GenomicAnnotation(
            feature_type=best.feature_type,
            gene_symbol=best.gene_symbol,
            gene_description=best.gene_description,
            is_cancer_hallmark=best.is_cancer_hallmark,
            clinical_risk=clin_risk,
            annotation_source=best.source,
        )

    @classmethod
    def from_bed_lines(cls, lines: Iterable[str], source_label: str = "Custom BED Track") -> "GenomicAnnotationIndex":
        index = cls(source_label=source_label)
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 3:
                continue
            try:
                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
            except ValueError:
                continue
            name = parts[3] if len(parts) >= 4 else f"{chrom}:{start}-{end}"
            feat = "Promoter / 5' UTR" if "promoter" in name.lower() or "utr" in name.lower() else "Exon (Coding)"
            gene = name.split("|")[0].split("_")[0]
            index.add_interval(
                chrom=chrom,
                start=start,
                end=end,
                feature_type=feat,
                gene_symbol=gene,
                gene_description=f"Annotated BED region: {name}",
                source=source_label,
            )
        return index

    @classmethod
    def from_gtf_lines(cls, lines: Iterable[str], source_label: str = "Custom GTF/GFF3 Track") -> "GenomicAnnotationIndex":
        index = cls(source_label=source_label)
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9:
                continue
            try:
                chrom = parts[0]
                feature = parts[2]
                start = max(0, int(parts[3]) - 1)
                end = int(parts[4])
            except ValueError:
                continue
            attrs = parts[8]
            m_name = re.search(r'(?:gene_name|Name|gene_symbol)[= ]"?([^";]+)"?', attrs)
            m_id = re.search(r'(?:gene_id|ID)[= ]"?([^";]+)"?', attrs)
            gene = (m_name.group(1) if m_name else (m_id.group(1) if m_id else feature)).strip()
            index.add_interval(
                chrom=chrom,
                start=start,
                end=end,
                feature_type=feature,
                gene_symbol=gene,
                gene_description=f"{feature} annotation for {gene} ({parts[1]})",
                source=source_label,
            )
        return index

    @classmethod
    def from_ensembl_exons(cls, exons: Iterable, source_label: str = "Ensembl GRCh38") -> "GenomicAnnotationIndex":
        index = cls(source_label=source_label)
        for ex in exons:
            index.add_interval(
                chrom=ex.chrom,
                start=ex.start,
                end=ex.end,
                feature_type=ex.feature_type,
                gene_symbol=ex.gene_symbol,
                gene_description=ex.gene_description,
                source=source_label,
            )
        return index


def parse_annotation_file(filename: str, content_text: str) -> GenomicAnnotationIndex:
    """Auto-detects BED vs GTF/GFF3 by filename/content and returns a GenomicAnnotationIndex."""
    lower = filename.lower()
    lines = content_text.splitlines()
    if lower.endswith((".gtf", ".gff", ".gff3")):
        return GenomicAnnotationIndex.from_gtf_lines(lines, source_label=f"GTF/GFF ({filename})")
    return GenomicAnnotationIndex.from_bed_lines(lines, source_label=f"BED ({filename})")


def annotate_genomic_locus(
    chrom: str,
    position: int,
    custom_index: Optional[GenomicAnnotationIndex] = None,
) -> GenomicAnnotation:
    """
    Annotates a genomic coordinate with feature context and clinical consequence.
    Checks custom BED/GTF/Ensembl index first, then curated GRCh38 critical loci,
    and finally deterministic fallback for synthetic sequences.
    """
    if custom_index is not None and custom_index.interval_count > 0:
        hit = custom_index.lookup(chrom, position)
        if hit is not None:
            return hit

    chrom_clean = _normalize_chrom_name(chrom)

    for locus in KNOWN_CRITICAL_LOCI:
        if locus["chrom"].lower() == chrom_clean and locus["start"] <= position <= locus["end"]:
            return GenomicAnnotation(
                feature_type="Exon (Coding)",
                gene_symbol=locus["gene"],
                gene_description=locus["desc"],
                is_cancer_hallmark=locus["cancer"],
                clinical_risk="CRITICAL_CONSEQUENCE" if locus["cancer"] else "MODERATE_CONSEQUENCE",
                annotation_source="Curated GRCh38 Panel",
            )

    pos_seed = (position * 2654435761) & 0xFFFFFFFF
    bucket = pos_seed % 100

    if bucket < 6:
        exon_id = (pos_seed % 800) + 100
        is_essential = (bucket < 2)
        gene_name = f"LOC{exon_id}" if not is_essential else f"ONCO-{exon_id}"
        return GenomicAnnotation(
            feature_type="Exon (Coding)",
            gene_symbol=gene_name,
            gene_description="Protein coding exon sequence" if not is_essential else "Cellular viability / essential metabolic gene",
            is_cancer_hallmark=is_essential,
            clinical_risk="CRITICAL_CONSEQUENCE" if is_essential else "MODERATE_CONSEQUENCE",
            annotation_source="Synthetic Heuristic",
        )
    elif bucket < 18:
        gene_id = (pos_seed % 900) + 100
        return GenomicAnnotation(
            feature_type="Promoter / 5' UTR",
            gene_symbol=f"pREG-{gene_id}",
            gene_description="Transcription factor binding promoter region",
            is_cancer_hallmark=False,
            clinical_risk="MODERATE_CONSEQUENCE",
            annotation_source="Synthetic Heuristic",
        )
    elif bucket < 58:
        gene_id = (pos_seed % 500) + 1000
        return GenomicAnnotation(
            feature_type="Intron",
            gene_symbol=f"INT-{gene_id}",
            gene_description="Non-coding intronic intervening sequence",
            is_cancer_hallmark=False,
            clinical_risk="LOW_CONSEQUENCE",
            annotation_source="Synthetic Heuristic",
        )
    else:
        return GenomicAnnotation(
            feature_type="Intergenic Desert",
            gene_symbol="Non-genic",
            gene_description="Gene desert / neutral chromosomal region",
            is_cancer_hallmark=False,
            clinical_risk="BENIGN_DESERT",
            annotation_source="Synthetic Heuristic",
        )
