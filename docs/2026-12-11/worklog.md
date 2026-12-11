# GeneWeaver Daily Engineering Worklog — 2026-12-11

## 1. Ideas & Rationale
- **Date (Asia/Kolkata):** 2026-12-11
- **Repository Baseline:** Clean tracked tree on `main` synced with `origin/main` at `65a578c` (Whole-Gene sgRNA Tiler, IUPAC PAM Fix, Session Diff & Gel Densitometry). Baseline `pytest -q` passed `141 passed, 2 skipped`.
- **Why Today's Improvements Matter:**
  1. **HDR Knock-In Donor & Silent PAM-Shield Designer:** Workspace 6 (`repair_lab.py`) previously modeled post-cut NHEJ/MMEJ indels and accepted `hdr_donor_seq` in the FASTQ validator, but GeneWeaver had no upstream HDR donor design engine. Researchers designing point-mutation corrections (e.g., *HBB* E6V→E6) or epitope/RFLP knock-ins need automated homology arm sizing (asymmetric Richardson '16 36 nt / 91 nt ssODN, symmetric 60/60 nt ssODN, or dsDNA cassette), **synonymous silent PAM-blocking mutations** to prevent Cas9 re-cleavage of the repaired allele, and diagnostic RFLP restriction site screening.
  2. **Multi-Nuclease On-Target Scoring & Real Exon Window-Shifting:** `evaluate_on_target_efficiency` in `on_target.py` previously returned `INVALID` (`0.0`) for any guide length != 20 nt, breaking live previews and gene-search scoring for 21-nt `SaCas9` and 23-nt `Cas12a/Cpf1` guides. Meanwhile, `locus_flank` in `optimizer.py` (`repair_and_optimize_guide`) was an unused parameter whose Strategy 2 fabricated hash-based codons instead of scanning genuine PAM-anchored exon windows when flanking DNA is available.
  3. **Code Hygiene & Shared Helpers:** `DeliverySimRequest` in `api/app.py` still carried outdated default cell/delivery strings that did not match `CELL_TYPE_PROFILES`/`DELIVERY_MODALITIES`, guide length padding/truncation was duplicated between `web/app.py` and `tui/app.py`, and 19 files contained dead/unused imports.
  4. **3D Viewer Accuracy, Safety Charts & Terminal Ergonomics:** `structure_viewer.py` previously hardcoded `SpCas9` (`PDB: 4UN3`) even when viewing `SaCas9` or `Cas12a`, Workspace 1 lacked a positional mismatch frequency chart across the spacer seed vs. distal bases, and the Textual TUI lacked single-key clinical preset cycling (`p`).

---

## 2. Features Added
1. **HDR Knock-In Donor & Silent PAM-Shield Engine (`src/geneweaver/biology/hdr_designer.py`):**
   - Added `HDR_DONOR_FORMATS` (`ASYMMETRIC_SSODN`, `SYMMETRIC_SSODN`, `DSDNA_CASSETTE`), `CODON_TABLE`, `DIAGNOSTIC_RESTRICTION_ENZYMES`, `SilentMutationOption`, `RestrictionDiagnosticSite`, `HDRDonorResult`, `get_clinical_hdr_benchmarks()`, and `design_hdr_donor()`.
   - Supports `SUBSTITUTION`, `INSERTION`, and `DELETION` edits with frame-aware synonymous silent PAM-blocking mutations, RFLP restriction gain/loss screening (`EcoRI`, `BamHI`, `HindIII`, `XhoI`, `NheI`, `AgeI`, `SalI`, `NotI`), hairpin detection, and cut-to-edit distance attenuation scoring.
2. **HDR Donor REST API Endpoints (`src/geneweaver/api/app.py`):**
   - Added `HDRDesignRequest` Pydantic schema, `POST /api/v1/hdr/design`, and `GET /api/v1/hdr/presets`.
3. **HDR Knock-In Donor Designer Subtab (`src/geneweaver/web/views/repair_lab.py`):**
   - Added a 3rd subtab **`🩹 HDR Knock-In Donor Designer`** (`🩹 Design DNA Repair Patch (HDR)` in Simple Mode) in Workspace 6 with 3 clinical benchmarks (*HBB* Sickle Fix, *EcoRI* RFLP Knock-In, *HiBiT* Tag), target locus ±100 bp sync, annotated donor blueprint strip, Plotly cut-to-edit distance curve, RFLP table, `.fa` / `.csv` downloads, and **`🧪 Send Donor to FASTQ Validator`** callback wiring directly into Subtab 2.
4. **Nuclease-Aware On-Target Scoring & Real Exon Auto-Repair (`src/geneweaver/biology/on_target.py`, `optimizer.py`, `gene_search.py`, `guide_tiler.py`):**
   - Upgraded `evaluate_on_target_efficiency(..., nuclease_id="sp_cas9")` to score 20–24 nt guides across 3'-PAM Cas9 (`SpCas9`, `SaCas9`) and 5'-PAM Cas12 (`Cas12a`, `CasMINI`) models.
   - Wired `locus_flank` and `nuclease_id` in `repair_and_optimize_guide()` so Strategy 2 extracts real PAM-anchored protospacers from matching `GENE_DATABASE` exons when available.
5. **CLI `design-hdr` Subcommand (`src/geneweaver/cli.py`):**
   - Added `cmd_design_hdr` (`--preset`, `--context`, `--cut-index`, `--edit-type`, `--desired`, `--offset`, `--format`, `--frame`, `--no-silent-shield`, `--output` `.json`/`.fa`/`.csv`).
6. **TUI Clinical Preset Cycling (`src/geneweaver/tui/app.py`):**
   - Added `p` (`action_cycle_preset`) cycling `Benchmark` → `Casgevy (BCL11A)` → `NTLA-2001 (TTR)` → `BRAF V600E` while preserving the active nuclease's guide length, and updated the progress header with `Preset: <name>`.

---

## 3. Old Code Removed / Refactored
- **`src/geneweaver/biology/nucleases.py`, `src/geneweaver/web/app.py`, `src/geneweaver/tui/app.py`:** Extracted `normalize_guide_for_nuclease(guide_seq, nuclease_id)` to replace duplicated inline spacer truncation/padding blocks.
- **`src/geneweaver/api/app.py`:** Fixed `DeliverySimRequest` defaults to reference exact canonical keys from `CELL_TYPE_PROFILES` and `DELIVERY_MODALITIES`, and removed 12 unused imports.
- **`src/geneweaver/biology/optimizer.py`, `on_target.py`, `guide_tiler.py`, `web/scanner.py`:** Removed the dead `locus_flank` no-op and `guide_seq[:20]` truncation workaround; consolidated on `nuclease_id`-aware scoring.
- **Repo-wide Unused Import Cleanup:** Removed unused typing/helper imports across `batch_screener.py`, `epigenetic.py`, `gene_search.py`, `presets.py`, `variant_analyzer.py`, `cuda/bit_parallel.py`, `cuda/kernels.py`, `cuda/memory_manager.py`, `cuda/shared_mem_kernel.py`, `parser/bit_encoder.py`, `parser/fasta_streamer.py`, `parser/reference_fetcher.py`, `scheduler/chunker.py`, and `tui/telemetry.py`.
- **`tests/test_science_engine.py`:** Updated `extract_guide_and_pam_for_cfd` import to point directly to `geneweaver.biology.cfd` instead of the removed re-export in `web/scanner.py`.

---

## 4. Website & Visual Changes
1. **HDR Donor Blueprint & Distance Curve (`src/geneweaver/web/views/repair_lab.py`, `src/geneweaver/web/styles.py`):** Added theme-aware `.hdr-blueprint`, `.hdr-arm`, `.hdr-edit`, and `.hdr-shield` CSS cards plus a Light/Dark Plotly **Cut-to-Edit Distance vs. Predicted HDR Knock-In Efficiency** chart.
2. **Nuclease-Aware 3D Crystal Viewer (`src/geneweaver/web/structure_viewer.py`, `src/geneweaver/web/views/inspector_3d.py`):** Selects `PDB: 4UN3` (SpCas9), `PDB: 5CZZ` (SaCas9), or `PDB: 5B43` (Cas12a/CasMINI) dynamically, adjusts catalytic/PAM camera zoom targets, and displays a live mismatch badge pill in the HUD.
3. **Spacer Mismatch Position Profile (`src/geneweaver/web/views/safety_scan.py`):** Added a theme-aware Plotly bar chart in Workspace 1 showing off-target mismatch frequency across positions `1..g_len`, highlighting the active nuclease's Seed Core in rose.
4. **API Playground & Session History Restore (`src/geneweaver/web/views/exports_system.py`):** Added `/api/v1/hdr/design` to the Interactive REST API Playground and restored `active_nuclease` when restoring historical scans.

---

## 5. Exact File & Code Change Map

### Tracked Modified Files (`git diff --stat`)
| File | Role / Exact Changes | Diff Stat |
| :--- | :--- | :--- |
| `src/geneweaver/api/app.py` | Added `HDRDesignRequest`, `/api/v1/hdr/design`, `/api/v1/hdr/presets`, fixed `DeliverySimRequest` defaults, cleaned unused imports | `+88 / -13` |
| `src/geneweaver/biology/batch_screener.py` | Removed unused `Tuple` import | `+1 / -1` |
| `src/geneweaver/biology/epigenetic.py` | Removed unused `Optional`, `Tuple` imports | `+1 / -1` |
| `src/geneweaver/biology/gene_search.py` | Added `nuclease_id` parameter; cleaned unused imports | `+4 / -3` |
| `src/geneweaver/biology/guide_tiler.py` | Scored full guide lengths via `nuclease_id=nuc.id` | `+2 / -3` |
| `src/geneweaver/biology/nucleases.py` | Added `normalize_guide_for_nuclease` helper | `+14` |
| `src/geneweaver/biology/on_target.py` | Added multi-nuclease 20–24 nt scoring (`SaCas9`, `Cas12a`, `CasMINI`); removed unused `Tuple` | `+72 / -33` |
| `src/geneweaver/biology/optimizer.py` | Implemented real exon `locus_flank` PAM window shifting + `nuclease_id`; removed unused imports | `+95 / -30` |
| `src/geneweaver/biology/presets.py` | Removed unused `List` import | `+1 / -1` |
| `src/geneweaver/biology/variant_analyzer.py` | Removed unused `Tuple` import | `+1 / -1` |
| `src/geneweaver/cli.py` | Added `cmd_design_hdr` and `design-hdr` parser | `+107` |
| `src/geneweaver/cuda/bit_parallel.py` | Removed unused `Tuple` import | `+1 / -1` |
| `src/geneweaver/cuda/kernels.py` | Removed unused `get_reverse_complement` import | `-1` |
| `src/geneweaver/cuda/memory_manager.py` | Removed unused `Optional`, `Tuple` imports | `-1` |
| `src/geneweaver/cuda/shared_mem_kernel.py` | Removed unused `Tuple` import | `+1 / -1` |
| `src/geneweaver/parser/bit_encoder.py` | Removed unused `List` import | `+1 / -1` |
| `src/geneweaver/parser/fasta_streamer.py` | Removed unused `Optional`, `Tuple`, `List` imports | `+1 / -1` |
| `src/geneweaver/parser/reference_fetcher.py` | Removed unused `Optional` import | `+1 / -1` |
| `src/geneweaver/scheduler/chunker.py` | Removed unused `Tuple` import | `+1 / -1` |
| `src/geneweaver/tui/app.py` | Added `p` (`action_cycle_preset`), preset header label, shared `normalize_guide_for_nuclease` | `+29 / -5` |
| `src/geneweaver/tui/telemetry.py` | Removed unused `time` import | `-1` |
| `src/geneweaver/web/app.py` | Wired `normalize_guide_for_nuclease` and `nuclease_id` into on-target & gene search | `+4 / -7` |
| `src/geneweaver/web/scanner.py` | Passed `nuclease_id=curr_nuc.id` to `evaluate_on_target_efficiency`; removed unused import | `+2 / -2` |
| `src/geneweaver/web/structure_viewer.py` | Added `NUCLEASE_PDB_MODELS` (`4UN3`, `5CZZ`, `5B43`) and HUD mismatch pill | `+61 / -13` |
| `src/geneweaver/web/styles.py` | Added `.hdr-blueprint`, `.hdr-arm`, `.hdr-edit`, `.hdr-shield` styles | `+53` |
| `src/geneweaver/web/views/exports_system.py` | Wired `/api/v1/hdr/design` into API Playground; restored `active_nuclease` in Session History | `+15` |
| `src/geneweaver/web/views/inspector_3d.py` | Passed `nuclease_id` and `nuclease_name` to `generate_3dmol_html` | `+4 / -4` |
| `src/geneweaver/web/views/optimizer_studio.py` | Passed `nuclease_id` and matching `GENE_DATABASE` exon `locus_flank` to Auto-Repair | `+15 / -1` |
| `src/geneweaver/web/views/repair_lab.py` | Added Subtab 3 (`🩹 HDR Knock-In Donor Designer`) + `on_click` FASTQ validator handoff | `+298 / -3` |
| `src/geneweaver/web/views/safety_scan.py` | Added Spacer Mismatch Position Profile Plotly bar chart | `+42` |
| `tests/test_api.py` | Added `test_api_hdr_design_and_delivery_defaults` | `+39` |
| `tests/test_cli_and_primers.py` | Added `cmd_design_hdr` CLI test assertions | `+23 / -1` |
| `tests/test_science_engine.py` | Added `test_nuclease_aware_on_target_and_real_exon_optimizer` | `+24 / -4` |
| `tests/test_tui.py` | Added `action_cycle_preset` (`p`) and CSV export to `tmp_path` test assertions | `+9` |
| `tests/test_web_ui.py` | Added `test_hdr_designer_tab_and_nuclease_3d_viewer` | `+36` |

**`git diff --stat` summary (tracked files):** `35 files changed, 1045 insertions(+), 136 deletions(-)`

### New Untracked Code & Test Files (excluding `docs/2026-12-11/`)
- `src/geneweaver/biology/hdr_designer.py`: `496` lines
- `tests/test_hdr_designer.py`: `104` lines

**Combined Code & Test Volume (excluding `docs/2026-12-11/`):** **`1,645 insertions + 136 deletions = 1,781 lines`**

---

## 6. `pytest` Results
- Command run after final edits: `pytest -v`
- Result: **`148 passed, 2 skipped in 35.04s`** (zero failures, zero errors; 2 hardware CUDA parity tests in `tests/test_backend_parity.py` skipped without an attached CUDA GPU).

---

## 7. Manual Testing Steps
1. **Streamlit Web GUI (`.\launch_web.ps1` or `streamlit run src/geneweaver/web/app.py`):**
   - **🧪 Repair & FASTQ → 🩹 HDR Knock-In Donor Designer:** Load **🧪 EcoRI RFLP Knock-In**, inspect the Silent PAM Shield and EcoRI RFLP gain, then click **🧪 Send Donor to FASTQ Validator** and switch to Subtab 2 to verify HDR knock-in detection in the synthetic MiSeq reads.
   - **📊 Safety Scan:** Verify the **Mismatch Distribution Across Spacer** chart highlights the seed core in Expert Mode.
   - **🔬 DNA & 3D:** Switch sidebar nuclease to `SaCas9` or `Cas12a / Cpf1` and confirm the 3Dmol HUD loads `PDB: 5CZZ` or `PDB: 5B43` with the live mismatch badge.
   - **✨ Optimizer:** Select a clinical gene (`HBB`, `TTR`) and inspect Strategy 2 (`Exonic PAM Window Shift (Real Locus)`) in Auto-Repair.
   - **📦 Exports & API:** Test `/api/v1/hdr/design` in the Interactive REST API Playground.
2. **CLI:**
   - `python -m geneweaver.cli design-hdr --preset ecori_rflp_tag`
3. **TUI:**
   - `python -m geneweaver.cli scan --tui` — press `p` to cycle clinical presets (`Benchmark` → `Casgevy` → `NTLA-2001` → `BRAF V600E`), `n` to cycle nucleases, and `r` to scan.
