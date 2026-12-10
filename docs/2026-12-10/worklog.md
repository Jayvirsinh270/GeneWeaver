# GeneWeaver Daily Engineering Worklog — 2026-12-10

## 1. Ideas & Rationale
- **Date (Asia/Kolkata):** 2026-12-10
- **Repository Baseline:** Clean working tree on `main` synced with `origin/main` through `3303a82` (Simple Mode UX & Multiplex Audit), `c3ef8c2` (NHEJ/MMEJ Repair Predictor & FASTQ Analyzer), and `2eba936` (Batch Screener, Primer QC, Unified CFD, Scheduler Parity). Baseline `pytest -q` passed `135 passed, 2 skipped`.
- **Why Today's Improvements Matter:**
  1. **Whole-Gene Multi-Factor sgRNA Tiling:** Researchers designing knockout or therapeutic guides for a gene need more than a standalone Doench '16 score—they also need predicted post-cut NHEJ/MMEJ frameshift probability (`predict_repair_outcomes`), Golden Gate cloning compatibility (`BsmBI` / `BsaI` / `TTTT` U6 terminators), CDS cut position percentile (to avoid 3' NMD escape), and local locus specificity across both `(+)` and `(-)` strands.
  2. **IUPAC PAM Variant Resolution Bugfix:** In `variant_analyzer.py`, `matches_pam` was duplicated as a regex helper and failed to resolve IUPAC wildcard PAMs (e.g., `NGG`) when checking `PAM_DESTROYED` / `PAM_CREATED` because `'N'` remained uninstantiated at non-variant positions. Consolidating on `cpu_aligner.matches_pam` and instantiating IUPAC wildcards via `IUPAC_MAP` fixes this for all nucleases.
  3. **Multi-Variant VCF Visualization & Session Comparison:** `patient_variants.py` previously charted only `impacted_variants[0]` even for multi-SNP VCF files, and `exports_system.py` lacked a way to compare two historical scan runs side-by-side or export a structured JSON audit bundle.
  4. **Lab & Terminal Ergonomics:** Added densitometry labels and UV glow halos to the virtual agarose gel (`gel_visualizer.py`), `tile-gene` + `doctor` subcommands to `cli.py`, and nuclease cycling (`n`) to the Textual TUI (`tui/app.py`).

---

## 2. Features Added
1. **Whole-Gene sgRNA Library Tiler (`src/geneweaver/biology/guide_tiler.py`):**
   - Added `TiledGuideCandidate`, `GeneTilingReport`, `CLONING_HAZARD_MOTIFS`, `tile_sequence_sgrnas()`, and `tile_gene_entry()`.
   - Tiles `(+)` and `(-)` strands across all 7 nucleases, computing Doench '16 score, NHEJ/MMEJ frameshift KO%, Golden Gate cloning compatibility (`BsmBI`, `BsaI`, `TTTT`), CDS position percentile, local 1–3 mm paralog hits (`EngineRouter`), and a composite `0–100` Therapeutic Design Score.
2. **Whole-Gene Tiler REST API (`src/geneweaver/api/app.py`):**
   - Added `GuideTileRequest` Pydantic model and `POST /api/v1/guides/tile`.
3. **Whole-Gene Tiler Workspace Tab (`src/geneweaver/web/views/optimizer_studio.py`):**
   - Added 5th subtab (`🧬 Whole-Gene sgRNA Tiler` / `🧬 Design Guides for a Gene`) in Workspace 3 with gene selector (`GENE_DATABASE` + custom pasted DNA), `Golden-Gate Clean Only` toggle, 4 KPI cards, Plotly **Whole-Gene sgRNA Tiling Landscape**, ranked candidate table, and buttons to adopt the `#1` lead or send Top 5 to the Batch Screener.
4. **Session Scan Diff Comparison & JSON Clinical Bundle (`src/geneweaver/web/views/exports_system.py`):**
   - Added `🧾 JSON Bundle` download button in Subtab 1 (`exp6`), wired `/api/v1/guides/tile` into the API Playground, and added **⚖️ Side-by-Side Session Scan Comparison** (delta KPI strip + grouped Plotly bar chart) in Subtab 3 when `len(scan_history) >= 2`.
5. **CLI `tile-gene` & `doctor` Subcommands (`src/geneweaver/cli.py`):**
   - Added `cmd_tile_gene` (`--nuclease`, `--pam`, `--top`, `--clean-only`, `--output` CSV/JSON) and `cmd_doctor` (Rich runtime stack, CUDA status & GPU telemetry diagnostics).
6. **TUI Nuclease Switcher (`src/geneweaver/tui/app.py`):**
   - Added `n` (`action_cycle_nuclease`) cycling `sp_cas9` → `hifi_cas9` → `sa_cas9` → `cas12a_cpf1`, dynamically adapting `target_guide` length, `pam_motif`, `AlignmentVisualizer`, and header status.

---

## 3. Old Code Removed / Refactored
- **`src/geneweaver/biology/variant_analyzer.py`:**
  - Removed the redundant local regex `matches_pam` implementation and unused `re` import, reusing `IUPAC_MAP` and `matches_pam` from `geneweaver.baseline.cpu_aligner`.
  - Fixed `analyze_variant_crispr_impact` to instantiate IUPAC wildcard bases from `IUPAC_MAP` before checking `ref_pam_valid` vs `alt_pam_valid`, fixing `PAM_DESTROYED` detection for `NGG` and degenerate PAMs.

---

## 4. Website & Visual Changes
1. **Whole-Gene sgRNA Tiling Landscape (`src/geneweaver/web/views/optimizer_studio.py`):** Theme-aware Plotly scatter plot (`Cut_Pos` vs. `Therapeutic_Score`, sized by `Frameshift_KO_Pct`, colored by strand, shaped by cloning status).
2. **Multi-Variant VCF Affinity Chart & CSV Export (`src/geneweaver/web/views/patient_variants.py`):** Upgraded the single-variant bar chart to render grouped `Reference (WT)` vs. `Patient (ALT)` bars for all impacted variants in multi-line VCF uploads, plus `📥 Export Patient Variant Audit (.csv)`.
3. **Virtual Gel Densitometry & UV Glow (`src/geneweaver/web/gel_visualizer.py`):** Added soft UV fluorophore halos behind intense DNA bands and quantitative `size (intensity%)` densitometry annotations beside sample lane bands.
4. **Session Scan Comparison Chart (`src/geneweaver/web/views/exports_system.py`):** Added a theme-aware grouped bar chart comparing Run A vs. Run B across On-Target Score, Total Candidates, High-Risk Sites, Exonic Hits, and FDA Feasibility.

---

## 5. Exact File & Code Change Map

### Tracked Modified Files (`git diff --stat`)
| File | Role / Exact Changes | Diff Stat |
| :--- | :--- | :--- |
| `src/geneweaver/api/app.py` | Added `GuideTileRequest` and `POST /api/v1/guides/tile` | `+74` |
| `src/geneweaver/biology/variant_analyzer.py` | Removed duplicate regex `matches_pam`; fixed IUPAC wildcard PAM resolution | `+21 / -21` |
| `src/geneweaver/cli.py` | Added `cmd_tile_gene`, `cmd_doctor`, and CLI subparsers | `+134` |
| `src/geneweaver/tui/app.py` | Added `n` (`action_cycle_nuclease`) and nuclease status display | `+31` |
| `src/geneweaver/web/gel_visualizer.py` | Added UV band glow halos and densitometry annotations | `+21` |
| `src/geneweaver/web/views/exports_system.py` | Added `🧾 JSON Bundle`, `/api/v1/guides/tile` playground, and Session Scan Comparison | `+99 / -1` |
| `src/geneweaver/web/views/optimizer_studio.py` | Added 5th subtab `🧬 Whole-Gene sgRNA Tiler` + Plotly landscape chart | `+150 / -1` |
| `src/geneweaver/web/views/patient_variants.py` | Multi-variant grouped Plotly chart + CSV audit export | `+47 / -13` |
| `tests/test_api.py` | Added `test_api_guides_tile_endpoint` | `+19` |
| `tests/test_cli_and_primers.py` | Added `cmd_tile_gene` and `cmd_doctor` test assertions | `+22 / -1` |
| `tests/test_tui.py` | Added `action_cycle_nuclease` verification | `+14` |
| `tests/test_variant_analyzer.py` | Added `test_pam_destruction_with_iupac_ngg_motif` | `+19 / -1` |
| `tests/test_web_ui.py` | Added `test_whole_gene_tiler_session_diff_and_multi_vcf_ui` | `+37` |

**`git diff --stat` summary (tracked files):** `13 files changed, 686 insertions(+), 40 deletions(-)`

### New Untracked Code & Test Files (excluding `docs/2026-12-10/`)
- `src/geneweaver/biology/guide_tiler.py`: `327` lines
- `tests/test_guide_tiler.py`: `52` lines

**Combined Code & Test Volume (excluding `docs/2026-12-10/`):** **`1,065 insertions + 40 deletions = 1,105 lines`**

---

## 6. `pytest` Results
- Command run after final edits: `pytest -v`
- Result: **`141 passed, 2 skipped in 34.06s`** (zero failures, zero errors; 2 hardware CUDA parity tests in `tests/test_backend_parity.py` skipped without an attached CUDA GPU).

---

## 7. Manual Testing Steps
1. **Streamlit Web GUI (`.\launch_web.ps1` or `streamlit run src/geneweaver/web/app.py`):**
   - **✨ Optimizer → 🧬 Whole-Gene sgRNA Tiler:** Pick `HBB` or `TRAC`, click **🧬 Tile & Rank All Guides Across Sequence**, inspect the tiling landscape scatter plot, and click **🎯 Adopt #1 Tiled Lead & Scan**.
   - **📦 Exports & API → ⚡ Hardware Telemetry & Run History:** Scroll to **⚖️ Side-by-Side Session Scan Comparison** to compare the baseline scan vs. the newly adopted tiled lead, and download **🧾 JSON Bundle** in Subtab 1.
   - **🩺 Patient VCF:** Switch to `Paste or Upload VCF v4.2`, paste 2+ variants, and verify the multi-variant grouped affinity chart and CSV export.
   - **✂️ Dual & Epi → Dual-Guide Excision:** Verify the updated densitometry labels (`bp (%)`) on the virtual agarose gel.
2. **CLI:**
   - `python -m geneweaver.cli tile-gene HBB --clean-only --top 10`
   - `python -m geneweaver.cli doctor`
3. **TUI:**
   - `python -m geneweaver.cli scan --tui` — press `n` to cycle nucleases (`sp_cas9`, `hifi_cas9`, `sa_cas9`, `cas12a_cpf1`) and `r` to scan.
