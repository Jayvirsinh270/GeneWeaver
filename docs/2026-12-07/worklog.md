# GeneWeaver Daily Engineering Worklog — 2026-12-07

## 1. Ideas & Rationale
- **Date (Asia/Kolkata):** 2026-12-07
- **Repository Baseline:** Clean working tree on `main` following `2eba936` (Batch Multi-Guide Screener, Primer QC, Unified CFD, Scheduler/CLI/TUI upgrades) and `c3ef8c2` (NHEJ/MMEJ Repair Predictor & FASTQ Amplicon Analyzer, Workspace 6 `repair_lab.py`). Baseline `pytest -q` passed `127 passed, 2 skipped`.
- **Why Today's Improvements Matter:**
  1. **Multiplex Editing & Translocation Hazard Analysis:** Clinical cell therapies (e.g., allogeneic CAR-T `TRAC + B2M + PDCD1` or dual HbF reactivation `BCL11A + HBG1`) deliver multiple sgRNAs simultaneously. Concurrent double-strand breaks across chromosomes create reciprocal translocation hazards, close cis breaks (`<60 bp`) cause steric RNP footprint collisions, complementary spacers form RNA heterodimers, and multi-sgRNA cassettes can exceed the 4.7 kb single-AAV ceiling. Adding a dedicated multiplex compatibility & translocation analyzer closes this clinical safety gap across the biology engine, REST API, CLI, and Streamlit UI.
  2. **Clinical Target Knowledgebase Parity:** Sidebar placeholders and CAR-T multiplex workflows reference `SOD1`, `CCR5`, `KRAS`, `TRAC`, `B2M`, and `PTEN`, which previously missed offline lookups unless live Ensembl REST was queried. Adding them with curated GRCh38 exon coordinates enables instant offline sgRNA extraction (while preserving `VEGFA` for live Ensembl & cache fallback verification).
  3. **Workspace Visual & UX Polish:** Workspace 4 (`Base & Prime`) lacked a position-by-position deamination chart and theme-aware Plotly wiring; Workspace 6 (`Repair & FASTQ`) did not auto-sync when switching guides/scans in the sidebar or offer predicted-allele CSV export; and `exports_system.py` used mismatched fallback keys for `CELL_TYPE_PROFILES` and `DELIVERY_MODALITIES`.
  4. **CLI & TUI Operational Completeness:** Exposed `screen-batch` and `multiplex` in `cli.py` and added interactive risk-tier filtering (`f`) and live FASTA scanning (`r`) in the Textual TUI (`tui/app.py`).

---

## 2. Features Added
1. **Multiplex Guide Compatibility & Translocation Risk Engine (`src/geneweaver/biology/multiplex.py`):**
   - Added `MultiplexTargetInput`, `PairwiseMultiplexRisk`, `MultiplexAnalysisReport`, `MULTIPLEX_CLINICAL_COCKTAILS` (`cart_triple_ko`, `hbf_dual_reactivation`, `cis_steric_hbb`), `get_multiplex_clinical_cocktails()`, and `analyze_multiplex_panel()`.
   - Evaluates inter-chromosomal translocation hazard (`INTER_TRANSLOCATION`), cis steric RNP collisions (`<60 bp`, `STERIC_COLLISION`), cis rearrangement (`CIS_REARRANGEMENT`), spacer-to-spacer heterodimer reverse complementarity (`_longest_rc_overlap`), cocktail Tm spread, mean GC%, and single-AAV cargo size (`<= 4.7 kb`), generating actionable mitigation guidance (e.g., DSB-free Base/Prime editing or staggered RNP delivery).
2. **Multiplex REST API Endpoints (`src/geneweaver/api/app.py`):**
   - Added `MultiplexTargetItem` & `MultiplexAnalyzeRequest` Pydantic schemas, `POST /api/v1/multiplex/analyze`, and `GET /api/v1/multiplex/cocktails`.
3. **Expanded Clinical Gene Database (`src/geneweaver/biology/gene_search.py`):**
   - Added `PTEN`, `SOD1`, `CCR5`, `KRAS`, `TRAC`, and `B2M` with GRCh38 coordinates and curated exon sequences to `GENE_DATABASE`.
4. **CLI Batch & Multiplex Subcommands (`src/geneweaver/cli.py`):**
   - Added `geneweaver screen-batch` (`cmd_screen_batch`, Rich leaderboard + `--output` `.csv`/`.json`) and `geneweaver multiplex` (`cmd_multiplex`, Rich pairwise translocation matrix + `--dsb-free` simulation).
5. **Interactive TUI Filtering & Live FASTA Scanning (`src/geneweaver/tui/app.py`):**
   - Added `f` (`action_cycle_filter`: `ALL` → `HIGH_RISK` → `MODERATE+`), `r` (`action_run_scan` via `run_fasta_scan`), `filtered_candidates()`, and synchronized `DataTable` + `AlignmentVisualizer` selection.
6. **Repair Lab Auto-Sync & CSV Export (`src/geneweaver/web/views/repair_lab.py`):**
   - Added `last_repair_ctx_signature` tracking so switching active guide/nuclease/FASTA automatically updates the Repair Lab locus window unless manually locked (`repair_manual_lock`), plus an `📥 Export Predicted Repair Alleles (.csv)` button.

---

## 3. Old Code Removed / Refactored
- **`src/geneweaver/biology/delivery_sim.py`:** Fixed `Dict[str, Dict[str, any]]` (lowercase builtin `any`) to `Dict[str, Dict[str, Any]]` and removed unused `Tuple` import.
- **`src/geneweaver/biology/annotator.py`, `base_editor.py`, `dual_guide.py`:** Removed unused typing/dataclass imports (`Iterable`, `field`, `Optional`, `Tuple`).
- **`src/geneweaver/web/views/exports_system.py`:** Replaced invalid fallback delivery/cell strings (`"Hepatocytes (Liver)"`, `"LNP (Lipid Nanoparticles)"`) with exact keys from `CELL_TYPE_PROFILES` and `DELIVERY_MODALITIES`, and added `/api/v1/multiplex/analyze` to `_execute_api_playground_call` and `endpoint_configs`.
- **`src/geneweaver/web/app.py` & `src/geneweaver/web/views/base_prime.py`:** Wired `is_light` into `render_base_prime_workspace(raw_guide=raw_guide, is_light=is_light)`.

---

## 4. Website & Visual Changes
1. **Base Editing Window Activity Profile (`src/geneweaver/web/views/base_prime.py`):**
   - Added a Light/Dark theme-aware Plotly `go.Bar` chart across protospacer positions `1–20` showing predicted conversion rates, shaded catalytic activity window (`add_vrect`), and color-coded Target (emerald), Bystander (rose), and Window (indigo) bars.
2. **Multiplex & Translocation Audit Studio (`src/geneweaver/web/views/dual_epigenetic.py`):**
   - Added a 3rd subtab (`🧬 Multiplex & Translocation Audit`) in Workspace 5 (`✂️ Dual & Epi`) featuring 3 one-click clinical cocktail loaders, customizable multi-target input, a `DSB-Free Mode` toggle, 4 KPI metrics (`Cocktail Safety Score`, `Translocation Hazard`, `Thermodynamic Tm Spread`, `All-In-One Cargo Size`), a color-coded audit verdict banner, a Light/Dark theme-aware Plotly `go.Heatmap` pairwise hazard matrix (`0–100`), and a sortable pairwise interaction table.
3. **Repair Lab Export (`src/geneweaver/web/views/repair_lab.py`):**
   - Added `📥 Export Predicted Repair Alleles (.csv)` below the top predicted repair outcomes table.
4. **Terminal / TUI Visuals (`src/geneweaver/cli.py`, `src/geneweaver/tui/app.py`):**
   - Added Rich Panels and styled Tables for `screen-batch` and `multiplex`, and live candidate/filter status counts in the TUI progress header (`Showing X/Y (Filter: ...)`).

---

## 5. Exact File & Code Change Map

### Tracked Modified Files (`git diff --stat`)
| File | Role / Exact Changes | Diff Stat |
| :--- | :--- | :--- |
| `src/geneweaver/api/app.py` | Added `MultiplexTargetItem`, `MultiplexAnalyzeRequest`, `/api/v1/multiplex/analyze`, `/api/v1/multiplex/cocktails` | `+78` |
| `src/geneweaver/biology/annotator.py` | Removed unused `Iterable` import | `+1 / -1` |
| `src/geneweaver/biology/base_editor.py` | Removed unused `field`, `Optional` imports | `+2 / -2` |
| `src/geneweaver/biology/delivery_sim.py` | Fixed `any` -> `Any` type annotation; removed unused `Tuple` | `+2 / -2` |
| `src/geneweaver/biology/dual_guide.py` | Removed unused `field`, `Optional`, `Tuple` imports | `+2 / -2` |
| `src/geneweaver/biology/gene_search.py` | Added `PTEN`, `SOD1`, `CCR5`, `KRAS`, `TRAC`, `B2M` to `GENE_DATABASE` | `+67 / -1` |
| `src/geneweaver/cli.py` | Added `cmd_screen_batch`, `cmd_multiplex`, and CLI subparsers | `+144` |
| `src/geneweaver/tui/app.py` | Added `f` filter cycling, `r` FASTA scan runner, filtered DataTable sync | `+86 / -14` |
| `src/geneweaver/web/app.py` | Passed `is_light=is_light` to `render_base_prime_workspace` | `+1 / -1` |
| `src/geneweaver/web/views/base_prime.py` | Added theme-aware Base Editing Window Activity Profile Plotly chart | `+59 / -1` |
| `src/geneweaver/web/views/dual_epigenetic.py` | Added `🧬 Multiplex & Translocation Audit` subtab + Plotly `go.Heatmap` | `+181 / -2` |
| `src/geneweaver/web/views/exports_system.py` | Fixed fallback cell/delivery keys; wired `/api/v1/multiplex/analyze` | `+15 / -2` |
| `src/geneweaver/web/views/repair_lab.py` | Added active-scan signature auto-sync and predicted indel CSV export | `+21 / -1` |
| `tests/test_api.py` | Added `test_api_multiplex_endpoints` | `+34` |
| `tests/test_cli_and_primers.py` | Added `test_expanded_clinical_gene_database_and_new_cli_commands` | `+45 / -1` |
| `tests/test_tui.py` | Added `test_tui_filter_and_fasta_scan` | `+26` |
| `tests/test_web_ui.py` | Added `test_multiplex_audit_base_profile_and_repair_lab_sync` | `+28` |

**`git diff --stat` summary (tracked files):** `17 files changed, 791 insertions(+), 29 deletions(-)`

### New Untracked Code & Test Files (excluding `docs/2026-12-07/`)
- `src/geneweaver/biology/multiplex.py`: `323` lines (Multiplex compatibility, translocation, steric collision, heterodimer & AAV cargo engine)
- `tests/test_multiplex.py`: `59` lines (Unit tests for CAR-T triple KO DSB vs DSB-free, steric collision, heterodimer detection, AAV sizing & validation)

**Combined Code & Test Volume (excluding `docs/2026-12-07/`):** **`1,173 insertions + 29 deletions = 1,202 lines`**

---

## 6. `pytest` Results
- Command run after final edits: `pytest -v`
- Result: **`134 passed, 2 skipped in 34.76s`** (zero failures, zero errors; the 2 skipped tests are hardware CUDA parity tests in `tests/test_backend_parity.py` skipped when no CUDA GPU is attached).

---

## 7. Manual Testing Steps
1. **Streamlit Web GUI:**
   - Launch with `.\launch_web.ps1` (or `streamlit run src/geneweaver/web/app.py`).
   - Open **🎯 Base & Prime → Base Editing**: verify the new *Deamination Activity Profile (Target vs. Bystanders)* bar chart updates in both Light and Dark themes.
   - Open **✂️ Dual & Epi → 🧬 Multiplex & Translocation Audit**: test the **CAR-T Triple KO**, **Dual HbF**, and **Cis Steric Audit** presets, toggle **🛡️ DSB-Free Mode**, and verify the Translocation Hazard metric drops and the Plotly pairwise heatmap updates.
   - Open **🧪 Repair & FASTQ**: switch the sidebar target guide or preset, confirm the repair context auto-syncs, and test **📥 Export Predicted Repair Alleles (.csv)**.
   - Open **📦 Exports & API**: test `/api/v1/multiplex/analyze` in the API Playground and search `SOD1`, `CCR5`, `TRAC`, or `B2M` in the sidebar offline search.
2. **CLI Commands:**
   - `python -m geneweaver.cli screen-batch --fasta data/references/benchmark_1mb.fa --guides GAGTCCGAGCAGAAGAAGAA,CTAACAGTTGCTTTTATCAC`
   - `python -m geneweaver.cli multiplex --cocktail cart_triple_ko`
   - `python -m geneweaver.cli multiplex --cocktail cart_triple_ko --dsb-free`
3. **Textual TUI:**
   - `python -m geneweaver.cli scan --tui` — press `r` to scan the benchmark FASTA, `f` to cycle risk filters (`ALL` → `HIGH_RISK` → `MODERATE+`), and `e` to export `geneweaver_export.csv`.
