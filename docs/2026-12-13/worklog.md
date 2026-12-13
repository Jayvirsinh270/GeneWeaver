# GeneWeaver Daily Engineering Worklog — 2026-12-13

## 1. Ideas & Rationale
- **Date (Asia/Kolkata):** 2026-12-13
- **Repository Baseline:** Tracked `main` at `157a2fb` (2026-12-12 commit: Cloning Oligo & RNP Architect, PE3/epegRNA, Narrow Base-Editor Recommender & Multi-Nuclease Parity). Baseline `pytest -q` passed **`158 passed, 2 skipped`**.
- **Why Today's Improvements Matter:**
  1. **sgRNA Secondary Structure, MFE Folding & Scaffold Integrity Engine (`rna_folding.py`):** Even sgRNAs with high Doench '16 scores underperform if the spacer folds into a tight internal hairpin or base-pairs with the Cas9 tracrRNA repeat:anti-repeat stem or Cas12a 5' direct repeat. A deterministic Zuker-style thermodynamic DP solver with entropic loop-initiation penalties models spacer self-folding ΔG, scaffold interference, seed-core solvent accessibility, and 5'-distal hairpin rescue mutations.
  2. **Multi-Nuclease Patient Variant Audit & Allele-Specific SNV Guide Finder (`variant_analyzer.py`):** `compute_allele_specific_window()` previously returned a hardcoded `88.5%` constant while ignoring sequence differences, and `analyze_variant_crispr_impact()` assumed 20-nt 3'-PAM `SpCas9` coordinates. Replacing the stub with sequence-level mismatch & Doench '16 evaluation, adding 5'-PAM (`Cas12a`/`CasMINI`) & 21-nt (`SaCas9`) coordinate mapping, and building `design_allele_specific_guides_for_variant()` enables automated mutant-selective guide discovery across nucleases (via de-novo PAM creation or seed-core discrimination).
  3. **Multi-Interface Parity & Bug Fixes (`cli.py`, `tui/app.py`, `web/app.py`, `dual_epigenetic.py`, `exports_system.py`):** Fixed `cmd_scan --tui` dropping `--nuclease`, `--fasta`, `--include-bulges`, and passing an empty `pam_motif`; fixed `GeneWeaverApp.action_toggle_pause()` overwriting the `#progress_label` status strip on resume; deduplicated sidebar preset buttons and PAM dropdown branching in `web/app.py`; removed inline complement logic in `on_target.py`; and made `dual_epigenetic.py`, `patient_variants.py`, and API Playground payloads nuclease-aware.
  4. **Visuals, PDF Dossier & TUI Telemetry:** Added interactive Plotly RNA base-pair arc diagrams and dot-bracket folding strips in Workspace 2, RNA fold telemetry in Workspace 3 Scratchpad/Duel, Allele Selectivity Frontier plots in Workspace 6, Section 3 RNA folding rows in the Clinical PDF Dossier, and a live `#guide_telemetry_bar` + UCSC BED export (`x`) in the Textual TUI.

---

## 2. Features Added
1. **sgRNA Secondary Structure, MFE Folding & Scaffold Integrity Engine (`src/geneweaver/biology/rna_folding.py`):**
   - Added `NUCLEASE_SCAFFOLD_PROFILES` for all 7 registered nucleases (3' tracrRNA repeat:anti-repeat handles for `SpCas9`/`HF1`/`HiFi`/`SpRY`/`SaCas9`, and 5' direct-repeat handles for `Cas12a`/`CasMINI`).
   - Added `BasePairArc`, `FoldingRescueSuggestion`, `SgRNAFoldingReport`, and `predict_sgrna_folding()`, implementing a Zuker-style DP solver (`_solve_mfe_folding`) with entropic loop initiation (`_LOOP_INIT_PENALTY = 2.8`) and coaxial stacking (`_STACK_BONUS = -0.75`).
   - Computes `spacer_self_delta_g`, `full_construct_delta_g`, `cross_scaffold_pairs`, `max_stem_length`, `seed_accessibility_pct`, `scaffold_integrity_pct`, `structural_integrity_score`, `folding_tier`, and 5'-distal hairpin rescue mutations (`rescue_suggestions`) that preserve the seed core.
2. **Multi-Nuclease Patient Variant Audit & Allele-Specific SNV Guide Finder (`src/geneweaver/biology/variant_analyzer.py`):**
   - Added `_position_retention_weight()` and upgraded `analyze_variant_crispr_impact()` and `audit_patient_variants()` to support `nuclease_id`, 20/21/23-nt spacers, and `5_PRIME` vs `3_PRIME` PAM coordinates.
   - Added `AlleleSpecificGuideCandidate`, `AlleleSpecificDesignReport`, `design_allele_specific_guides_for_variant()`, and `get_allele_specific_snp_windows()` (`BRAF_rs113488022_V600E`, `HBB_rs334_SickleCell`, `KRAS_G12D`, `EGFR_rs121434568_T790M`).
3. **REST API Endpoints (`src/geneweaver/api/app.py`):**
   - Added `RNAFoldRequest`, `AlleleGuideDesignRequest`, `POST /api/v1/rna-fold`, `GET /api/v1/variants/allele-windows`, and `POST /api/v1/variants/design-allele-guides`.
   - Added `nuclease_id` to `VariantAuditRequest` and `AlleleSelectivityRequest`, validating guide length against `nuc.guide_length_nt`.
4. **CLI Subcommands & `--tui` Forwarding (`src/geneweaver/cli.py`):**
   - Added `fold-sgrna` (`cmd_fold_sgrna`) and `design-allele-guides` (`cmd_design_allele_guides`) subcommands with Rich tables and JSON export.
   - Fixed `cmd_scan --tui` to resolve `nuclease_id`, canonical `pam_motif`, normalized `target_guide`, `fasta_path`, and `include_bulges`.
5. **TUI Guide Telemetry Bar, Dot-Bracket Overlay & BED Export (`src/geneweaver/tui/app.py`):**
   - Added `#guide_telemetry_bar` (`Doench '16`, `GC%`, `Tm`, `RNA Fold Score & ΔG`, `Seed Access%`), `dot_bracket` rendering inside `AlignmentVisualizer`, and `x` (`action_export_bed` / `export_candidates_bed()`).

---

## 3. Old Code Removed / Refactored
- **Stub Replacement (`src/geneweaver/biology/variant_analyzer.py`):** Replaced the hardcoded `on_target_cut = 88.5` stub in `compute_allele_specific_window()` with actual `wildtype_seq` vs `mutant_seq` mismatch comparison, `evaluate_on_target_efficiency()` scoring, and multi-mismatch retention weighting (identical sequences now properly return `1.0x` non-selective). Also corrected SNP indices in `get_allele_specific_snp_windows()` (`BRAF` `44`, `HBB` `18`, `EGFR` `18`).
- **Inline Complement Deduplication (`src/geneweaver/biology/on_target.py`):** Removed inline `comp_map` reverse-complement loop in favor of `get_reverse_complement` from `geneweaver.parser.bit_encoder`.
- **Sidebar & Control Cleanup (`src/geneweaver/web/app.py`):** Collapsed 4 repeated clinical preset button blocks into a single `_sidebar_presets` loop, replaced the 5-branch `if/elif` PAM option selector with `_NUCLEASE_PAM_OPTIONS` dict lookup, and updated module docstring (`7 Focused Workspaces` → `8 Focused Workspaces`).
- **Multi-Nuclease Hardcoding Removal (`src/geneweaver/web/views/dual_epigenetic.py`, `patient_variants.py`, `exports_system.py`):** Replaced hardcoded `20 nt` / `"sp_cas9"` / `"NGG"` checks and API Playground defaults with active sidebar nuclease length, PAM orientation, and normalized spacers.
- **TUI Resume Status Fix (`src/geneweaver/tui/app.py`):** Replaced static `"Whole-Genome Alignment Progress [RUNNING]"` overwrite in `action_toggle_pause()` with `self._apply_filter_and_refresh_table()` so risk counts, preset, nuclease, sort mode, and bulge badges are preserved on unpause.

---

## 4. Website & Visual Changes
1. **CSS Folding Strip Tokens (`src/geneweaver/web/styles.py`):** Added theme-aware `.rna-fold-strip`, `.rna-base-cell`, `.rna-unpaired`, `.rna-paired`, and `.rna-cross` CSS classes.
2. **Workspace 2 (`src/geneweaver/web/views/inspector_3d.py`):** Added **🧶 sgRNA Secondary Structure, MFE Folding & Scaffold Integrity** expander featuring 4 biophysical KPIs, color-coded dot-bracket nucleotide strip, interactive **Plotly Base-Pair Arc Diagram** (`_build_rna_arc_figure`), and one-click 5'-distal hairpin rescue buttons.
3. **Workspace 3 (`src/geneweaver/web/views/optimizer_studio.py`):** Added **🧶 RNA Fold Score & ΔG** and **Seed Accessibility** metrics to the Mutation Scratchpad and Head-to-Head Multi-Guide Duel.
4. **Workspace 6 (`src/geneweaver/web/views/patient_variants.py`):** Organized into two tabs (`🩺 Patient VCF & PAM/Seed Safety Audit` + `🎯 Allele-Specific SNV Guide Finder`), adding a multi-nuclease SNV scanner, **Plotly Allele Selectivity Frontier** scatter chart (`WT_Cut_Pct` vs `Mutant_Cut_Pct`), CSV export, and one-click selective lead adoption.
5. **Workspace 7, TXT Dossier & Clinical PDF (`src/geneweaver/web/views/exports_system.py`, `src/geneweaver/web/pdf_report.py`):** Added `/api/v1/rna-fold` and `/api/v1/variants/design-allele-guides` to the REST API Playground, synced playground payloads to the active nuclease, and embedded RNA Fold / ΔG / Seed Accessibility / Dot-Bracket rows in both TXT Dossier exports and Section 3 of the ReportLab Clinical PDF Dossier.

---

## 5. Exact File & Code Change Map

### Tracked Modified Files (`git diff --stat`)
| File | Role / Exact Changes | Diff Stat |
| :--- | :--- | :--- |
| `src/geneweaver/api/app.py` | Added `RNAFoldRequest`, `AlleleGuideDesignRequest`, `/api/v1/rna-fold`, `/api/v1/variants/allele-windows`, `/api/v1/variants/design-allele-guides`, nuclease-aware `VariantAuditRequest` & `AlleleSelectivityRequest` | `+104` (104 total diff lines) |
| `src/geneweaver/biology/on_target.py` | Deduplicated inline complement map using `get_reverse_complement` | `+2 / -2` |
| `src/geneweaver/biology/variant_analyzer.py` | Fixed `compute_allele_specific_window` stub, added multi-nuclease/5'-PAM support to `analyze_variant_crispr_impact`, added `design_allele_specific_guides_for_variant` & `get_allele_specific_snp_windows` | `+395` net (`+358 / -37` approx) |
| `src/geneweaver/cli.py` | Fixed `cmd_scan --tui` forwarding, added `cmd_fold_sgrna` (`fold-sgrna`) & `cmd_design_allele_guides` (`design-allele-guides`) | `+174` total diff lines |
| `src/geneweaver/tui/app.py` | Added `#guide_telemetry_bar`, `dot_bracket` overlay, `x` (`action_export_bed`), `include_bulges` init arg, and fixed `action_toggle_pause` | `+58` total diff lines |
| `src/geneweaver/web/app.py` | Collapsed 4 preset button blocks into `_sidebar_presets` loop, replaced PAM `if/elif` with `_NUCLEASE_PAM_OPTIONS` dict, updated docstring | `+78` total diff lines |
| `src/geneweaver/web/pdf_report.py` | Added sgRNA RNA Fold, ΔG, Seed Accessibility & Dot-Bracket rows in Section 3 | `+19` |
| `src/geneweaver/web/styles.py` | Added `.rna-fold-strip`, `.rna-base-cell`, `.rna-unpaired`, `.rna-paired`, `.rna-cross` CSS | `+37` |
| `src/geneweaver/web/views/dual_epigenetic.py` | Made Dual-Guide Excision & Epigenetic CRISPRa/i guide inputs nuclease-length aware | `+40` total diff lines |
| `src/geneweaver/web/views/exports_system.py` | Added `/api/v1/rna-fold` & `/api/v1/variants/design-allele-guides` to `_API_DISPATCH` and Playground, synced payloads with active nuclease, added RNA fold to TXT Dossier | `+83` total diff lines |
| `src/geneweaver/web/views/inspector_3d.py` | Added `_build_rna_arc_figure` Plotly arc diagram, dot-bracket folding strip, metrics & rescue adoption in Workspace 2 | `+163` total diff lines |
| `src/geneweaver/web/views/optimizer_studio.py` | Added RNA Fold Score & Seed Accessibility to Scratchpad & Head-to-Head Duel | `+30` total diff lines |
| `src/geneweaver/web/views/patient_variants.py` | Made VCF audit nuclease-aware and added `🎯 Allele-Specific SNV Guide Finder` tab with Plotly selectivity frontier & lead adoption | `+510` total diff lines |
| `tests/test_api.py` | Added `test_api_rna_fold_and_allele_guide_design` | `+34` |
| `tests/test_cli_and_primers.py` | Added `cmd_fold_sgrna`, `cmd_design_allele_guides`, and `cmd_scan --tui` forwarding assertions | `+78` total diff lines |
| `tests/test_tui.py` | Added `export_candidates_bed` & `test_tui_mounted_guide_telemetry_and_pause_resume` | `+33` |
| `tests/test_variant_analyzer.py` | Added `test_cas12a_5prime_pam_and_identical_allele_selectivity` and `test_design_allele_specific_guides_for_braf_v600e` | `+55` |
| `tests/test_web_ui.py` | Added `test_rna_folding_ui_allele_finder_and_api_playground` | `+31` |

**`git diff --stat` summary (tracked files):** `18 files changed, 1614 insertions(+), 312 deletions(-)`

### New Untracked Code & Test Files (excluding `docs/2026-12-13/`)
- `src/geneweaver/biology/rna_folding.py`: `447` lines
- `tests/test_rna_folding.py`: `52` lines

**Combined Code & Test Volume (excluding `docs/2026-12-13/`):** **`2,113 insertions + 312 deletions = 2,425 lines`**

---

## 6. `pytest` Results
- Command run after final edits: `pytest -v`
- Result: **`167 passed, 2 skipped in 49.32s`** (zero failures, zero errors; 2 hardware CUDA parity tests in `tests/test_backend_parity.py` skipped without an attached CUDA GPU).

---

## 7. Manual Testing Steps
1. **Streamlit Web GUI (`.\launch_web.ps1` or `streamlit run src/geneweaver/web/app.py`):**
   - **🔬 DNA & 3D:** Expand **🧶 sgRNA Secondary Structure, MFE Folding & Scaffold Integrity** to inspect the dot-bracket strip, Plotly base-pair arc diagram, spacer ΔG, and seed accessibility (try pasting a palindromic guide like `GCGCGCGCAAAAGCGCGCGC` in the sidebar to see hairpin warnings and 5'-distal rescue buttons).
   - **✨ Optimizer:** Open **Clickable Mutation Scratchpad** and **Head-to-Head Multi-Guide Duel** to verify live RNA Fold Score and Seed Accessibility updates alongside Doench '16.
   - **🩺 Patient VCF:** Switch to **🎯 Allele-Specific SNV Guide Finder**, keep `BRAF V600E`, click **🔎 Scan & Design Mutant-Selective Guides**, inspect the **Allele Selectivity Frontier** chart, and click **🚀 Adopt #1 Selective Lead**.
   - **📦 Exports & API:** Test `/api/v1/rna-fold` and `/api/v1/variants/design-allele-guides` in the API Playground and download the **📄 Clinical PDF** / **📄 TXT Dossier** to inspect Section 3 RNA folding metrics.
2. **CLI:**
   - `python -m geneweaver.cli fold-sgrna --guide GCGCGCGCAAAAGCGCGCGC`
   - `python -m geneweaver.cli design-allele-guides --preset BRAF_rs113488022_V600E`
3. **TUI:**
   - `python -m geneweaver.cli scan --tui --nuclease cas12a_cpf1` — verify `#guide_telemetry_bar` shows Cas12a RNA Fold & ΔG, press `space` twice to confirm pause/resume restores the rich candidate/nuclease strip, and press `x` to export UCSC `.bed`.
