# GeneWeaver Daily Engineering Worklog — 2026-12-12

## 1. Ideas & Rationale
- **Date (Asia/Kolkata):** 2026-12-12
- **Repository Baseline:** Tracked `main` at `cbba07b` (2026-12-11 commit: HDR Knock-In Donor & Silent PAM Shield, Multi-Nuclease Scoring, 3D PDB Models & Code Cleanup). Baseline `pytest -q` passed **`148 passed, 2 skipped`**.
- **Why Today's Improvements Matter:**
  1. **Wet-Lab sgRNA Cloning Oligo & RNP Formulation Architect (`cloning_designer.py`):** Even after identifying an optimal spacer, wet-lab teams still need exact Golden Gate cloning overhangs (`BsmBI` for lentiCRISPRv2, `BbsI` for pX330/pX458, `BsaI` for pU6-pegRNA), proper **U6 Pol-III 5'-G rule** handling (prepending a 5'-G / 3'-C pair only when the spacer does not already begin with `G`), internal restriction-site & `TTTT` terminator screening, Cas12a `pY010` direct-repeat oligos, T7 IVT DNA synthesis templates, and exact microliter **RNP complexing stoichiometry** (`µL` Cas protein + sgRNA + 10x buffer + H₂O).
  2. **Next-Gen Base Editor Suite, Recommender & PE3/epegRNA Prime Editing (`base_editor.py`):** `BASE_EDITOR_REGISTRY` lacked ultra-narrow (`YE1-BE4max`, nt 5–6) and low-RNA-off-target (`ABE8e-V106W`) editors, had no automated enzyme recommender or coding-frame amino-acid impact table, and `design_pegrna()` only built basic PE2 constructs without `PE3`/`PE3b`/`PE4max`/`PE5max` modes, 3' `epegRNA` stabilization pseudoknots (`evopreQ1`, `tmpknot`), or downstream secondary nicking sgRNA (`ngRNA`) discovery.
  3. **Multi-Nuclease Parity Fixes & Code Cleanup:** `batch_screener.py`, `cli.py` (`cmd_scan` & `cmd_search_gene`), `api/app.py` (`OnTargetRequest` & `/api/v1/align`), and `optimizer_studio.py` (`Scratchpad`, `Head-to-Head Duel`, and `Batch Screener` seed pool) omitted `nuclease_id` or hardcoded 20-nt/`NGG` assumptions—causing 21-nt `SaCas9` and 23-nt `Cas12a` guides to be scored or truncated with `SpCas9` rules. We also deduplicated inline `str.maketrans` reverse complements, replaced the 10-branch API Playground `if/elif/else` chain with a dispatch table, collapsed repeated HDR preset button blocks, and removed an untracked scratch `geneweaver_export.csv` artifact.
  4. **Visuals, PDF Dossier & Terminal TUI:** Added visual pegRNA architecture strips, Base Editor comparison & PBS Tm curves, Cross-Nuclease specificity comparison in Workspace 1, Cloning Oligo & RNP Prep cards in Workspace 2, Section 3 wet-lab validation summary in the PDF Clinical Dossier, and TUI live bulge-toggle (`b`), multi-mode sorting (`s`), risk distribution strip, and Seed Core highlighting.

---

## 2. Features Added
1. **Wet-Lab sgRNA Cloning Oligo & RNP Formulation Engine (`src/geneweaver/biology/cloning_designer.py`):**
   - Added `CLONING_VECTORS` (`lenticrisprv2_bsmbi`, `px330_bbsi`, `pu6_pegrna_bsai`, `cas12a_py010_bsmbi`, `t7_ivt_rnp`), `CloningOligoDesign`, `RNPFormulation`, `get_supported_cloning_vectors()`, `design_cloning_oligos()`, `design_cloning_oligos_batch()`, and `calculate_rnp_formulation()`.
   - Enforces the U6 Pol-III 5'-G rule without duplicate G addition, screens for internal `BsmBI`/`BbsI`/`BsaI` and `TTTT` hazards, generates Cas12a direct-repeat transcripts & T7 IVT primers, and calculates µL + µg RNP recipes with configurable molar ratios and pipetting overage.
2. **Next-Gen Base Editor Suite, Recommender & PE3/epegRNA Architect (`src/geneweaver/biology/base_editor.py`):**
   - Added `ye1_be4max` (nt 5–6 ultra-narrow CBE) and `abe8e_v106w` (low-RNA-off-target ABE) to `BASE_EDITOR_REGISTRY`.
   - Added `CodonImpactSummary`, `BaseEditorComparisonRow`, `BaseEditorRecommendation`, `NickingGuideCandidate`, `EPEG_MOTIFS` (`NONE`, `EVOPREQ1`, `TMPKNOT`), `PE_SYSTEMS` (`PE2`, `PE3`, `PE3b`, `PE4max`, `PE5max`), `predict_base_edit_protein_impact()`, and `recommend_best_base_editor()`.
   - Upgraded `design_pegrna()` with context-aware `SUBSTITUTION`/`INSERTION`/`DELETION` RTT construction, 3' epegRNA linker + pseudoknot fusion, poly-C/`TTTT` QC warnings, and `_scan_pe3_nicking_guides()` for opposite-strand `PE3`/`PE3b` ngRNAs.
3. **REST API Endpoints & Schema Upgrades (`src/geneweaver/api/app.py`):**
   - Added `BaseEditRecommendRequest`, `CloningOligoRequest`, `POST /api/v1/base-edit/recommend`, `POST /api/v1/cloning/oligos`, and `GET /api/v1/cloning/vectors`.
   - Added `nuclease_id` to `OnTargetRequest`, `reading_frame_offset` to `BaseEditRequest`, and `pe_system` + `epeg_motif` to `PrimeEditRequest`.
4. **CLI `design-oligos` Subcommand (`src/geneweaver/cli.py`):**
   - Added `cmd_design_oligos` (`--guide`, `--vector`, `--nuclease`, `--rxns`, `--no-u6-g`, `--output` `.csv`/`.json`) printing Rich oligo duplex and RNP stoichiometry tables.
5. **TUI Bulge Toggle, Multi-Sort, Risk Strip & Seed Highlighting (`src/geneweaver/tui/app.py`):**
   - Added `b` (`action_toggle_bulges`) and `s` (`action_cycle_sort`: `HSU_DESC` → `MM_ASC` → `POS_ASC`), live `H/M/L` risk count strip + `Bulges` / `Sort` badges in `#progress_label`, and `seed_start`/`seed_end` bright-magenta Seed Core highlighting in `AlignmentVisualizer`.

---

## 3. Old Code Removed / Refactored
- **Multi-Nuclease Parity Fixes:**
  - `src/geneweaver/biology/batch_screener.py`: Passed `nuclease_id=nuc.id` to `evaluate_on_target_efficiency()`.
  - `src/geneweaver/api/app.py`: Passed `nuclease_id=nuc.id` in `/api/v1/align` and `/api/v1/on-target`.
  - `src/geneweaver/cli.py`: Passed `nuclease_id=nuc.id` in `cmd_scan` (`evaluate_on_target_efficiency`) and `cmd_search_gene` (`extract_and_design_sgrnas_for_gene`).
  - `src/geneweaver/web/views/optimizer_studio.py`: Replaced hardcoded `20 nt` / `"NGG"` truncation in the Mutation Scratchpad, Head-to-Head Duel, and Batch Screener seed pool with `normalize_guide_for_nuclease`, `nuclease_id`, and `raw_pam`.
- **Deduplication & Cleanup:**
  - `src/geneweaver/biology/base_editor.py` & `src/geneweaver/web/views/base_prime.py`: Replaced inline `str.maketrans` reverse-complement helpers with `get_reverse_complement` from `geneweaver.parser.bit_encoder`, and reused `CODON_TABLE` from `geneweaver.biology.hdr_designer`.
  - `src/geneweaver/web/views/exports_system.py`: Replaced the 10-branch `if/elif/else` endpoint fallback chain in `_execute_api_playground_call()` with `_API_DISPATCH` dict lookup.
  - `src/geneweaver/web/views/repair_lab.py`: Collapsed 3 repeated HDR preset button `st.session_state` assignment blocks into a single `_load_hdr_benchmark()` helper and loop.
  - Removed untracked `geneweaver_export.csv` scratch file from the repository root.

---

## 4. Website & Visual Changes
1. **Theme-Aware pegRNA & Oligo Duplex Blueprints (`src/geneweaver/web/styles.py`):** Added `.pe-blueprint`, `.pe-spacer`, `.pe-scaffold`, `.pe-rtt`, `.pe-pbs`, `.pe-motif`, and `.oligo-duplex-card` CSS components supporting both Light and Dark themes.
2. **Workspace 4 (`src/geneweaver/web/views/base_prime.py`):**
   - Subtab 1: Added Reading-Frame Protein Translation Impact table (`SYNONYMOUS` / `MISSENSE` / `NONSENSE_STOP`), **Automated Base Editor Recommender** banner, Plotly **Cross-Editor Efficiency vs. Purity Comparison** grouped bar chart, and ranked comparison table.
   - Subtab 2: Added `PE2`/`PE3`/`PE3b`/`PE4max`/`PE5max` + `epegRNA` (`evopreQ1`/`tmpknot`) selectors, **Visual pegRNA Architecture Blueprint** strip, **Plotly PBS Length Calibration Curve** (with 30–38°C optimal zone), and **PE3/PE3b Secondary Nicking sgRNAs** table.
3. **Workspace 2 (`src/geneweaver/web/views/inspector_3d.py`):** Added **Wet-Lab sgRNA Cloning Oligo Duplex & RNP Formulation Calculator** expander with vector selector, U6 5'-G rule toggle, restriction-site QC pills, RNP µL metrics, and `.csv` oligo/RNP download.
4. **Workspace 1 (`src/geneweaver/web/views/safety_scan.py`):** Added **Cross-Nuclease Specificity & AAV Packaging Comparison** expander with grouped Plotly bar chart and multi-nuclease table.
5. **Workspace 7 & Clinical PDF (`src/geneweaver/web/views/exports_system.py`, `src/geneweaver/web/pdf_report.py`):** Added `/api/v1/base-edit/recommend` and `/api/v1/cloning/oligos` to the REST API Playground, added **Download Ready-to-Order Cloning Oligos (.csv)** in Subtab 1, and added **Section 3: Wet-Lab Cloning Oligo & PCR Validation Summary** to the ReportLab PDF Clinical Dossier.

---

## 5. Exact File & Code Change Map

### Tracked Modified Files (`git diff --stat`)
| File | Role / Exact Changes | Diff Stat |
| :--- | :--- | :--- |
| `src/geneweaver/api/app.py` | Added `BaseEditRecommendRequest`, `CloningOligoRequest`, `/api/v1/base-edit/recommend`, `/api/v1/cloning/oligos`, `/api/v1/cloning/vectors`, nuclease-aware `OnTargetRequest`, upgraded `PrimeEditRequest` | `+171 / -9` |
| `src/geneweaver/biology/base_editor.py` | Added `ye1_be4max`, `abe8e_v106w`, `recommend_best_base_editor`, `predict_base_edit_protein_impact`, `PE3`/`PE3b`/`PE4max`/`PE5max`, `evopreQ1`/`tmpknot`, `_scan_pe3_nicking_guides`, deduplicated RC & codons | `+428 / -76` |
| `src/geneweaver/biology/batch_screener.py` | Passed `nuclease_id=nuc.id` to `evaluate_on_target_efficiency` | `+1 / -1` |
| `src/geneweaver/cli.py` | Added `cmd_design_oligos` (`design-oligos` subparser) and propagated `nuclease_id=nuc.id` in `cmd_scan` & `cmd_search_gene` | `+85 / -1` |
| `src/geneweaver/tui/app.py` | Added `b` (`action_toggle_bulges`), `s` (`action_cycle_sort`), `H/M/L` summary strip, Seed Core highlighting | `+47 / -11` |
| `src/geneweaver/web/pdf_report.py` | Added Section 3 Wet-Lab Cloning Oligo & PCR Validation table | `+53 / -2` |
| `src/geneweaver/web/styles.py` | Added `.pe-blueprint`, `.pe-*` segment badges, and `.oligo-duplex-card` CSS | `+62` |
| `src/geneweaver/web/views/base_prime.py` | Added Base Editor Recommender chart/table, codon impact table, PE3/epegRNA controls, visual pegRNA blueprint, PBS Tm curve, ngRNA table | `+222 / -35` |
| `src/geneweaver/web/views/exports_system.py` | Replaced `if/elif/else` chain with `_API_DISPATCH`, added `/api/v1/base-edit/recommend` & `/api/v1/cloning/oligos`, added Cloning Oligos CSV export | `+69 / -22` |
| `src/geneweaver/web/views/inspector_3d.py` | Added Wet-Lab sgRNA Cloning Oligo Duplex & RNP Formulation Calculator expander | `+97` |
| `src/geneweaver/web/views/optimizer_studio.py` | Made Scratchpad, Duel, and Batch seed pool nuclease-aware (`normalize_guide_for_nuclease`, `nuclease_id`, `raw_pam`) | `+51 / -33` |
| `src/geneweaver/web/views/repair_lab.py` | Refactored duplicated HDR preset button handlers into `_load_hdr_benchmark()` helper | `+21 / -38` |
| `src/geneweaver/web/views/safety_scan.py` | Added Cross-Nuclease Specificity & AAV Packaging Comparison expander & Plotly chart | `+62` |
| `tests/test_api.py` | Added `test_api_cloning_base_recommend_and_nuclease_on_target` | `+58` |
| `tests/test_base_editor.py` | Added `test_narrow_base_editors_recommender_and_codon_impact` and `test_pe3_epeg_stabilized_pegrna_and_nicking_guides` | `+65` |
| `tests/test_cli_and_primers.py` | Added `cmd_design_oligos` JSON export assertions | `+19 / -1` |
| `tests/test_science_engine.py` | Added `test_batch_screener_cas12a_on_target_parity` | `+16` |
| `tests/test_tui.py` | Added `action_cycle_sort` (`s`) and `action_toggle_bulges` (`b`) assertions | `+14` |
| `tests/test_web_ui.py` | Added `test_base_recommend_epeg_and_cloning_ui` | `+29` |

**`git diff --stat` summary (tracked files):** `19 files changed, 1570 insertions(+), 229 deletions(-)`

### New Untracked Code & Test Files (excluding `docs/2026-12-12/`)
- `src/geneweaver/biology/cloning_designer.py`: `325` lines
- `tests/test_cloning_designer.py`: `85` lines

**Combined Code & Test Volume (excluding `docs/2026-12-12/`):** **`1,980 insertions + 229 deletions = 2,209 lines`**

---

## 6. `pytest` Results
- Command run after final edits: `pytest -v`
- Result: **`158 passed, 2 skipped in 53.72s`** (zero failures, zero errors; 2 hardware CUDA parity tests in `tests/test_backend_parity.py` skipped without an attached CUDA GPU).

---

## 7. Manual Testing Steps
1. **Streamlit Web GUI (`.\launch_web.ps1` or `streamlit run src/geneweaver/web/app.py`):**
   - **📊 Safety Scan:** Expand **⚖️ Cross-Nuclease Specificity & AAV Packaging Comparison** to compare projected off-target burden and single-AAV fit across all 7 nucleases.
   - **🔬 DNA & 3D:** Expand **🧬 Wet-Lab sgRNA Cloning Oligo Duplex & RNP Formulation Calculator**, switch vectors (`lentiCRISPRv2`, `pX330`, `T7 IVT`), and verify U6 5'-G rule handling and µL RNP stoichiometry.
   - **🎯 Base & Prime:**
     - In Base Editing, set Protospacer to `GAGTCTCAGAGAAGAAGAAG`, Target Pos `5`, Reading Frame `Frame +0`, and confirm **YE1-BE4max** is recommended with 0 bystanders in the chart and table.
     - In Prime Editing, choose `PE3` and `EVOPREQ1`, inspect the visual pegRNA blueprint, PBS Tm curve, and secondary `ngRNA` table.
   - **✨ Optimizer:** Switch the sidebar nuclease to `SaCas9` (`21 nt`) or `Cas12a` (`23 nt`) and verify the Mutation Scratchpad and Head-to-Head Duel adapt to 21/23 nt dynamically.
   - **📦 Exports & API:** Download **🧬 Download Ready-to-Order Cloning Oligos (.csv)** and **📄 Clinical PDF**, and test `/api/v1/base-edit/recommend` and `/api/v1/cloning/oligos` in the API Playground.
2. **CLI:**
   - `python -m geneweaver.cli design-oligos --guide CTAACAGTTGCTTTTATCAC --vector lenticrisprv2_bsmbi --rxns 4`
3. **TUI:**
   - `python -m geneweaver.cli scan --tui` — press `s` to cycle sort mode (`HSU_DESC` → `MM_ASC` → `POS_ASC`), `b` to toggle bulge scanning, `n` to cycle nucleases, and `r` to run a FASTA scan.
