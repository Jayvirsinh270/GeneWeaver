"""
GeneWeaver Dual-Mode Web GUI Dashboard.
Clean modular orchestrator connecting the Sidebar, Executive Target HUD,
Telemetry KPI Deck, Top-Level Workspace Switcher, and 7 Focused Workspaces.
"""

import os
import sys

# Ensure project root and src/ are in sys.path
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("src"))

import streamlit as st

from geneweaver import __version__
from geneweaver.biology.delivery_sim import CELL_TYPE_PROFILES, DELIVERY_MODALITIES
from geneweaver.biology.annotator import parse_annotation_file
from geneweaver.biology.ensembl_client import SUPPORTED_SPECIES
from geneweaver.biology.gene_search import (
    search_genes_and_diseases,
    search_genes_with_ensembl,
    extract_and_design_sgrnas_for_gene,
)
from geneweaver.biology.nucleases import get_supported_nucleases
from geneweaver.biology.on_target import evaluate_on_target_efficiency
from geneweaver.biology.presets import CLINICAL_PRESETS, calculate_gc_content, estimate_melting_temp
from geneweaver.cuda.kernels import CUDA_AVAILABLE
from geneweaver.parser.reference_fetcher import (
    ReferenceManager,
    PRESETS,
    get_clinical_panel_annotation_index,
)
from geneweaver.tui.telemetry import HardwareMonitor
from geneweaver.web.scanner import build_scan_signature, execute_alignment_scan
from geneweaver.web.styles import inject_theme_css, render_simple_guide
from geneweaver.web.views.base_prime import render_base_prime_workspace
from geneweaver.web.views.dual_epigenetic import render_dual_epigenetic_workspace
from geneweaver.web.views.exports_system import render_exports_system_workspace
from geneweaver.web.views.inspector_3d import render_inspector_3d_workspace
from geneweaver.web.views.optimizer_studio import render_optimizer_workspace
from geneweaver.web.views.patient_variants import render_patient_variants_workspace
from geneweaver.web.views.repair_lab import render_repair_lab_workspace
from geneweaver.web.views.safety_scan import render_safety_scan_workspace


# ----------------- PAGE CONFIGURATION & SESSION STATE -----------------
st.set_page_config(
    page_title="GeneWeaver | CRISPR Safety & Efficiency Engine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

WORKSPACES = [
    "📊 Safety Scan",
    "🔬 DNA & 3D",
    "✨ Optimizer",
    "🎯 Base & Prime",
    "✂️ Dual & Epi",
    "🧪 Repair & FASTQ",
    "🩺 Patient VCF",
    "📦 Exports & API",
]

defaults = {
    "theme_mode": "light",
    "ui_mode": "🔬 Expert / Research Mode",
    "active_workspace": WORKSPACES[0],
    "scan_completed": False,
    "df_hits": None,
    "metrics": None,
    "active_guide": "GAGTCCGAGCAGAAGAAGAA",
    "active_pam": "NGG",
    "selected_disease_name": "Synthetic Ground-Truth Benchmark",
    "active_cell_type": list(CELL_TYPE_PROFILES.keys())[0],
    "active_delivery": list(DELIVERY_MODALITIES.keys())[0],
    "active_nuclease": "sp_cas9",
    "scan_history": [],
    "initial_boot_done": False,
    "theme_seg": "☀️ Light",
    "ui_mode_seg": "🔬 Expert",
    "workspace_nav": WORKSPACES[0],
    "ensembl_species": "homo_sapiens",
    "ensembl_live_results": [],
    "ensembl_last_query": "",
    "active_ensembl_locus": None,
    "custom_annotation_index": None,
    "custom_annotation_name": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if st.session_state.get("theme_seg") is None:
    st.session_state["theme_seg"] = "☀️ Light" if st.session_state.theme_mode == "light" else "🌙 Dark"
if st.session_state.get("ui_mode_seg") is None:
    st.session_state["ui_mode_seg"] = "🌱 Simple" if "Simple" in st.session_state.ui_mode else "🔬 Expert"
if st.session_state.get("workspace_nav") is None:
    st.session_state["workspace_nav"] = st.session_state.active_workspace

is_light = st.session_state.theme_mode == "light"
is_simple = "Simple" in str(st.session_state.get("ui_mode_seg", st.session_state.ui_mode))
inject_theme_css(is_light=is_light)

ref_mgr = ReferenceManager()
hw_monitor = HardwareMonitor(device_ids=[0, 1])


# ----------------- SIDEBAR: TARGET & PARAMETER CONTROLS -----------------
with st.sidebar:
    st.markdown("## 🧬 GeneWeaver")
    st.caption(
        "Plain-English DNA Safety & Gene Editing Explorer"
        if is_simple
        else "Clinical CRISPR Discovery & Off-Target Safety Suite"
    )

    # Quick Theme & Experience Switchers
    st.markdown("### 🎨 Theme & Experience")
    theme_choice = st.segmented_control(
        "Appearance",
        ["☀️ Light", "🌙 Dark"],
        key="theme_seg",
        label_visibility="collapsed",
    )
    if theme_choice is not None:
        new_theme = "light" if "Light" in theme_choice else "dark"
        if new_theme != st.session_state.theme_mode:
            st.session_state.theme_mode = new_theme
            st.rerun()

    ui_choice = st.segmented_control(
        "Experience Mode",
        ["🌱 Simple", "🔬 Expert"],
        key="ui_mode_seg",
        label_visibility="collapsed",
    )
    if ui_choice is not None:
        st.session_state.ui_mode = (
            "🌱 Simple / Beginner Mode" if "Simple" in ui_choice else "🔬 Expert / Research Mode"
        )
    is_simple = "Simple" in st.session_state.ui_mode

    st.markdown("---")
    st.markdown("### ✂️ 1. Choose DNA Scissors" if is_simple else "### 🧬 Nuclease Architecture")
    nuc_dict = get_supported_nucleases()
    nuc_keys = list(nuc_dict.keys())
    sel_nuc = st.selectbox(
        "Which CRISPR Scissors to Use" if is_simple else "Endonuclease System",
        options=nuc_keys,
        format_func=lambda k: f"{nuc_dict[k].name} ({nuc_dict[k].canonical_pam} PAM)",
        index=nuc_keys.index(st.session_state.active_nuclease) if st.session_state.active_nuclease in nuc_keys else 0,
        help="Most beginners keep Standard SpCas9. Switch here for Cas12a or compact AAV scissors.",
    )
    if sel_nuc != st.session_state.active_nuclease:
        st.session_state.active_nuclease = sel_nuc
        n_prof = nuc_dict[sel_nuc]
        st.session_state.active_pam = n_prof.canonical_pam
        if len(st.session_state.active_guide) != n_prof.guide_length_nt:
            if len(st.session_state.active_guide) < n_prof.guide_length_nt:
                st.session_state.active_guide = st.session_state.active_guide.ljust(n_prof.guide_length_nt, "A")
            else:
                st.session_state.active_guide = st.session_state.active_guide[:n_prof.guide_length_nt]
        st.rerun()

    st.markdown("---")
    st.markdown("### 🔍 Find Any Disease or Gene" if is_simple else "### 🔍 Disease, Gene & Live Ensembl Search")
    sp_keys = list(SUPPORTED_SPECIES.keys())
    sel_species = st.selectbox(
        "Species (Human, Mouse, etc.)" if is_simple else "Target Genome Species",
        options=sp_keys,
        format_func=lambda k: SUPPORTED_SPECIES[k],
        index=sp_keys.index(st.session_state.ensembl_species) if st.session_state.ensembl_species in sp_keys else 0,
        key="species_select_box",
    )
    st.session_state.ensembl_species = sel_species

    search_q = st.text_input(
        "Type a Disease or Gene Name" if is_simple else "Disease or Gene Symbol",
        placeholder="e.g. Sickle Cell, Huntington, EGFR, VEGFA...",
        key="search_disease_input",
    )
    fetch_live_btn = st.button(
        ("🌐 Look Up Gene Online" if is_simple else "🌐 Query Live Ensembl REST API")
        if search_q
        else ("🌐 Type a gene name above first" if is_simple else "🌐 Enter a gene symbol above to query Ensembl"),
        disabled=not bool(search_q.strip()),
        width="stretch",
        key="fetch_ensembl_btn",
    )

    if fetch_live_btn and search_q.strip():
        with st.spinner(f"Querying Ensembl ({SUPPORTED_SPECIES[sel_species]}) for `{search_q.strip().upper()}`..."):
            live_matches = search_genes_with_ensembl(
                search_q.strip(),
                species=sel_species,
                allow_live_ensembl=True,
            )
            st.session_state.ensembl_live_results = live_matches
            st.session_state.ensembl_last_query = f"{sel_species}:{search_q.strip().upper()}"
            if not live_matches:
                st.warning(f"No gene or disease found on Ensembl for '{search_q.strip()}'.")

    if search_q:
        cur_query_tag = f"{sel_species}:{search_q.strip().upper()}"
        if st.session_state.ensembl_last_query == cur_query_tag and st.session_state.ensembl_live_results:
            matched = st.session_state.ensembl_live_results
        else:
            matched = search_genes_and_diseases(search_q) if sel_species == "homo_sapiens" else []

        if matched:
            st.caption(f"Found {len(matched)} matching target(s):")
            for g in matched[:3]:
                with st.expander(f"🧬 **{g.gene_symbol}** — {g.disease_indication[:42]}", expanded=True):
                    st.markdown(f"**Locus:** `{g.chromosome}` · **Source:** `{g.source}`")
                    st.caption(g.clinical_summary)
                    active_n = nuc_dict.get(st.session_state.active_nuclease, nuc_dict["sp_cas9"])
                    auto_cands = extract_and_design_sgrnas_for_gene(
                        g,
                        target_pam=active_n.canonical_pam,
                        max_candidates=2,
                        pam_orientation=active_n.pam_orientation,
                        guide_length=active_n.guide_length_nt,
                    )
                    for ac in auto_cands:
                        if st.button(
                            f"🎯 Load #{ac.rank} ({ac.strand}): {ac.guide_seq} ({ac.on_target_score}%)",
                            key=f"auto_lead_{g.gene_symbol}_{ac.rank}",
                            width="stretch",
                        ):
                            st.session_state.active_guide = ac.guide_seq
                            st.session_state.selected_disease_name = f"{g.gene_symbol} ({g.disease_indication[:36]})"
                            st.session_state.trigger_scan = True
                            st.toast(f"Adopted {g.gene_symbol} lead guide! Scanning...", icon="🎯")
                            st.rerun()

                    if auto_cands and st.button(
                        f"🌐 Scan Real {g.gene_symbol} Locus (±10 kb)",
                        key=f"scan_real_locus_{g.gene_symbol}",
                        width="stretch",
                    ):
                        with st.spinner(f"Fetching real {g.chromosome} genomic slice for {g.gene_symbol}..."):
                            f_path, c_off, ens_idx = ref_mgr.get_ensembl_gene_locus(g, flank_bp=10_000)
                        st.session_state.active_ensembl_locus = {
                            "gene": g.gene_symbol,
                            "fasta_path": f_path,
                            "coord_offset": c_off,
                            "annotation_index": ens_idx,
                            "label": f"{g.gene_symbol} ({g.chromosome} Real Locus)",
                        }
                        st.session_state.active_guide = auto_cands[0].guide_seq
                        st.session_state.selected_disease_name = f"{g.gene_symbol} (Real {g.chromosome} Locus)"
                        st.session_state.trigger_scan = True
                        st.toast(f"Loaded real {g.gene_symbol} locus FASTA + exons!", icon="🧬")
                        st.rerun()
        elif not fetch_live_btn:
            st.info(f"No local match for '{search_q}'. Click **Query Live Ensembl REST API** above to fetch any real gene!")

    st.markdown("---")
    st.markdown("### 🏥 Try a Real Disease Example" if is_simple else "### 1. Clinical Presets")
    preset_cols = st.columns(2)
    if preset_cols[0].button("🩸 Casgevy\n(Sickle Cell)", width="stretch"):
        p = CLINICAL_PRESETS["sickle_cell_bcl11a"]
        st.session_state.active_guide = p.guide_seq_20nt
        st.session_state.active_pam = p.pam_motif
        st.session_state.selected_disease_name = p.disease_name
        st.session_state.trigger_scan = True
        st.rerun()

    if preset_cols[1].button("🫀 NTLA-2001\n(ATTR Disease)", width="stretch"):
        p = CLINICAL_PRESETS["attr_amyloidosis_ttr"]
        st.session_state.active_guide = p.guide_seq_20nt
        st.session_state.active_pam = p.pam_motif
        st.session_state.selected_disease_name = p.disease_name
        st.session_state.trigger_scan = True
        st.rerun()

    preset_cols2 = st.columns(2)
    if preset_cols2[0].button("🎗️ BRAF V600E\n(Oncology)", width="stretch"):
        p = CLINICAL_PRESETS["oncogene_braf_v600e"]
        st.session_state.active_guide = p.guide_seq_20nt
        st.session_state.active_pam = p.pam_motif
        st.session_state.selected_disease_name = p.disease_name
        st.session_state.trigger_scan = True
        st.rerun()

    if preset_cols2[1].button("🎯 Benchmark\n(Default)", width="stretch"):
        st.session_state.active_guide = "GAGTCCGAGCAGAAGAAGAA"
        st.session_state.active_pam = "NGG"
        st.session_state.selected_disease_name = "Synthetic Ground-Truth Benchmark"
        st.session_state.trigger_scan = True
        st.rerun()

    st.markdown("---")
    st.markdown("### 🎯 Target DNA Address" if is_simple else "### 2. Guide RNA & PAM")
    curr_nuc = nuc_dict.get(st.session_state.active_nuclease, nuc_dict["sp_cas9"])
    req_len = curr_nuc.guide_length_nt

    raw_guide = st.text_input(
        f"{req_len}-Letter DNA Address (A, C, G, T)" if is_simple else f"Target Guide Spacer ({req_len} nt)",
        value=st.session_state.active_guide,
        max_chars=32,
        help=f"The {req_len}-letter DNA sequence that steers CRISPR to your target gene.",
    ).upper().strip()

    guide_len = len(raw_guide)
    gc_pct = calculate_gc_content(raw_guide)
    tm_est = estimate_melting_temp(raw_guide)
    on_target_preview = evaluate_on_target_efficiency(raw_guide, curr_nuc.canonical_pam)

    diag_color = "#059669" if guide_len == req_len else ("#D97706" if guide_len < req_len else "#E11D48")
    eff_color = "#059669" if on_target_preview.score >= 70 else ("#D97706" if on_target_preview.score >= 50 else "#E11D48")
    eff_block = (
        f"<div style='margin-top:4px;'>🎯 <strong>{'Cutting Strength' if is_simple else 'Doench \'16 Score'}:</strong> "
        f"<span style='color:{eff_color}; font-weight:700;'>{on_target_preview.score}/100 ({on_target_preview.tier})</span></div>"
        if guide_len == req_len
        else ""
    )
    st.markdown(
        f"""
        <div class="sidebar-preview-pill">
            <div>
                {'Letters' if is_simple else 'Length'}: <strong style="color:{diag_color};">{guide_len}/{req_len}</strong> |
                GC: <strong>{gc_pct}%</strong> |
                Tm: <strong>{tm_est}°C</strong>
            </div>
            {eff_block}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if guide_len == req_len and on_target_preview.penalties:
        st.caption(f"⚠️ {on_target_preview.penalties[0]}")

    if curr_nuc.id == "cas12a_cpf1":
        pam_options = ["TTTV (Cas12a Canonical 5'-PAM)", "TTTA (Cas12a Subtype A)", "TTTC (Cas12a Subtype C)", "TTTG (Cas12a Alternate G)"]
    elif curr_nuc.id == "sa_cas9":
        pam_options = ["NNGRRT (SaCas9 Canonical 3'-PAM)", "NNGGAT (SaCas9 Variant)", "NNGGGT (SaCas9 Variant)", "NNGAAT (SaCas9 Alternate)"]
    elif curr_nuc.id == "cas_mini":
        pam_options = ["TTTR (CasMINI Canonical 5'-PAM)", "TTTA (CasMINI Subtype A)", "TTTG (CasMINI Subtype G)"]
    elif curr_nuc.id == "spry_cas9":
        pam_options = ["NRN (SpRY Optimal 3'-PAM)", "NYN (SpRY Secondary 3'-PAM)", "NGG (SpRY Canonical NGG)", "NNN (SpRY Unconstrained)"]
    else:
        pam_options = ["NGG (SpCas9 Canonical)", "NAG (SpCas9 Alternate)", "NGA (SpCas9 Variant)"]

    pam_idx = next((idx_p for idx_p, opt in enumerate(pam_options) if opt.startswith(st.session_state.active_pam)), 0)
    pam_choice = st.selectbox(
        "Safety Lock (PAM)" if is_simple else f"PAM Motif ({curr_nuc.pam_orientation})",
        pam_options,
        index=pam_idx,
    )
    raw_pam = pam_choice.split()[0]
    st.session_state.active_pam = raw_pam

    with st.expander(
        "⚙️ Tissue, Delivery & Extra Scan Settings" if is_simple else "⚙️ Genome Source, BED/GTF Tracks & Delivery",
        expanded=False,
    ):
        source_choices = ["Benchmark / Clinical Preset", "Upload Custom .FASTA"]
        if st.session_state.active_ensembl_locus is not None:
            source_choices.append("Active Ensembl Gene Locus")
            default_src_idx = 2
        else:
            default_src_idx = 0

        data_source_mode = st.radio(
            "Genome Source",
            source_choices,
            index=default_src_idx,
            horizontal=True,
        )
        fasta_target_path = ""
        active_coord_offset = 0
        active_annotation_index = st.session_state.custom_annotation_index
        active_annotation_tag = st.session_state.custom_annotation_name or "default"

        if data_source_mode == "Benchmark / Clinical Preset":
            preset_options = ref_mgr.list_available_presets()
            preset_keys = list(preset_options.keys())
            dflt_p_idx = preset_keys.index("synthetic_1mb") if "synthetic_1mb" in preset_keys else 0
            selected_preset_key = st.selectbox(
                "Preset File",
                options=preset_keys,
                index=dflt_p_idx,
                format_func=lambda k: preset_options[k],
                key="preset_file_select",
            )
            fasta_target_path = ref_mgr.get_preset_path(selected_preset_key, default_guide=raw_guide)
            st.caption(f"📄 `{os.path.basename(fasta_target_path)}` ({PRESETS[selected_preset_key]['length_bp']:,} bp)")
            if selected_preset_key == "real_clinical_panel" and active_annotation_index is None:
                active_annotation_index = get_clinical_panel_annotation_index()
                active_annotation_tag = "clinical_panel_exons"
        elif data_source_mode == "Active Ensembl Gene Locus" and st.session_state.active_ensembl_locus is not None:
            ens_loc = st.session_state.active_ensembl_locus
            fasta_target_path = ens_loc["fasta_path"]
            active_coord_offset = ens_loc["coord_offset"]
            if active_annotation_index is None:
                active_annotation_index = ens_loc["annotation_index"]
                active_annotation_tag = f"ensembl_{ens_loc['gene']}"
            st.success(f"🧬 Active Ensembl Slice: **{ens_loc['label']}**")
        else:
            uploaded_file = st.file_uploader("Upload .fa / .fasta file", type=["fa", "fasta", "fna"])
            if uploaded_file is not None:
                upload_dir = "data/uploads"
                os.makedirs(upload_dir, exist_ok=True)
                fasta_target_path = os.path.join(upload_dir, uploaded_file.name)
                with open(fasta_target_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.success(f"Uploaded: `{uploaded_file.name}` ({os.path.getsize(fasta_target_path):,} bytes)")

        # Custom BED / GTF / GFF3 Annotation Track Overlay
        uploaded_ann = st.file_uploader(
            "Overlay Gene Annotation Track (.bed / .gtf / .gff3)",
            type=["bed", "gtf", "gff", "gff3"],
            key="ann_track_uploader",
        )
        if uploaded_ann is not None:
            ann_text = uploaded_ann.getvalue().decode("utf-8", errors="replace")
            parsed_idx = parse_annotation_file(uploaded_ann.name, ann_text)
            st.session_state.custom_annotation_index = parsed_idx
            st.session_state.custom_annotation_name = uploaded_ann.name
            active_annotation_index = parsed_idx
            active_annotation_tag = f"track_{uploaded_ann.name}_{parsed_idx.interval_count}"
            st.success(f"🗂️ Loaded {parsed_idx.interval_count:,} intervals from `{uploaded_ann.name}`")
        elif st.session_state.custom_annotation_index is not None:
            if st.button("🗑️ Clear Custom Annotation Track", width="stretch", key="clear_ann_track_btn"):
                st.session_state.custom_annotation_index = None
                st.session_state.custom_annotation_name = ""
                st.rerun()

        max_mismatches = st.slider(
            "Max Allowed DNA Typos" if is_simple else "Max Allowed Mismatches",
            min_value=1, max_value=6, value=4,
            help="How many letter differences to allow when hunting for accidental cut sites." if is_simple else None,
        )
        min_score = st.slider(
            "Minimum Risk Cutoff" if is_simple else "Min Cleavage Score Cutoff",
            min_value=0.00, max_value=1.00, value=0.01, step=0.01,
        )
        include_bulges = st.toggle(
            "🧬 Also Check 1-Letter DNA Loops (Bulges)" if is_simple else "🧬 Include 1-nt DNA/RNA Bulges",
            value=False,
            help="Detect off-target sites where a DNA letter pops out or loops during binding." if is_simple else "Detect off-target sites with 1-nucleotide DNA insertions or RNA loops (Cas-OFFinder mode).",
            key="include_bulges_toggle",
        )

        cell_options = list(CELL_TYPE_PROFILES.keys())
        sel_cell = st.selectbox(
            "Target Body Cell / Tissue" if is_simple else "Target Cell / Tissue",
            cell_options,
            index=cell_options.index(st.session_state.active_cell_type) if st.session_state.active_cell_type in cell_options else 0,
        )
        st.session_state.active_cell_type = sel_cell

        deliv_options = list(DELIVERY_MODALITIES.keys())
        sel_deliv = st.selectbox(
            "Medicine Delivery Method" if is_simple else "Delivery Modality",
            deliv_options,
            index=deliv_options.index(st.session_state.active_delivery) if st.session_state.active_delivery in deliv_options else 0,
        )
        st.session_state.active_delivery = sel_deliv

    st.markdown("")
    scan_btn_label = "🚀 Launch DNA Safety Scan" if is_simple else "🚀 Launch Alignment Scan"
    start_btn = st.button(scan_btn_label, type="primary", width="stretch")


# ----------------- AUTO-BOOT OR MANUAL SCAN EXECUTION -----------------
should_auto_boot = not st.session_state.initial_boot_done
should_scan = start_btn or st.session_state.get("trigger_scan", False) or should_auto_boot

if should_scan:
    st.session_state.trigger_scan = False
    is_boot_scan = should_auto_boot and not start_btn
    st.session_state.initial_boot_done = True

    success = execute_alignment_scan(
        raw_guide=raw_guide,
        raw_pam=raw_pam,
        curr_nuc=curr_nuc,
        fasta_target_path=fasta_target_path,
        max_mismatches=max_mismatches,
        min_score=min_score,
        cell_type=st.session_state.active_cell_type,
        delivery_modality=st.session_state.active_delivery,
        disease_name=st.session_state.selected_disease_name,
        include_bulges=include_bulges,
        custom_annotation_index=active_annotation_index,
        coord_offset=active_coord_offset,
        annotation_tag=active_annotation_tag,
        show_progress=not is_boot_scan,
    )
    if success and not is_boot_scan:
        st.toast("Alignment scan completed successfully!", icon="✅")


# ----------------- EXECUTIVE BRAND HEADER & TARGET HUD -----------------
hw_stats = hw_monitor.query_stats()
gpu0 = hw_stats[0] if len(hw_stats) > 0 else None
active_backend = (
    st.session_state.metrics.get("backend_name", "Vectorized SIMD Engine")
    if st.session_state.get("metrics")
    else ("CUDA Shared-Mem GPU" if CUDA_AVAILABLE else "Vectorized SIMD Engine")
)
engine_pill_cls = "status-pill-green" if CUDA_AVAILABLE else "status-pill-indigo"
engine_pill_txt = active_backend

st.markdown(
    f"""
    <div class="brand-header-container">
        <div class="brand-title-row">
            <div class="brand-title-left">
                <div class="brand-logo-pill" aria-hidden="true">🧬</div>
                <div>
                    <h1 class="brand-name">GeneWeaver <span class="brand-name-sub">· {'Beginner-Friendly Explorer' if is_simple else 'Clinical CRISPR Suite'}</span></h1>
                    <p class="brand-subtitle">{'Plain-English DNA Safety Checker, Gene Repair Predictor &amp; Step-by-Step CRISPR Guide' if is_simple else 'Whole-Genome Off-Target Safety, Epigenetic Tuning, Base/Prime Design &amp; Structural Inspection'}</p>
                </div>
            </div>
            <div class="brand-status-pills">
                <span class="status-pill {engine_pill_cls}">
                    <span class="status-pill-pulse" aria-hidden="true"></span>
                    {engine_pill_txt}
                </span>
                <span class="status-pill status-pill-indigo">v{__version__} {'Guided' if is_simple else 'Bidirectional'}</span>
                <span class="status-pill">{'🌱 Simple Mode Active' if is_simple else '🔬 Expert Mode'}</span>
            </div>
        </div>
        <div class="hud-capsule-row">
            <div class="hud-chip"><span>{'Disease / Target:' if is_simple else 'Target:'}</span><strong>{st.session_state.selected_disease_name}</strong></div>
            <div class="hud-chip"><span>{'DNA Address:' if is_simple else 'Lead Spacer:'}</span><strong class="hud-chip-mono">{raw_guide}</strong></div>
            <div class="hud-chip"><span>{'Safety Lock:' if is_simple else 'PAM Lock:'}</span><strong class="hud-chip-pam">{raw_pam}</strong></div>
            <div class="hud-chip"><span>{'Scissors:' if is_simple else 'Nuclease:'}</span><strong>{curr_nuc.name}</strong></div>
            <div class="hud-chip"><span>{'DNA Strands:' if is_simple else 'Strands:'}</span><strong>{'Both Sides (+ / -)' if is_simple else '(+ / -) Bidirectional'}</strong></div>
            <div class="hud-chip"><span>{'Max Typos:' if is_simple else 'Mismatch Limit:'}</span><strong>&le; {max_mismatches} bp{' + Bulges' if include_bulges else ''}</strong></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Detect stale scan results if sidebar inputs changed since the last scan
current_sig = build_scan_signature(
    raw_guide=raw_guide,
    raw_pam=raw_pam,
    nuclease_id=curr_nuc.id,
    fasta_path=fasta_target_path,
    max_mismatches=max_mismatches,
    min_score=min_score,
    cell_type=st.session_state.active_cell_type,
    delivery=st.session_state.active_delivery,
    include_bulges=include_bulges,
    annotation_tag=active_annotation_tag,
)
if st.session_state.scan_completed and st.session_state.get("last_scan_signature") != current_sig:
    stale_c1, stale_c2 = st.columns([4, 1])
    with stale_c1:
        st.info("🔄 **Parameters updated** since the last scan. Refresh to align against the new settings.")
    with stale_c2:
        if st.button("⚡ Refresh Scan", type="primary", width="stretch", key="refresh_stale_btn"):
            st.session_state.trigger_scan = True
            st.rerun()

# CRISPR 101 Explainer (compact collapsible)
with st.expander("💡 **What is CRISPR? Click for a 30-second simple guide**", expanded=False):
    col_e1, col_e2, col_e3, col_e4 = st.columns(4)
    with col_e1:
        st.markdown("#### ✂️ 1. Molecular Scissors\n**Cas9** is a protein engineered to cut DNA at a disease gene location.")
    with col_e2:
        st.markdown("#### 🎯 2. GPS Guide (20nt)\nA **20-letter guide** directs the scissors to an exact sequence.")
    with col_e3:
        st.markdown("#### 🔒 3. Safety Lock (PAM)\nScissors only cut when a short sequence (`NGG`) sits beside the target.")
    with col_e4:
        st.markdown("#### 🚨 4. Off-Target Cuts\nNear-matching sites with 1–4 typos risk unwanted cuts. **GeneWeaver catches them.**")


# ----------------- TOP TELEMETRY DECK -----------------
col1, col2, col3, col4, col5 = st.columns(5)
if st.session_state.scan_completed and st.session_state.metrics is not None:
    m = st.session_state.metrics

    if m["high_risk_count"] == 0:
        safety_score, safety_status = 100, "🟢 High Safety"
    elif m["high_risk_count"] == 1:
        safety_score, safety_status = 80, "🟡 Caution Needed"
    else:
        safety_score = max(35, 100 - (m["high_risk_count"] * 18))
        safety_status = "🔴 High Danger"

    with col1:
        st.metric(
            label="⏱️ Scan Time" if is_simple else "Scan Duration",
            value=f"{m['elapsed']:.2f} s" if is_simple else f"{m['elapsed']:.3f} s",
            delta="Fast Compute" if is_simple else "Wall time",
        )
    with col2:
        st.metric(
            label="📖 DNA Scanned" if is_simple else "Throughput",
            value=f"{m['total_bp']:,} bp" if is_simple else f"{m['throughput_mbp']:.2f} Mbp/s",
            delta=f"{m['throughput_mbp']:.1f} Mbp/s" if is_simple else f"{m['total_bp']:,} bp",
        )
    with col3:
        st.metric(
            label="🎯 Cutting Efficacy" if is_simple else "On-Target (Doench '16)",
            value=f"{m['on_target_score']}/100",
            delta=f"{m['on_target_tier']}",
            delta_color="normal" if m["on_target_score"] >= 65 else "inverse",
        )
    with col4:
        if is_simple:
            st.metric("🛡️ Safety Score", f"{safety_score}/100", delta=safety_status, delta_color="normal" if safety_score >= 80 else "inverse")
        else:
            st.metric(
                "Off-Targets Found",
                f"{m['total_candidates']:,}",
                delta=f"{m['high_risk_count']} High Risk | {m['exonic_hits_count']} Exons",
                delta_color="inverse" if m["high_risk_count"] > 0 else "normal",
            )
    with col5:
        if is_simple:
            st.metric(
                "⚠️ Danger Sites",
                f"{m['high_risk_count']}",
                delta=f"{m['cancer_hallmark_hits_count']} Cancer Genes" if m["cancer_hallmark_hits_count"] > 0 else "0 Cancer Genes",
                delta_color="inverse" if m["cancer_hallmark_hits_count"] > 0 else "normal",
            )
        else:
            hw_label = f"GPU 0: {gpu0.utilization_pct:.0f}%" if (CUDA_AVAILABLE and gpu0) else "Active Engine"
            hw_val = f"{gpu0.temperature_c}°C" if (CUDA_AVAILABLE and gpu0) else "SIMD Vector"
            hw_delta = (
                f"{gpu0.vram_used_gb:.1f}/{gpu0.vram_total_gb:.1f} GB"
                if (CUDA_AVAILABLE and gpu0)
                else f"+{m.get('plus_strand_count', 0)} / -{m.get('minus_strand_count', 0)} Strands"
            )
            st.metric(label=hw_label, value=hw_val, delta=hw_delta)


# Plain-English Start Here Strip & Tab Map in Simple Mode
if is_simple and st.session_state.scan_completed and st.session_state.metrics is not None:
    _m_sim = st.session_state.metrics
    _hi_sim = int(_m_sim.get("high_risk_count", 0))
    _verdict_txt = (
        f"<strong>Good news:</strong> Your target looks clean (<strong>0 accidental danger cuts</strong>) with "
        f"<strong>{_m_sim['on_target_score']}/100</strong> cutting strength."
        if _hi_sim == 0
        else f"<strong>Heads up:</strong> Found <strong>{_hi_sim} risky look-alike DNA site(s)</strong> that could get cut by mistake. "
        f"Check the red cards below, or click <strong>✨ Optimizer</strong> to auto-fix your DNA guide."
    )
    render_simple_guide(
        is_simple=True,
        title="How to Read This Website (No Science Degree Needed)",
        plain_summary=_verdict_txt,
        bullets=[
            "<strong>Step 1 (Left Sidebar):</strong> Pick a disease preset (like Sickle Cell) or search any gene name, then press <em>Launch DNA Safety Scan</em>.",
            "<strong>Step 2 (Numbers Above):</strong> Aim for high <strong>Safety Score</strong> (80–100) and high <strong>Cutting Efficacy</strong> (65+).",
            "<strong>Step 3 (Tabs Below):</strong> <strong>📊 Safety Scan</strong> = Is it safe? · <strong>🔬 DNA & 3D</strong> = Spell-check DNA · <strong>✨ Optimizer</strong> = Auto-fix risky guides · <strong>🎯 Base & Prime</strong> = 1-letter pencil · <strong>✂️ Dual & Epi</strong> = Snip a chunk / Dim gene · <strong>🧪 Repair & FASTQ</strong> = How DNA heals · <strong>🩺 Patient VCF</strong> = Personal DNA match · <strong>📦 Exports</strong> = Download reports.",
        ],
    )

# ----------------- TOP-LEVEL WORKSPACE NAVIGATION BAR -----------------
st.markdown("")
selected_ws = st.segmented_control(
    "Workspace",
    WORKSPACES,
    key="workspace_nav",
    label_visibility="collapsed",
)
if selected_ws is not None and selected_ws != st.session_state.active_workspace:
    st.session_state.active_workspace = selected_ws

active_ws = st.session_state.active_workspace
st.markdown("---")


# ----------------- WORKSPACE ROUTER -----------------
if active_ws == WORKSPACES[0]:
    render_safety_scan_workspace(
        is_simple=is_simple,
        is_light=is_light,
        max_mismatches=max_mismatches,
        gc_pct=gc_pct,
        tm_est=tm_est,
        on_target_preview=on_target_preview,
        raw_guide=raw_guide,
        curr_nuc=curr_nuc,
    )
elif active_ws == WORKSPACES[1]:
    render_inspector_3d_workspace(is_simple=is_simple, is_light=is_light)
elif active_ws == WORKSPACES[2]:
    render_optimizer_workspace(
        is_light=is_light,
        raw_guide=raw_guide,
        raw_pam=raw_pam,
        fasta_path=fasta_target_path,
        nuclease_id=curr_nuc.id,
        max_mismatches=max_mismatches,
        include_bulges=include_bulges,
        is_simple=is_simple,
    )
elif active_ws == WORKSPACES[3]:
    render_base_prime_workspace(raw_guide=raw_guide, is_light=is_light, is_simple=is_simple)
elif active_ws == WORKSPACES[4]:
    render_dual_epigenetic_workspace(is_light=is_light, is_simple=is_simple)
elif active_ws == WORKSPACES[5]:
    render_repair_lab_workspace(
        is_simple=is_simple,
        is_light=is_light,
        raw_guide=raw_guide,
        raw_pam=raw_pam,
        curr_nuc=curr_nuc,
        fasta_path=fasta_target_path,
    )
elif active_ws == WORKSPACES[6]:
    render_patient_variants_workspace(is_light=is_light, is_simple=is_simple)
else:
    render_exports_system_workspace(is_simple=is_simple, is_light=is_light, raw_guide=raw_guide, gpu0=gpu0)
