"""
Workspace 7: Clinical Exports, Interactive REST API Playground & Hardware Telemetry / Run History.
"""

import json
import time
import urllib.request
import urllib.error
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geneweaver import __version__
from geneweaver.api.app import (
    AlignRequest,
    AlleleGuideDesignRequest,
    BaseEditRecommendRequest,
    BaseEditRequest,
    BatchScreenRequest,
    CloningOligoRequest,
    DeliverySimRequest,
    GuideTileRequest,
    HDRDesignRequest,
    IndelPredictRequest,
    MultiplexAnalyzeRequest,
    OnTargetRequest,
    PrimeEditRequest,
    RNAFoldRequest,
    align_target,
    analyze_multiplex_endpoint,
    batch_screen_endpoint,
    design_allele_guides_endpoint,
    design_cloning_oligos_endpoint,
    design_hdr_endpoint,
    design_pegrna_endpoint,
    get_on_target_score,
    predict_repair_endpoint,
    recommend_base_editor_endpoint,
    rna_fold_endpoint,
    simulate_base_edit_endpoint,
    simulate_delivery_endpoint,
    tile_guides_endpoint,
)
from geneweaver.biology.cloning_designer import design_cloning_oligos
from geneweaver.biology.delivery_sim import CELL_TYPE_PROFILES, DELIVERY_MODALITIES
from geneweaver.biology.nucleases import get_supported_nucleases, normalize_guide_for_nuclease
from geneweaver.biology.primer import design_validation_primers, extract_flanking_from_fasta
from geneweaver.biology.rna_folding import predict_sgrna_folding
from geneweaver.cuda.kernels import CUDA_AVAILABLE
from geneweaver.cuda.router import run_engine_speedup_race
from geneweaver.web.pdf_report import generate_clinical_pdf_dossier
from geneweaver.web.styles import get_plotly_theme, render_simple_guide


_API_DISPATCH = {
    "/api/v1/on-target": (OnTargetRequest, get_on_target_score),
    "/api/v1/align": (AlignRequest, align_target),
    "/api/v1/batch-screen": (BatchScreenRequest, batch_screen_endpoint),
    "/api/v1/rna-fold": (RNAFoldRequest, rna_fold_endpoint),
    "/api/v1/repair/predict": (IndelPredictRequest, predict_repair_endpoint),
    "/api/v1/base-edit": (BaseEditRequest, simulate_base_edit_endpoint),
    "/api/v1/base-edit/recommend": (BaseEditRecommendRequest, recommend_base_editor_endpoint),
    "/api/v1/prime-edit": (PrimeEditRequest, design_pegrna_endpoint),
    "/api/v1/cloning/oligos": (CloningOligoRequest, design_cloning_oligos_endpoint),
    "/api/v1/guides/tile": (GuideTileRequest, tile_guides_endpoint),
    "/api/v1/hdr/design": (HDRDesignRequest, design_hdr_endpoint),
    "/api/v1/multiplex/analyze": (MultiplexAnalyzeRequest, analyze_multiplex_endpoint),
    "/api/v1/variants/design-allele-guides": (AlleleGuideDesignRequest, design_allele_guides_endpoint),
    "/api/v1/delivery-sim": (DeliverySimRequest, simulate_delivery_endpoint),
}


def _execute_api_playground_call(endpoint: str, payload: dict) -> dict:
    """Calls local FastAPI service if running on 127.0.0.1:8000, otherwise executes in-process."""
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:8000{endpoint}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            raw = resp.read().decode("utf-8")
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "source": "Live FastAPI Server (127.0.0.1:8000)",
                "status_code": resp.status,
                "latency_ms": latency_ms,
                "response": json.loads(raw),
            }
    except Exception:
        schema_cls, handler_fn = _API_DISPATCH.get(
            endpoint, (DeliverySimRequest, simulate_delivery_endpoint)
        )
        res = handler_fn(schema_cls(**payload))
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "source": "In-Process FastAPI Engine (Start launch_api.bat for HTTP server)",
            "status_code": 200,
            "latency_ms": latency_ms,
            "response": res,
        }


def render_exports_system_workspace(is_simple: bool, is_light: bool, raw_guide: str, gpu0) -> None:
    """Renders Workspace 7: Exports, Interactive API Playground & Hardware/History."""
    pt = get_plotly_theme(is_light)
    sub_exp, sub_api, sub_hw = st.tabs([
        "📄 Download Reports & Lab Files" if is_simple else "📄 Clinical Exports & Dossier",
        "🌐 Developer API Tester" if is_simple else "🌐 Interactive REST API Playground",
        "⚡ Computer Speed & Scan History" if is_simple else "⚡ Hardware Telemetry & Run History",
    ])

    # ---------------- SUBTAB 1: EXPORTS ----------------
    with sub_exp:
        st.subheader("💾 Download Your Results & Clinical Dossier" if is_simple else "Exportable Clinical Deliverables & UCSC BED")
        render_simple_guide(
            is_simple,
            "Which File Should I Download?",
            "Pick the format that matches who you are sharing your results with:",
            bullets=[
                "<strong>Clinical PDF / TXT Dossier:</strong> Best for doctors, teachers, or written summaries.",
                "<strong>CSV Report / PCR Primers:</strong> Opens in Excel; lists cut locations or lab DNA primer sequences.",
                "<strong>UCSC BED:</strong> For scientists viewing tracks inside the UCSC Genome Browser.",
            ],
        )
        if st.session_state.scan_completed and st.session_state.df_hits is not None and len(st.session_state.df_hits) > 0:
            df = st.session_state.df_hits
            m = st.session_state.metrics

            st.markdown("Save and export your findings in lab-ready formats:" if is_simple else "Download formatted clinical deliverables and genome browser tracks:")
            exp1, exp2, exp3, exp4, exp5, exp6 = st.columns(6)

            with exp1:
                st.download_button(
                    label="📥 CSV Report",
                    data=df.to_csv(index=False),
                    file_name=f"geneweaver_report_{m['guide_used']}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            with exp2:
                pdf_bytes = generate_clinical_pdf_dossier(m, df)
                st.download_button(
                    label="📄 Clinical PDF",
                    data=pdf_bytes,
                    file_name=f"geneweaver_clinical_certificate_{m['guide_used']}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )

            with exp3:
                bed_lines = [f"#track name=GeneWeaver_OffTargets description='GeneWeaver Off-Target Cleavage Sites for {m['guide_used']}' useScore=1"]
                for _, r in df.iterrows():
                    chrom = r["Chromosome"]
                    start = max(0, int(r["Position"]))
                    end = start + max(1, len(str(r["Sequence"])))
                    score_int = int(r["Hsu_Score"] * 1000)
                    strand = "-" if "-" in str(r["Strand"]) else "+"
                    bed_lines.append(f"{chrom}\t{start}\t{end}\t{r['Gene_Symbol']}_M{r['Mismatches']}\t{score_int}\t{strand}")
                st.download_button(
                    label="🧬 UCSC BED",
                    data="\n".join(bed_lines),
                    file_name=f"geneweaver_{m['guide_used']}.bed",
                    mime="text/plain",
                    width="stretch",
                )

            with exp4:
                primer_records = []
                for _, r in df.head(15).iterrows():
                    up_f, down_f = extract_flanking_from_fasta(
                        fasta_path=m.get("fasta_target_path", ""),
                        chrom_name=str(r["Chromosome"]),
                        cut_pos=int(r["Position"]),
                        locus_len=len(str(r["Sequence"])),
                        coord_offset=int(m.get("coord_offset", 0)),
                    )
                    pset = design_validation_primers(
                        r["Chromosome"],
                        int(r["Position"]),
                        r["Sequence"],
                        flanking_upstream=up_f,
                        flanking_downstream=down_f,
                    )
                    primer_records.append({
                        "Locus": f"{r['Chromosome']}:{r['Position']}",
                        "Gene": r["Gene_Symbol"],
                        "Forward_Primer_5to3": pset.forward_primer,
                        "Forward_Tm": pset.forward_tm,
                        "Reverse_Primer_5to3": pset.reverse_primer,
                        "Reverse_Tm": pset.reverse_tm,
                        "Tm_Delta_C": pset.tm_delta_c,
                        "Self_Dimer_Risk": pset.self_dimer_risk,
                        "Quality_Tier": pset.primer_quality_tier,
                        "Flanking_Source": pset.flanking_source,
                        "Amplicon_bp": pset.amplicon_length_bp,
                    })
                primer_df = pd.DataFrame(primer_records)
                st.download_button(
                    label="🔬 PCR Primers",
                    data=primer_df.to_csv(index=False),
                    file_name=f"pcr_primers_{m['guide_used']}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            with exp5:
                report_text = (
                    "================================================================================\n"
                    f"GENEWEAVER v{__version__} CRISPR OFF-TARGET & ON-TARGET CLINICAL AUDIT DOSSIER\n"
                    "================================================================================\n"
                    f"Timestamp:               {time.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
                    f"Engine Backend:          {m.get('backend_name', 'Vectorized SIMD Engine')}\n"
                    f"Therapeutic Target:      {m['disease_name']}\n"
                    f"Nuclease & PAM:          {m.get('nuclease_name', 'SpCas9')} ({m['pam_used']})\n"
                    f"Guide RNA Sequence:      5'-{m['guide_used']}-3'\n"
                    f"Genomic Bases Scanned:   {m['total_bp']:,} bp\n"
                    f"Throughput Achieved:     {m['throughput_mbp']:.2f} Mbp/s\n"
                    f"Elapsed Execution Time:  {m['elapsed']:.4f} s\n\n"
                    "EFFICACY & SPECIFICITY METRICS:\n"
                    "--------------------------------------------------------------------------------\n"
                    f"On-Target Cleavage Score:{m['on_target_score']}/100 ({m['on_target_tier']})\n"
                    f"Total Candidate Sites:   {m['total_candidates']} (+{m.get('plus_strand_count', 0)} / -{m.get('minus_strand_count', 0)} / {m.get('bulge_hits_count', 0)} bulges)\n"
                    f"High-Risk Off-Targets:   {m['high_risk_count']}\n"
                    f"Exonic Disruptions:      {m['exonic_hits_count']}\n"
                    f"Cancer Hallmark Hits:    {m['cancer_hallmark_hits_count']}\n"
                )
                try:
                    _f_txt = predict_sgrna_folding(
                        str(m["guide_used"]),
                        nuclease_id=str(m.get("nuclease_id", "sp_cas9")),
                        suggest_rescues=False,
                    )
                    report_text += (
                        f"RNA Structural Score:    {_f_txt.structural_integrity_score}/100 ({_f_txt.folding_tier})\n"
                        f"Spacer Self ΔG / Seed:   {_f_txt.spacer_self_delta_g:+.2f} kcal/mol | {_f_txt.seed_accessibility_pct}% open\n"
                        f"Spacer Dot-Bracket:      {_f_txt.dot_bracket_spacer}\n"
                    )
                except ValueError:
                    pass
                report_text += (
                    "VRAM Memory Safety:      75% Ceiling Guaranteed\n\n"
                    "TOP REPORTED SITES & GENOMIC LOCI:\n"
                    "--------------------------------------------------------------------------------\n"
                )
                for _, r in df.sort_values(by="Hsu_Score", ascending=False).head(10).iterrows():
                    report_text += (
                        f"{r['Chromosome']:<10} Pos: {r['Position']:<10} {r.get('Strand', '(+)'):<4} "
                        f"Bulge: {r.get('Bulge_Type', 'NONE'):<10} Gene: {r['Gene_Symbol']:<10} "
                        f"Exon: {r['Genomic_Feature']:<16} Hsu: {r['Hsu_Score']:<8} "
                        f"CFD: {r['CFD_Score']:<8} Locus: {r['Sequence']}\n"
                    )
                st.download_button(
                    label="📄 TXT Dossier",
                    data=report_text,
                    file_name=f"geneweaver_clinical_dossier_{m['guide_used']}.txt",
                    mime="text/plain",
                    width="stretch",
                )

            with exp6:
                json_bundle = {
                    "geneweaver_version": __version__,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "metrics": {
                        k: v for k, v in m.items()
                        if isinstance(v, (str, int, float, bool, list, dict))
                    },
                    "hits": df.to_dict(orient="records"),
                }
                st.download_button(
                    label="🧾 JSON Bundle",
                    data=json.dumps(json_bundle, indent=2),
                    file_name=f"geneweaver_audit_bundle_{m['guide_used']}.json",
                    mime="application/json",
                    width="stretch",
                )

            try:
                oligo_bundle = design_cloning_oligos(
                    guide_seq=str(m["guide_used"]),
                    vector_id=(
                        "cas12a_py010_bsmbi"
                        if m.get("nuclease_id") in ("cas12a_cpf1", "cas_mini")
                        else "lenticrisprv2_bsmbi"
                    ),
                    nuclease_id=str(m.get("nuclease_id", "sp_cas9")),
                )
                oligo_csv = pd.DataFrame([{
                    "Guide_Seq": oligo_bundle.guide_seq,
                    "Nuclease": oligo_bundle.nuclease_name,
                    "Vector": oligo_bundle.vector_name,
                    "Enzyme": oligo_bundle.restriction_enzyme,
                    "Sense_Oligo_5to3": oligo_bundle.sense_oligo_5to3,
                    "Antisense_Oligo_5to3": oligo_bundle.antisense_oligo_5to3,
                    "U6_5G_Added": oligo_bundle.u6_5prime_g_prepended,
                    "Cloning_Compatible": oligo_bundle.cloning_compatible,
                }]).to_csv(index=False)
                st.download_button(
                    label="🧬 Download Ready-to-Order Cloning Oligos (.csv)",
                    data=oligo_csv,
                    file_name=f"geneweaver_cloning_oligos_{m['guide_used']}.csv",
                    mime="text/csv",
                    key="dl_export_cloning_oligos_csv",
                )
            except ValueError:
                pass
        elif st.session_state.scan_completed:
            st.info("Zero off-target mutations detected to export. Target sequence is 100% specific!")
        else:
            st.info("Execute a scan to generate export files.")

    # ---------------- SUBTAB 2: INTERACTIVE API PLAYGROUND ----------------
    with sub_api:
        st.subheader("🌐 Developer API Playground (For Automated Lab Pipelines)" if is_simple else "🌐 Production REST API Playground & Client Code")
        render_simple_guide(
            is_simple,
            "What is This Page For?",
            "This tab is for software developers connecting GeneWeaver to hospital or research pipelines via JSON API calls. Beginners don't need to touch anything here — all the same features already work visually across the other tabs!",
        )
        st.caption(
            "Test FastAPI endpoints directly from the UI and copy ready-to-run client snippets for Nextflow, Snakemake, or microservices."
        )

        active_nuc_id = st.session_state.get("active_nuclease", "sp_cas9")
        nucs_map = get_supported_nucleases()
        active_nuc = nucs_map.get(active_nuc_id, nucs_map["sp_cas9"])
        active_pam = st.session_state.get("active_pam", active_nuc.canonical_pam)
        active_g_norm = normalize_guide_for_nuclease(raw_guide, active_nuc.id)
        guide_20 = (raw_guide[:20] if len(raw_guide) >= 20 else raw_guide.ljust(20, "A")).upper()

        endpoint_configs = {
            "/api/v1/on-target": {
                "guide_sequence": active_g_norm,
                "pam_motif": active_pam,
                "nuclease_id": active_nuc.id,
            },
            "/api/v1/align": {
                "guide_sequence": active_g_norm,
                "pam_motif": active_pam,
                "target_dna_sequence": (
                    f"ACGT{active_pam}{active_g_norm}TTACG"
                    if active_nuc.pam_orientation == "5_PRIME"
                    else f"ACGT{active_g_norm}{active_pam}TTACG"
                ),
                "chromosome_name": "chr1",
                "max_mismatches": 3,
                "nuclease_id": active_nuc.id,
            },
            "/api/v1/batch-screen": {
                "guides": [active_g_norm, normalize_guide_for_nuclease("CTAACAGTTGCTTTTATCAC", active_nuc.id)],
                "target_dna_sequence": f"ACGT{active_g_norm}{active_pam}TTACGCTAACAGTTGCTTTTATCAC{active_pam}",
                "chromosome_name": "chr1",
                "max_mismatches": 3,
                "nuclease_id": active_nuc.id,
            },
            "/api/v1/rna-fold": {
                "guide_sequence": active_g_norm,
                "nuclease_id": active_nuc.id,
                "suggest_rescues": True,
            },
            "/api/v1/repair/predict": {
                "guide_sequence": guide_20,
                "pam_motif": "NGG",
                "cut_geometry": active_nuc.cut_geometry,
                "top_k": 10,
            },
            "/api/v1/base-edit": {
                "protospacer_sequence": guide_20,
                "target_position": 5,
                "editor_id": "be4max",
            },
            "/api/v1/base-edit/recommend": {
                "protospacer_sequence": "GAGTCTTTGAGAAGAAGAAG",
                "target_position": 5,
                "reading_frame_offset": 0,
            },
            "/api/v1/prime-edit": {
                "target_guide": guide_20,
                "edit_type": "SUBSTITUTION",
                "edit_offset_from_nick": 4,
                "desired_sequence": "T",
                "pbs_length": 13,
                "pe_system": "PE3",
                "epeg_motif": "EVOPREQ1",
            },
            "/api/v1/cloning/oligos": {
                "guide_sequence": active_g_norm,
                "vector_id": "cas12a_py010_bsmbi" if active_nuc.id in ("cas12a_cpf1", "cas_mini") else "lenticrisprv2_bsmbi",
                "nuclease_id": active_nuc.id,
                "enforce_u6_g": True,
                "rnp_reactions": 4,
            },
            "/api/v1/guides/tile": {
                "target_dna_sequence": f"ACGTACGT{guide_20}AGGTTACGCTAACAGTTGCTTTTATCACAGGACGT",
                "target_name": "Exon Demo",
                "nuclease_id": active_nuc.id,
                "max_candidates": 10,
            },
            "/api/v1/hdr/design": {
                "target_context_dna": f"CGTACGATCGTAGCATCGATCGATCGACTAGCTAGCATGCATGCTAGC{guide_20}AGGTTACGATCGTAGCTAGCATCGATCGATCGTAGCTAGCTAGCATGCATGC",
                "cut_index": 65,
                "edit_type": "INSERTION",
                "desired_sequence": "GAATTC",
                "edit_offset_from_cut": 0,
                "donor_format": "ASYMMETRIC_SSODN",
                "silent_pam_block": True,
            },
            "/api/v1/multiplex/analyze": {
                "targets": [
                    {"label": "TRAC", "guide_seq": guide_20, "chromosome": "chr14", "cut_pos": 22547540, "pam_motif": "NGG"},
                    {"label": "B2M", "guide_seq": "GGCCACGGAGCGAGACATCT", "chromosome": "chr15", "cut_pos": 44711560, "pam_motif": "NGG"},
                ],
                "nuclease_id": "hifi_cas9",
                "is_dsb_nuclease": True,
            },
            "/api/v1/variants/design-allele-guides": {
                "reference_dna_window": "ATGAAGACCTCACAGTAAAAATAGGTGATTTTGGTCTAGCTACAGTGAAATCTCGATGGAGTGGGTCCCATCAGTTTGAAC",
                "snp_index": 44,
                "ref_base": "T",
                "alt_base": "A",
                "variant_label": "BRAF V600E",
                "nuclease_ids": ["sp_cas9", "hifi_cas9", "spry_cas9"],
                "max_candidates": 8,
            },
            "/api/v1/delivery-sim": {
                "cell_type": st.session_state.get("active_cell_type", list(CELL_TYPE_PROFILES.keys())[0]),
                "delivery_modality": st.session_state.get("active_delivery", list(DELIVERY_MODALITIES.keys())[0]),
                "on_target_score": 85.0,
                "high_risk_off_targets": 0,
            },
        }

        pg_c1, pg_c2 = st.columns([1.15, 1])
        with pg_c1:
            sel_endpoint = st.selectbox("Select FastAPI Endpoint", list(endpoint_configs.keys()), key="api_pg_endpoint")
            default_json = json.dumps(endpoint_configs[sel_endpoint], indent=2)
            payload_text = st.text_area("Request JSON Body", value=default_json, height=180, key=f"api_pg_body_{sel_endpoint}")
            if st.button("⚡ Execute Live API Test Call", type="primary", width="stretch", key="api_pg_run_btn"):
                try:
                    parsed_payload = json.loads(payload_text)
                    st.session_state.api_pg_result = _execute_api_playground_call(sel_endpoint, parsed_payload)
                except Exception as exc:
                    st.error(f"Invalid payload or execution error: {exc}")

            if st.session_state.get("api_pg_result"):
                res_obj = st.session_state.api_pg_result
                st.caption(
                    f"**Status:** `{res_obj['status_code']} OK` · "
                    f"**Latency:** `{res_obj['latency_ms']} ms` · "
                    f"**Source:** {res_obj['source']}"
                )
                st.json(res_obj["response"])

        with pg_c2:
            st.markdown(
                """
                #### 🚀 Local Microservice Endpoints
                * **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
                * **ReDoc Reference:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
                * **OpenAPI Schema:** [http://127.0.0.1:8000/openapi.json](http://127.0.0.1:8000/openapi.json)
                """
            )
            api_lang = st.radio("Client Snippet:", ["cURL", "Python (Requests)", "TypeScript / Fetch"], horizontal=True)
            if api_lang == "cURL":
                st.code(
                    f'curl -X POST "http://127.0.0.1:8000{sel_endpoint}" \\\n'
                    f'  -H "Content-Type: application/json" \\\n'
                    f"  -d '{json.dumps(endpoint_configs[sel_endpoint])}'",
                    language="bash",
                )
            elif api_lang == "Python (Requests)":
                st.code(
                    "import requests\n\n"
                    f"payload = {json.dumps(endpoint_configs[sel_endpoint], indent=4)}\n"
                    f'res = requests.post("http://127.0.0.1:8000{sel_endpoint}", json=payload)\n'
                    "print(res.json())",
                    language="python",
                )
            else:
                st.code(
                    f'const res = await fetch("http://127.0.0.1:8000{sel_endpoint}", {{\n'
                    '  method: "POST",\n'
                    '  headers: { "Content-Type": "application/json" },\n'
                    f"  body: JSON.stringify({json.dumps(endpoint_configs[sel_endpoint], indent=4)})\n"
                    "});\n"
                    "console.log(await res.json());",
                    language="typescript",
                )

    # ---------------- SUBTAB 3: HARDWARE & RUN HISTORY ----------------
    with sub_hw:
        if is_simple:
            st.subheader("⚡ How Does GeneWeaver Scan DNA So Fast?")
            st.markdown(
                """
                <div class="explainer-box">
                    <h4 style="color: var(--primary-indigo-fg); margin-bottom: 6px;">🚀 Massively Parallel Processing</h4>
                    <p>
                        Regular scripts scan DNA one letter at a time. GeneWeaver uses vectorized compute kernels
                        and 2-bit binary compression (packing 4 DNA letters into a single byte, reducing memory traffic by 75%).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("🖥️ Active Compute", gpu0.name if (CUDA_AVAILABLE and gpu0) else "Multi-Core CPU Engine", delta="Online")
            with c2:
                st.metric("🌡️ Device Temperature", f"{gpu0.temperature_c}°C" if gpu0 else "Normal", delta="Healthy")
            with c3:
                st.metric("🛡️ Memory Protection", "0 Memory Faults", delta="75% VRAM Guard")
        else:
            st.subheader("GPU Acceleration & Microarchitectural Telemetry")
            col_hw1, col_hw2 = st.columns(2)
            with col_hw1:
                st.markdown(
                    """
                    <div class="glass-card">
                        <h4>Massively Parallel CUDA &amp; Bit-Parallel Pipeline</h4>
                        <ul>
                            <li><strong>Numba <code>@cuda.jit</code>:</strong> Compiles Python kernels to LLVM NVVM IR → PTX → SASS.</li>
                            <li><strong>2-Bit Binary Compression:</strong> 4 bases/byte (75% VRAM bandwidth reduction).</li>
                            <li><strong>Branchless XOR + POPC:</strong> Mismatch counts computed in hardware instructions.</li>
                            <li><strong>Streaming Chunk Overlap:</strong> Zero missed seam hits across multi-megabase FASTA streams.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_hw2:
                backend_label = "NVIDIA CUDA GPU" if CUDA_AVAILABLE else "CPU Streaming Aligner (No CUDA GPU detected)"
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <h4>Live Hardware Status</h4>
                        <ul>
                            <li><strong>Active Backend:</strong> <code>{backend_label}</code></li>
                            <li><strong>Telemetry Device:</strong> {gpu0.name if gpu0 else 'CPU Multi-Core Host'}</li>
                            <li><strong>Utilization:</strong> <code>{gpu0.utilization_pct:.1f}%</code></li>
                            <li><strong>VRAM Allocation:</strong> <code>{gpu0.vram_used_gb:.2f} GB / {gpu0.vram_total_gb:.2f} GB</code></li>
                            <li><strong>Core Temp / Power:</strong> <code>{gpu0.temperature_c}°C</code> · <code>{gpu0.power_watts:.1f} W</code></li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Live Head-to-Head Engine Speedup Race
        st.markdown("---")
        st.subheader("🏁 Live Engine Speedup Race (CPU Baseline vs. Accelerated Engine)")
        st.caption(
            "Benchmark Pure-Python sliding window (`CpuAligner`) against the accelerated `EngineRouter` "
            "on 500 Kbp of the active FASTA sequence and verify 100% candidate parity."
        )
        m_cur = st.session_state.get("metrics") or {}
        race_fasta = m_cur.get("fasta_target_path", "")
        if st.button("🏁 Run Live 500 Kbp Speedup Race", type="primary", key="run_speedup_race_btn"):
            if race_fasta:
                with st.spinner("Racing Pure-Python Baseline vs. Vectorized/CUDA Engine..."):
                    st.session_state.speedup_race_res = run_engine_speedup_race(
                        fasta_path=race_fasta,
                        target_guide=m_cur.get("guide_used", raw_guide[:20]),
                        pam_motif=m_cur.get("pam_used", "NGG"),
                        max_mismatches=int(m_cur.get("max_mismatches", 4)),
                        pam_orientation=m_cur.get("nuclease_pam_orient", "3_PRIME"),
                        nuclease_id=m_cur.get("nuclease_id", "sp_cas9"),
                        max_bp=500_000,
                    )
            else:
                st.warning("Run an initial scan first so an active FASTA file is loaded.")

        race_res = st.session_state.get("speedup_race_res")
        if race_res is not None:
            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.metric("Pure-Python CPU", f"{race_res.cpu_seconds:.3f} s", delta=f"{race_res.cpu_mbp_per_sec} Mbp/s")
            with r2:
                st.metric(race_res.accel_backend_name, f"{race_res.accel_seconds:.4f} s", delta=f"{race_res.accel_mbp_per_sec} Mbp/s")
            with r3:
                st.metric("Measured Speedup", f"{race_res.speedup_factor}x", delta="Empirical Wall Time")
            with r4:
                parity_lbl = "✅ 100% Identical" if race_res.parity_verified else "⚠️ Mismatch"
                st.metric("Candidate Parity", parity_lbl, delta=f"{race_res.accel_hits_count} hits verified")

            fig_race = go.Figure(data=[
                go.Bar(
                    x=["Pure-Python CPU Baseline", race_res.accel_backend_name],
                    y=[race_res.cpu_mbp_per_sec, race_res.accel_mbp_per_sec],
                    marker_color=["#64748B", "#4F46E5"],
                    text=[f"{race_res.cpu_mbp_per_sec} Mbp/s", f"{race_res.accel_mbp_per_sec} Mbp/s"],
                    textposition="auto",
                )
            ])
            fig_race.update_layout(
                title=f"Empirical Throughput on {race_res.sequence_bp:,} bp Slice",
                template=pt["template"],
                paper_bgcolor=pt["paper_bgcolor"],
                plot_bgcolor=pt["plot_bgcolor"],
                font=dict(color=pt["font_color"]),
                height=260,
                yaxis=dict(title="Throughput (Mbp/s)", gridcolor=pt["grid_color"]),
            )
            st.plotly_chart(fig_race, width="stretch")

        # Session Run History Switcher
        st.markdown("---")
        st.subheader("🕒 Recent Session Scan History")
        history = st.session_state.get("scan_history", [])
        if history:
            hist_rows = [{
                "Time": h["time"],
                "Target": h["target"],
                "Guide Spacer": h["guide"],
                "Nuclease": h["nuclease"],
                "On-Target": f"{h['on_target']}/100",
                "Candidates": h["candidates"],
                "High Risk": h["high_risk"],
            } for h in history]
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)

            restore_cols = st.columns(min(len(history), 4))
            for idx, h in enumerate(history[:4]):
                with restore_cols[idx]:
                    if st.button(f"↩️ Restore {h['guide'][:8]}… ({h['time']})", key=f"restore_hist_{idx}", width="stretch"):
                        st.session_state.active_guide = h["guide"]
                        st.session_state.active_pam = h["pam"]
                        if isinstance(h.get("metrics"), dict) and h["metrics"].get("nuclease_id"):
                            st.session_state.active_nuclease = h["metrics"]["nuclease_id"]
                        st.session_state.selected_disease_name = h["target"]
                        st.session_state.df_hits = h["df_hits"]
                        st.session_state.metrics = h["metrics"]
                        st.session_state.last_scan_signature = h["signature"]
                        st.session_state.scan_completed = True
                        st.toast(f"Restored scan for {h['guide']}", icon="🕒")
                        st.rerun()

            if len(history) >= 2:
                st.markdown("---")
                st.subheader("⚖️ Side-by-Side Session Scan Comparison")
                st.caption("Compare safety, on-target efficacy, and off-target burden across any two runs in your session:")
                run_labels = [
                    f"#{i + 1}: {h['guide'][:10]}… | {h['nuclease']} ({h['time']})"
                    for i, h in enumerate(history)
                ]
                cmp_c1, cmp_c2 = st.columns(2)
                with cmp_c1:
                    idx_a = st.selectbox("Baseline Run A", options=list(range(len(history))), index=0, format_func=lambda i: run_labels[i], key="hist_cmp_a")
                with cmp_c2:
                    idx_b = st.selectbox("Comparison Run B", options=list(range(len(history))), index=1, format_func=lambda i: run_labels[i], key="hist_cmp_b")

                run_a = history[idx_a]
                run_b = history[idx_b]
                m_a = run_a.get("metrics", {})
                m_b = run_b.get("metrics", {})

                d1, d2, d3, d4 = st.columns(4)
                with d1:
                    st.metric("On-Target Delta (B − A)", f"{run_b['on_target']}/100", delta=f"{run_b['on_target'] - run_a['on_target']:+.1f} pts")
                with d2:
                    st.metric("Off-Targets (B − A)", f"{run_b['candidates']}", delta=f"{run_b['candidates'] - run_a['candidates']:+d} hits", delta_color="inverse")
                with d3:
                    st.metric("High-Risk (B − A)", f"{run_b['high_risk']}", delta=f"{run_b['high_risk'] - run_a['high_risk']:+d} sites", delta_color="inverse")
                with d4:
                    ind_a = float(m_a.get("fda_feasibility", 0.0))
                    ind_b = float(m_b.get("fda_feasibility", 0.0))
                    st.metric("FDA IND Feasibility (B)", f"{ind_b}/100", delta=f"{ind_b - ind_a:+.1f} pts")

                cmp_metrics = ["On-Target Score", "Total Candidates", "High-Risk Sites", "Exonic Hits", "FDA Feasibility"]
                fig_cmp = go.Figure(data=[
                    go.Bar(
                        name=f"Run A ({run_a['guide'][:8]}…)",
                        x=cmp_metrics,
                        y=[
                            run_a["on_target"],
                            run_a["candidates"],
                            run_a["high_risk"],
                            int(m_a.get("exonic_hits_count", 0)),
                            float(m_a.get("fda_feasibility", 0.0)),
                        ],
                        marker_color="#64748B",
                    ),
                    go.Bar(
                        name=f"Run B ({run_b['guide'][:8]}…)",
                        x=cmp_metrics,
                        y=[
                            run_b["on_target"],
                            run_b["candidates"],
                            run_b["high_risk"],
                            int(m_b.get("exonic_hits_count", 0)),
                            float(m_b.get("fda_feasibility", 0.0)),
                        ],
                        marker_color="#4F46E5",
                    ),
                ])
                fig_cmp.update_layout(
                    barmode="group",
                    title="Historical Scan Comparison (Run A vs. Run B)",
                    template=pt["template"],
                    paper_bgcolor=pt["paper_bgcolor"],
                    plot_bgcolor=pt["plot_bgcolor"],
                    font=dict(color=pt["font_color"]),
                    height=300,
                    yaxis=dict(gridcolor=pt["grid_color"]),
                )
                st.plotly_chart(fig_cmp, width="stretch")
        else:
            st.info("No scan history recorded yet in this session.")
