"""
Interactive 3D Macromolecular Cas9 Ribonucleoprotein Structure Viewer.
Renders real-time atomic WebGL models of the SpCas9-sgRNA-DNA complex (PDB: 4UN3)
highlighting nucleotide mismatches, catalytic pockets (HNH/RuvC), and the PAM binding loop.
"""

import html
from typing import Dict, List, Optional


NUCLEASE_PDB_MODELS: Dict[str, Dict[str, object]] = {
    "sp_cas9": {
        "pdb_id": "4UN3",
        "complex_title": "SpCas9:sgRNA:DNA Ribonucleoprotein",
        "resolution": "2.5 &Aring;",
        "catalytic_resi": [10, 762, 840, 863, 983, 986],
        "pam_resi": [1333, 1335],
        "pam_label": "C-terminal PAM Recognition Loop (R1333/R1335)",
        "catalytic_label": "Cas9 HNH/RuvC Endonuclease Cleavage Pocket",
    },
    "sa_cas9": {
        "pdb_id": "5CZZ",
        "complex_title": "SaCas9:sgRNA:DNA Compact AAV Complex",
        "resolution": "2.6 &Aring;",
        "catalytic_resi": [10, 557, 580, 709],
        "pam_resi": [985, 1015],
        "pam_label": "SaCas9 WED/PI PAM-Interacting Domain (N985/R1015)",
        "catalytic_label": "SaCas9 HNH/RuvC Cleavage Pocket",
    },
    "cas12a_cpf1": {
        "pdb_id": "5B43",
        "complex_title": "Cas12a (Cpf1):crRNA:DNA Complex",
        "resolution": "2.8 &Aring;",
        "catalytic_resi": [908, 993, 1263],
        "pam_resi": [542, 607],
        "pam_label": "Cas12a 5'-TTTV PAM Wedge Pocket (K548/K607)",
        "catalytic_label": "Cas12a RuvC Staggered Cleavage Domain",
    },
}


def generate_3dmol_html(
    target_guide: str = "GAGTCCGAGCAGAAGAAGAA",
    locus_seq: str = "GAGTCCGAGCAGAAGAAGAA",
    mismatch_positions: Optional[List[int]] = None,
    height: int = 520,
    theme: str = "dark",
    nuclease_id: str = "sp_cas9",
    nuclease_name: Optional[str] = None,
) -> str:
    """
    Generates embedded HTML/JavaScript using 3Dmol.js WebGL engine.
    Selects the nuclease-family crystal structure (SpCas9 PDB:4UN3, SaCas9 PDB:5CZZ,
    or Cas12a PDB:5B43) and highlights physical mismatch clashes.
    Explicitly adapts canvas, HUD, and controls to 'light' or 'dark' theme.
    """
    mismatches = mismatch_positions if mismatch_positions is not None else []
    mismatch_json = str(mismatches)
    is_light = (theme == "light")
    model_key = "sa_cas9" if nuclease_id == "sa_cas9" else ("cas12a_cpf1" if nuclease_id in ("cas12a_cpf1", "cas_mini") else "sp_cas9")
    pdb_meta = NUCLEASE_PDB_MODELS[model_key]
    pdb_id = str(pdb_meta["pdb_id"])
    complex_title = html.escape(nuclease_name) if nuclease_name else str(pdb_meta["complex_title"])
    resolution_lbl = str(pdb_meta["resolution"])
    catalytic_resi = str(pdb_meta["catalytic_resi"])
    pam_resi = str(pdb_meta["pam_resi"])
    pam_label = str(pdb_meta["pam_label"])
    catalytic_label = str(pdb_meta["catalytic_label"])
    mm_count = len(mismatches)
    mm_badge_bg = "rgba(16, 185, 129, 0.16)" if mm_count == 0 else "rgba(225, 29, 72, 0.16)"
    mm_badge_fg = "#059669" if (mm_count == 0 and is_light) else ("#34D399" if mm_count == 0 else ("#BE123C" if is_light else "#FDA4AF"))
    mm_badge_txt = "0 Mismatches &middot; Exact Target" if mm_count == 0 else f"{mm_count} Mismatch(es) &middot; Steric Clash"

    if is_light:
        scheme = "light"
        body_bg = "#F8FAFC"
        canvas_bg = "#F8FAFC"
        canvas_grad = "radial-gradient(circle at 50% 50%, #FFFFFF 0%, #EEF2F7 100%)"
        border_col = "#CBD5E1"
        hud_bg = "rgba(255, 255, 255, 0.92)"
        hud_title = "#4F46E5"
        text_primary = "#0F172A"
        text_secondary = "#334155"
        text_muted = "#64748B"
        btn_bg = "#FFFFFF"
        btn_fg = "#0F172A"
        btn_hover_bg = "#EEF2FF"
        btn_hover_border = "#4F46E5"
        btn_hover_fg = "#3730A3"
    else:
        scheme = "dark"
        body_bg = "#0A0E17"
        canvas_bg = "#0A0E17"
        canvas_grad = "radial-gradient(circle at 50% 50%, #161B22 0%, #0A0E17 100%)"
        border_col = "#30363D"
        hud_bg = "rgba(13, 17, 23, 0.88)"
        hud_title = "#00F0FF"
        text_primary = "#F0F6FC"
        text_secondary = "#C9D1D9"
        text_muted = "#8B949E"
        btn_bg = "#21262D"
        btn_fg = "#F0F6FC"
        btn_hover_bg = "#30363D"
        btn_hover_border = "#00F0FF"
        btn_hover_fg = "#00F0FF"

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="color-scheme" content="{scheme}">
        <title>GeneWeaver 3D Cas9 Structure Viewer</title>
        <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
        <style>
            :root {{
                color-scheme: {scheme};
            }}
            body {{
                margin: 0;
                padding: 0;
                background-color: {body_bg};
                color: {text_primary};
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                overflow: hidden;
            }}
            #container-3dmol {{
                width: 100%;
                height: {height}px;
                position: relative;
                background: {canvas_grad};
                border-radius: 14px;
                border: 1px solid {border_col};
                box-sizing: border-box;
            }}
            .viewer-hud {{
                position: absolute;
                top: 12px;
                left: 14px;
                z-index: 100;
                background: {hud_bg};
                backdrop-filter: blur(10px);
                border: 1px solid {border_col};
                border-radius: 12px;
                padding: 11px 14px;
                font-size: 0.82rem;
                max-width: 325px;
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
            }}
            .hud-title {{
                color: {hud_title};
                font-weight: 700;
                margin-bottom: 3px;
                font-size: 0.9rem;
            }}
            .hud-sub {{
                color: {text_muted};
                font-size: 0.75rem;
            }}
            .hud-legend {{
                display: flex;
                flex-direction: column;
                gap: 4px;
                margin-top: 7px;
            }}
            .legend-item {{
                display: flex;
                align-items: center;
                gap: 7px;
                font-size: 0.78rem;
                color: {text_secondary};
            }}
            .legend-dot {{
                width: 10px;
                height: 10px;
                border-radius: 50%;
                display: inline-block;
                flex-shrink: 0;
            }}
            .viewer-controls {{
                position: absolute;
                bottom: 12px;
                right: 14px;
                z-index: 100;
                display: flex;
                gap: 6px;
                flex-wrap: wrap;
            }}
            .control-btn {{
                background: {btn_bg};
                color: {btn_fg};
                border: 1px solid {border_col};
                border-radius: 8px;
                padding: 6px 12px;
                min-block-size: 32px;
                font-size: 0.78rem;
                cursor: pointer;
                transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease, transform 120ms ease;
                font-weight: 600;
            }}
            .control-btn:hover {{
                background: {btn_hover_bg};
                border-color: {btn_hover_border};
                color: {btn_hover_fg};
            }}
            .control-btn:active {{
                transform: scale(0.97);
            }}
            .control-btn:focus-visible {{
                outline: 2px solid {btn_hover_border};
                outline-offset: 2px;
            }}
            .status-indicator {{
                position: absolute;
                bottom: 14px;
                left: 14px;
                z-index: 100;
                font-size: 0.75rem;
                color: {text_muted};
                background: {hud_bg};
                border: 1px solid {border_col};
                border-radius: 8px;
                padding: 4px 9px;
                font-family: monospace;
            }}
        </style>
    </head>
    <body>
        <div id="container-3dmol">
            <div class="viewer-hud">
                <div class="hud-title">🧬 {complex_title}</div>
                <div class="hud-sub">Atomic Resolution Model &middot; PDB: {pdb_id} ({resolution_lbl}) &middot; {len(target_guide)}-nt Guide</div>
                <div style="margin-top:6px; display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700; background:{mm_badge_bg}; color:{mm_badge_fg};">
                    {mm_badge_txt}
                </div>
                <div class="hud-legend">
                    <div class="legend-item"><span class="legend-dot" style="background:#2563EB;"></span> <strong>Cas9 Protein:</strong> Ribbon Backbone</div>
                    <div class="legend-item"><span class="legend-dot" style="background:#06B6D4;"></span> <strong>sgRNA Guide:</strong> Cyan Guide Strand</div>
                    <div class="legend-item"><span class="legend-dot" style="background:#10B981;"></span> <strong>Target DNA:</strong> Emerald Double Helix</div>
                    <div class="legend-item"><span class="legend-dot" style="background:#E11D48;"></span> <strong>Steric Mismatch:</strong> Red Atom Spheres</div>
                    <div class="legend-item"><span class="legend-dot" style="background:#D97706;"></span> <strong>Catalytic Centers:</strong> HNH &amp; RuvC Sites</div>
                </div>
            </div>

            <div class="viewer-controls">
                <button type="button" class="control-btn" onclick="zoomCatalyticPocket()">🎯 Catalytic Pocket</button>
                <button type="button" class="control-btn" onclick="zoomPAMInteractions()">🔒 PAM Region</button>
                <button type="button" class="control-btn" onclick="toggleSurface()">🌐 Surface Mesh</button>
                <button type="button" class="control-btn" onclick="resetCamera()">🔄 Reset View</button>
            </div>

            <div class="status-indicator" id="status-text" role="status" aria-live="polite">
                Initializing WebGL Atomic Canvas...
            </div>
        </div>

        <script>
            let viewer = null;
            let surfaceMesh = null;
            let showSurface = false;
            const mismatchPositions = {mismatch_json};

            document.addEventListener("DOMContentLoaded", function() {{
                let element = document.getElementById("container-3dmol");
                let config = {{ backgroundColor: "{canvas_bg}" }};
                viewer = $3Dmol.createViewer(element, config);

                document.getElementById("status-text").innerText = "Streaming PDB:{pdb_id} atomic coordinates from RCSB...";

                $3Dmol.download("pdb:{pdb_id}", viewer, {{ multirec: true }}, function() {{
                    document.getElementById("status-text").innerText = "Rendering atomic ribbons & nucleic acid duplex...";

                    viewer.setStyle({{ chain: 'A' }}, {{
                        cartoon: {{
                            color: '#2563EB',
                            opacity: 0.82
                        }}
                    }});

                    viewer.setStyle({{ chain: 'B' }}, {{
                        cartoon: {{
                            color: '#06B6D4',
                            thickness: 0.6
                        }},
                        stick: {{
                            color: '#06B6D4',
                            radius: 0.15
                        }}
                    }});

                    viewer.setStyle({{ chain: 'C' }}, {{
                        cartoon: {{
                            color: '#10B981',
                            thickness: 0.7
                        }},
                        stick: {{
                            color: '#10B981',
                            radius: 0.2
                        }}
                    }});

                    viewer.setStyle({{ chain: 'D' }}, {{
                        cartoon: {{
                            color: '#7C3AED',
                            thickness: 0.6
                        }},
                        stick: {{
                            color: '#7C3AED',
                            radius: 0.15
                        }}
                    }});

                    viewer.addStyle(
                        {{ chain: 'A', resi: {catalytic_resi} }},
                        {{
                            stick: {{ color: '#F59E0B', radius: 0.35 }},
                            sphere: {{ color: '#F59E0B', radius: 0.65 }}
                        }}
                    );

                    if (mismatchPositions.length > 0) {{
                        let resiList = mismatchPositions.map(pos => pos + 10);
                        viewer.addStyle(
                            {{ chain: 'C', resi: resiList }},
                            {{
                                sphere: {{ color: '#E11D48', radius: 1.2, opacity: 0.95 }},
                                stick: {{ color: '#E11D48', radius: 0.5 }}
                            }}
                        );
                        viewer.addLabel("STERIC CLASH", {{
                            fontSize: 11,
                            fontColor: '#FFFFFF',
                            backgroundColor: '#E11D48',
                            backgroundOpacity: 0.92
                        }}, {{ chain: 'C', resi: resiList[0] }});
                    }}

                    viewer.zoomTo();
                    viewer.rotate(35, "y");
                    viewer.render();
                    document.getElementById("status-text").innerText = "WebGL Active • Drag to rotate • Scroll to zoom";
                }});
            }});

            function toggleSurface() {{
                if (!viewer) return;
                showSurface = !showSurface;
                if (showSurface) {{
                    surfaceMesh = viewer.addSurface($3Dmol.SurfaceType.VDW, {{
                        opacity: 0.32,
                        color: '#3B82F6'
                    }}, {{ chain: 'A' }});
                }} else if (surfaceMesh) {{
                    viewer.removeSurface(surfaceMesh);
                    surfaceMesh = null;
                }}
                viewer.render();
            }}

            function zoomCatalyticPocket() {{
                if (!viewer) return;
                viewer.zoomTo({{ chain: 'A', resi: {catalytic_resi} }}, 800);
                document.getElementById("status-text").innerText = "Zoomed to {catalytic_label}";
            }}

            function zoomPAMInteractions() {{
                if (!viewer) return;
                viewer.zoomTo({{ chain: 'A', resi: {pam_resi} }}, 800);
                document.getElementById("status-text").innerText = "Zoomed to {pam_label}";
            }}

            function resetCamera() {{
                if (!viewer) return;
                viewer.zoomTo(null, 600);
                viewer.render();
                document.getElementById("status-text").innerText = "Camera reset to macroscopic complex view";
            }}
        </script>
    </body>
    </html>
    """
    return html_content
