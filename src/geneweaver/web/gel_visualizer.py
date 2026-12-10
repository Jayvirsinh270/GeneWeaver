"""
Virtual Agarose Gel Electrophoresis Plotly Visualizer.
Renders publication-grade UV transilluminator agarose gels with fluorescing ethidium bromide / GelGreen
DNA bands, molecular weight ladders, and lane labels.
"""

from typing import List
import plotly.graph_objects as go
from geneweaver.biology.dual_guide import VirtualGelLane


def build_virtual_gel_plot(
    lanes: List[VirtualGelLane],
    height: int = 480,
    theme: str = "dark",
) -> go.Figure:
    """
    Renders an interactive 2D agarose gel electrophoresis visualization.
    Y-axis represents relative mobility (Rf from 0.0 at top well to 1.0 at dye front).
    X-axis represents gel sample lanes.
    Keeps the UV gel chamber authentically dark while adapting outer frame & labels to theme.
    """
    is_light = (theme == "light")
    paper_bg = "rgba(255, 255, 255, 0.96)" if is_light else "#0A0E17"
    title_color = "#3730A3" if is_light else "#00F0FF"
    lane_label_color = "#0F172A" if is_light else "#F0F6FC"

    fig = go.Figure()
    lane_labels = [lane.sample_label for lane in lanes]

    for lane in lanes:
        x = lane.lane_number
        fig.add_shape(
            type="rect",
            x0=x - 0.25, x1=x + 0.25,
            y0=0.01, y1=0.04,
            fillcolor="#1F2937",
            line=dict(color="#4B5563", width=1),
        )

        for band in lane.bands:
            y = band.relative_migration_rf
            opac = max(0.25, min(1.0, band.intensity_pct / 100.0))

            # Subtle UV fluorophore halo behind intense sample bands
            if band.intensity_pct >= 25.0:
                fig.add_shape(
                    type="line",
                    x0=x - 0.30, x1=x + 0.30,
                    y0=y, y1=y,
                    line=dict(color=band.band_color, width=9 if band.intensity_pct > 75 else 6),
                    opacity=opac * 0.22,
                )

            fig.add_shape(
                type="line",
                x0=x - 0.28, x1=x + 0.28,
                y0=y, y1=y,
                line=dict(
                    color=band.band_color,
                    width=4 if band.intensity_pct > 75 else 2.5,
                ),
                opacity=opac,
            )

            # Quantitative densitometry label beside sample lanes (skip lane 1 molecular ladder)
            if lane.lane_number > 1 and band.intensity_pct >= 12.0:
                fig.add_annotation(
                    x=x + 0.31,
                    y=y,
                    text=f"{band.size_bp:,}bp ({band.intensity_pct:.0f}%)",
                    showarrow=False,
                    xanchor="left",
                    font=dict(size=9.5, color=band.band_color, family="JetBrains Mono, monospace"),
                )

            fig.add_trace(go.Scatter(
                x=[x],
                y=[y],
                mode="markers",
                marker=dict(
                    size=10,
                    color=band.band_color,
                    opacity=0.01,
                ),
                name=band.name,
                hovertemplate=(
                    f"<b>{band.name}</b><br>"
                    f"Size: {band.size_bp:,} bp<br>"
                    f"Relative Mobility (Rf): {y:.2f}<br>"
                    f"Signal Intensity: {band.intensity_pct:.1f}%<extra></extra>"
                ),
                showlegend=False,
            ))

    if len(lanes) > 0 and len(lanes[0].bands) > 0:
        ladder_lane = lanes[0]
        for band in ladder_lane.bands:
            if band.size_bp in [10000, 6000, 3000, 1500, 1000, 500, 250]:
                fig.add_annotation(
                    x=0.55,
                    y=band.relative_migration_rf,
                    text=f"{band.size_bp} bp",
                    showarrow=False,
                    font=dict(size=10, color="#94A3B8", family="JetBrains Mono, monospace"),
                    xanchor="right",
                )

    num_lanes = len(lanes)
    fig.update_layout(
        title=dict(
            text="🧪 Virtual Agarose Gel Electrophoresis (UV Transilluminator View)",
            font=dict(size=14, color=title_color, family="Plus Jakarta Sans, sans-serif"),
            x=0.02, y=0.98,
        ),
        xaxis=dict(
            tickmode="array",
            tickvals=list(range(1, num_lanes + 1)),
            ticktext=lane_labels,
            tickfont=dict(color=lane_label_color, size=11, family="Plus Jakarta Sans, sans-serif"),
            range=[0.2, num_lanes + 0.6],
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            autorange="reversed",
            range=[0.0, 1.0],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
        ),
        paper_bgcolor=paper_bg,
        plot_bgcolor="#070B12",
        height=height,
        margin=dict(l=60, r=30, t=44, b=42),
        hovermode="closest",
    )

    return fig
