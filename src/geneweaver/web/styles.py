"""
GeneWeaver Web Portal Design System & Theme Engine.
Centralizes Light ("Clinical Daylight Studio") and Dark ("Obsidian Bio-Slate")
CSS design tokens, accessible focus rings, glassmorphic surfaces, and Plotly theme helpers.
"""

from typing import Dict, List, Optional
import html
import streamlit as st


def get_plotly_theme(is_light: bool) -> Dict[str, str]:
    """Returns harmonious Plotly layout tokens matching the active Light or Dark theme."""
    if is_light:
        return {
            "template": "plotly_white",
            "paper_bgcolor": "rgba(255, 255, 255, 0.96)",
            "plot_bgcolor": "#F8FAFC",
            "font_color": "#0F172A",
            "muted_color": "#475569",
            "grid_color": "rgba(148, 163, 184, 0.25)",
            "annotation_bg": "rgba(255, 255, 255, 0.9)",
        }
    return {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(15, 23, 42, 0.72)",
        "plot_bgcolor": "rgba(15, 23, 42, 0.45)",
        "font_color": "#F8FAFC",
        "muted_color": "#94A3B8",
        "grid_color": "rgba(148, 163, 184, 0.16)",
        "annotation_bg": "rgba(15, 23, 42, 0.88)",
    }


def inject_theme_css(is_light: bool) -> None:
    """Injects the full GeneWeaver CSS design system adapted to Light or Dark mode."""
    if is_light:
        theme_tokens = """
        :root {
            color-scheme: light;
            --bg-canvas: #F1F5F9;
            --bg-gradient: radial-gradient(circle at 8% 6%, rgba(79, 70, 229, 0.06) 0%, transparent 38%),
                           radial-gradient(circle at 92% 10%, rgba(13, 148, 136, 0.05) 0%, transparent 34%),
                           #F1F5F9;
            --header-bg: rgba(248, 250, 252, 0.88);
            --surface-glass: rgba(255, 255, 255, 0.92);
            --surface-glass-hover: #FFFFFF;
            --surface-card: #FFFFFF;
            --surface-subtle: #F8FAFC;
            --surface-elevated: #EEF2FF;
            --surface-border: rgba(203, 213, 225, 0.85);
            --surface-border-strong: #94A3B8;
            --surface-border-highlight: rgba(255, 255, 255, 1);

            --primary-indigo: #4F46E5;
            --primary-indigo-hover: #4338CA;
            --primary-indigo-soft: rgba(79, 70, 229, 0.10);
            --primary-indigo-fg: #3730A3;

            --accent-teal: #0D9488;
            --accent-mint: #059669;
            --accent-rose: #E11D48;
            --accent-amber: #B45309;
            --accent-cyan: #0369A1;

            --text-primary: #0F172A;
            --text-secondary: #334155;
            --text-muted: #64748B;

            --tab-list-bg: #E2E8F0;
            --tab-inactive-color: #475569;
            --tab-active-bg: #FFFFFF;
            --tab-active-border: rgba(148, 163, 184, 0.55);
            --tab-active-color: #0F172A;
            --tab-active-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);

            --input-bg: #FFFFFF;
            --input-border: #CBD5E1;
            --input-color: #0F172A;
            --sidebar-bg: #F8FAFC;
            --sidebar-border: #E2E8F0;
            --metric-bg: #FFFFFF;
            --metric-val-color: #0F172A;

            --chip-bg: #F8FAFC;
            --chip-border: #CBD5E1;
            --code-chip-bg: #EEF2FF;
            --code-chip-fg: #3730A3;
            --brand-header-bg: linear-gradient(135deg, rgba(255, 255, 255, 0.98) 0%, rgba(241, 245, 249, 0.94) 100%);
            --hero-highlight-bg: linear-gradient(135deg, rgba(79, 70, 229, 0.06) 0%, rgba(13, 148, 136, 0.06) 100%);

            --alert-danger-bg: rgba(225, 29, 72, 0.08);
            --alert-danger-border: rgba(225, 29, 72, 0.45);
            --alert-danger-title: #BE123C;
            --alert-success-bg: rgba(5, 150, 105, 0.08);
            --alert-success-border: rgba(5, 150, 105, 0.45);
            --alert-success-title: #047857;
            --alert-warn-bg: rgba(217, 119, 6, 0.09);
            --alert-warn-border: rgba(217, 119, 6, 0.45);
            --alert-warn-title: #B45309;
            --alert-info-bg: rgba(79, 70, 229, 0.07);
            --alert-info-border: rgba(79, 70, 229, 0.35);
            --alert-info-title: #3730A3;

            --tile-match-bg: rgba(13, 148, 136, 0.12);
            --tile-match-fg: #0F766E;
            --tile-match-border: rgba(13, 148, 136, 0.4);
            --tile-mismatch-bg: rgba(225, 29, 72, 0.12);
            --tile-mismatch-fg: #BE123C;
            --tile-mismatch-border: rgba(225, 29, 72, 0.45);
            --tile-pam-bg: rgba(79, 70, 229, 0.12);
            --tile-pam-fg: #3730A3;
            --tile-pam-border: rgba(79, 70, 229, 0.4);
            --tile-neutral-bg: #F8FAFC;
            --tile-neutral-fg: #334155;
            --tile-neutral-border: #CBD5E1;
            --tile-seed-bg: #EEF2FF;
            --tile-seed-fg: #3730A3;
            --tile-seed-border: rgba(79, 70, 229, 0.35);

            --scrollbar-track: #E2E8F0;
            --scrollbar-thumb: #94A3B8;
            --shadow-card: 0 4px 20px -4px rgba(15, 23, 42, 0.07);
        }
        """
    else:
        theme_tokens = """
        :root {
            color-scheme: dark;
            --bg-canvas: #0B111E;
            --bg-gradient: radial-gradient(circle at 10% 8%, rgba(99, 102, 241, 0.10) 0%, transparent 40%),
                           radial-gradient(circle at 90% 12%, rgba(20, 184, 166, 0.07) 0%, transparent 35%),
                           radial-gradient(circle at 50% 50%, rgba(30, 41, 59, 0.35) 0%, rgba(15, 23, 42, 0.96) 55%, #0B111E 100%);
            --header-bg: rgba(11, 17, 30, 0.88);
            --surface-glass: rgba(30, 41, 59, 0.68);
            --surface-glass-hover: rgba(30, 41, 59, 0.88);
            --surface-card: rgba(15, 23, 42, 0.82);
            --surface-subtle: rgba(15, 23, 42, 0.62);
            --surface-elevated: rgba(99, 102, 241, 0.16);
            --surface-border: rgba(148, 163, 184, 0.18);
            --surface-border-strong: rgba(148, 163, 184, 0.38);
            --surface-border-highlight: rgba(255, 255, 255, 0.12);

            --primary-indigo: #6366F1;
            --primary-indigo-hover: #818CF8;
            --primary-indigo-soft: rgba(99, 102, 241, 0.18);
            --primary-indigo-fg: #C7D2FE;

            --accent-teal: #2DD4BF;
            --accent-mint: #34D399;
            --accent-rose: #FB7185;
            --accent-amber: #FBBF24;
            --accent-cyan: #38BDF8;

            --text-primary: #F8FAFC;
            --text-secondary: #CBD5E1;
            --text-muted: #94A3B8;

            --tab-list-bg: rgba(15, 23, 42, 0.78);
            --tab-inactive-color: #94A3B8;
            --tab-active-bg: rgba(99, 102, 241, 0.22);
            --tab-active-border: rgba(129, 140, 248, 0.45);
            --tab-active-color: #E0E7FF;
            --tab-active-shadow: 0 4px 14px rgba(99, 102, 241, 0.2);

            --input-bg: rgba(15, 23, 42, 0.82);
            --input-border: rgba(148, 163, 184, 0.24);
            --input-color: #F8FAFC;
            --sidebar-bg: rgba(15, 23, 42, 0.96);
            --sidebar-border: rgba(255, 255, 255, 0.08);
            --metric-bg: rgba(30, 41, 59, 0.56);
            --metric-val-color: #F8FAFC;

            --chip-bg: rgba(15, 23, 42, 0.82);
            --chip-border: rgba(148, 163, 184, 0.2);
            --code-chip-bg: rgba(99, 102, 241, 0.18);
            --code-chip-fg: #C7D2FE;
            --brand-header-bg: linear-gradient(135deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.88) 100%);
            --hero-highlight-bg: linear-gradient(135deg, rgba(56, 189, 248, 0.10) 0%, rgba(16, 185, 129, 0.10) 100%);

            --alert-danger-bg: rgba(244, 63, 94, 0.14);
            --alert-danger-border: rgba(244, 63, 94, 0.5);
            --alert-danger-title: #FDA4AF;
            --alert-success-bg: rgba(16, 185, 129, 0.13);
            --alert-success-border: rgba(16, 185, 129, 0.48);
            --alert-success-title: #6EE7B7;
            --alert-warn-bg: rgba(245, 158, 11, 0.13);
            --alert-warn-border: rgba(245, 158, 11, 0.48);
            --alert-warn-title: #FCD34D;
            --alert-info-bg: rgba(99, 102, 241, 0.14);
            --alert-info-border: rgba(129, 140, 248, 0.45);
            --alert-info-title: #C7D2FE;

            --tile-match-bg: rgba(20, 184, 166, 0.18);
            --tile-match-fg: #5EEAD4;
            --tile-match-border: rgba(45, 212, 191, 0.38);
            --tile-mismatch-bg: rgba(244, 63, 94, 0.22);
            --tile-mismatch-fg: #FECDD3;
            --tile-mismatch-border: rgba(244, 63, 94, 0.5);
            --tile-pam-bg: rgba(99, 102, 241, 0.25);
            --tile-pam-fg: #C7D2FE;
            --tile-pam-border: rgba(129, 140, 248, 0.5);
            --tile-neutral-bg: rgba(15, 23, 42, 0.85);
            --tile-neutral-fg: #CBD5E1;
            --tile-neutral-border: rgba(148, 163, 184, 0.25);
            --tile-seed-bg: rgba(99, 102, 241, 0.18);
            --tile-seed-fg: #A5B4FC;
            --tile-seed-border: rgba(129, 140, 248, 0.38);

            --scrollbar-track: #0F172A;
            --scrollbar-thumb: #475569;
            --shadow-card: 0 8px 28px -6px rgba(0, 0, 0, 0.38);
        }
        """

    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {{
            --font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            --font-mono: 'JetBrains Mono', 'Fira Code', monospace;
        }}

        {theme_tokens}

        html {{
            accent-color: var(--primary-indigo);
            scrollbar-color: var(--scrollbar-thumb) var(--scrollbar-track);
        }}

        .stApp {{
            background: var(--bg-gradient) fixed !important;
            color: var(--text-primary) !important;
            font-family: var(--font-sans) !important;
            letter-spacing: -0.01em;
        }}

        /* Ensure Streamlit markdown and labels stay sharp in both themes */
        .stMarkdown, .stMarkdown p, .stMarkdown li, .stCaption,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p {{
            color: var(--text-primary);
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: var(--text-muted) !important;
        }}
        code {{
            background: var(--code-chip-bg) !important;
            color: var(--code-chip-fg) !important;
            border-radius: 6px;
            padding: 0.15em 0.42em;
            font-family: var(--font-mono) !important;
        }}
        pre code {{
            background: transparent !important;
            color: inherit !important;
            padding: 0;
        }}

        header[data-testid="stHeader"] {{
            background: var(--header-bg) !important;
            backdrop-filter: blur(14px);
            border-bottom: 1px solid var(--surface-border) !important;
        }}

        /* Keyboard Focus Ring (Accessibility WCAG 2.4.7 / 1.4.11) */
        :where(a, button, input, select, textarea, summary, [role="tab"], [tabindex]):focus-visible {{
            outline: 2px solid var(--primary-indigo) !important;
            outline-offset: 2px !important;
        }}

        /* Glassmorphic Card Containers */
        .glass-card {{
            background: var(--surface-glass);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid var(--surface-border);
            border-top: 1px solid var(--surface-border-highlight);
            border-radius: 16px !important;
            padding: 20px 22px;
            margin-bottom: 16px;
            box-shadow: var(--shadow-card);
            color: var(--text-primary);
            transition: border-color 180ms ease, box-shadow 180ms ease;
        }}
        .glass-card:hover {{
            border-color: var(--surface-border-strong);
        }}
        .glass-card h3, .glass-card h4, .glass-card h5 {{
            color: var(--text-primary);
            margin-top: 0;
        }}
        .glass-card p {{
            color: var(--text-secondary);
        }}

        /* Hero / Highlight Banner */
        .hero-card {{
            background: var(--hero-highlight-bg);
            border: 1px solid var(--primary-indigo);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: var(--shadow-card);
        }}
        .hero-badge {{
            display: inline-block;
            background: var(--accent-mint);
            color: #FFFFFF;
            font-weight: 800;
            font-size: 0.72rem;
            padding: 3px 9px;
            border-radius: 6px;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        /* Semantic Alert / Status Cards */
        .gw-banner {{
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 16px;
            border: 1px solid var(--surface-border);
        }}
        .gw-banner-danger {{
            background: var(--alert-danger-bg);
            border-color: var(--alert-danger-border);
        }}
        .gw-banner-danger .gw-banner-title {{ color: var(--alert-danger-title); }}
        .gw-banner-success {{
            background: var(--alert-success-bg);
            border-color: var(--alert-success-border);
        }}
        .gw-banner-success .gw-banner-title {{ color: var(--alert-success-title); }}
        .gw-banner-warn {{
            background: var(--alert-warn-bg);
            border-color: var(--alert-warn-border);
        }}
        .gw-banner-warn .gw-banner-title {{ color: var(--alert-warn-title); }}
        .gw-banner-info {{
            background: var(--alert-info-bg);
            border-color: var(--alert-info-border);
        }}
        .gw-banner-info .gw-banner-title {{ color: var(--alert-info-title); }}
        .gw-banner-title {{
            margin: 0 0 6px 0;
            font-size: 1.05rem;
            font-weight: 700;
        }}
        .gw-banner p {{
            color: var(--text-secondary);
            margin: 0;
            line-height: 1.55;
        }}

        /* Precision App Brand Header */
        .brand-header-container {{
            background: var(--brand-header-bg);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--surface-border);
            border-top: 1px solid var(--surface-border-highlight);
            border-radius: 18px !important;
            padding: 20px 24px;
            margin-bottom: 16px;
            box-shadow: var(--shadow-card);
            display: flex;
            flex-direction: column;
            gap: 14px;
        }}
        .brand-title-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
        }}
        .brand-title-left {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .brand-logo-pill {{
            width: 44px;
            height: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, #4F46E5 0%, #6366F1 50%, #0D9488 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.4rem;
            box-shadow: 0 4px 12px rgba(79, 70, 229, 0.28);
            border: 1px solid rgba(255, 255, 255, 0.22);
            flex-shrink: 0;
        }}
        .brand-name {{
            color: var(--text-primary);
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin: 0;
            line-height: 1.2;
        }}
        .brand-name-sub {{
            font-weight: 400;
            font-size: 1.05rem;
            color: var(--text-muted);
        }}
        .brand-subtitle {{
            color: var(--text-secondary);
            font-size: 0.88rem;
            font-weight: 500;
            margin: 2px 0 0 0;
        }}
        .brand-status-pills {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 9999px;
            font-size: 0.77rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            border: 1px solid var(--surface-border);
            background: var(--chip-bg);
            color: var(--text-secondary);
        }}
        .status-pill-green {{
            background: var(--alert-success-bg);
            border-color: var(--alert-success-border);
            color: var(--alert-success-title);
        }}
        .status-pill-amber {{
            background: var(--alert-warn-bg);
            border-color: var(--alert-warn-border);
            color: var(--alert-warn-title);
        }}
        .status-pill-indigo {{
            background: var(--primary-indigo-soft);
            border-color: var(--alert-info-border);
            color: var(--primary-indigo-fg);
        }}
        .status-pill-pulse {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: currentColor;
            animation: gw-pulse 2.2s ease-in-out infinite;
        }}
        @keyframes gw-pulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.45; transform: scale(0.85); }}
        }}

        /* Target Parameter HUD Capsule */
        .hud-capsule-row {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            padding-top: 12px;
            border-top: 1px solid var(--surface-border);
        }}
        .hud-chip {{
            background: var(--chip-bg);
            border: 1px solid var(--chip-border);
            color: var(--text-secondary);
            border-radius: 10px !important;
            padding: 5px 11px;
            font-size: 0.81rem;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}
        .hud-chip strong {{
            color: var(--text-primary);
            font-weight: 700;
        }}
        .hud-chip-mono {{
            font-family: var(--font-mono);
            color: var(--primary-indigo-fg) !important;
            letter-spacing: 0.04em;
        }}
        .hud-chip-pam {{
            font-family: var(--font-mono);
            color: var(--accent-mint) !important;
        }}

        /* Workspace Navigation Bar (Segmented Control) */
        div[data-testid="stSegmentedControl"] {{
            width: 100%;
        }}
        div[data-testid="stSegmentedControl"] > div {{
            background: var(--tab-list-bg) !important;
            border: 1px solid var(--surface-border) !important;
            border-radius: 14px !important;
            padding: 5px !important;
            gap: 5px !important;
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            scrollbar-width: thin;
        }}
        div[data-testid="stSegmentedControl"] button {{
            min-block-size: 38px !important;
            border-radius: 10px !important;
            font-family: var(--font-sans) !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            color: var(--tab-inactive-color) !important;
            white-space: nowrap !important;
            flex: 1 0 auto !important;
            transition: background-color 160ms ease, color 160ms ease, transform 140ms ease, box-shadow 160ms ease !important;
        }}
        div[data-testid="stSegmentedControl"] button:hover:not([aria-checked="true"]) {{
            color: var(--text-primary) !important;
            background: rgba(148, 163, 184, 0.14) !important;
        }}
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[aria-selected="true"] {{
            background: var(--tab-active-bg) !important;
            color: var(--tab-active-color) !important;
            border: 1px solid var(--tab-active-border) !important;
            box-shadow: var(--tab-active-shadow) !important;
        }}

        /* Tabs: Single-row, accessible, no red native underline */
        div[data-baseweb="tab-highlight"],
        div[data-baseweb="tab-border"],
        div[data-testid="stTabs"] hr {{
            display: none !important;
            height: 0 !important;
            opacity: 0 !important;
            visibility: hidden !important;
        }}
        div[data-baseweb="tab-list"] {{
            background: var(--tab-list-bg) !important;
            border: 1px solid var(--surface-border) !important;
            border-radius: 14px !important;
            padding: 5px !important;
            gap: 6px !important;
            margin-bottom: 16px !important;
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
        }}
        button[data-baseweb="tab"] {{
            position: relative !important;
            min-block-size: 38px !important;
            border: 1px solid transparent !important;
            border-radius: 10px !important;
            color: var(--tab-inactive-color) !important;
            font-family: var(--font-sans) !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            padding: 7px 16px !important;
            white-space: nowrap !important;
            flex: 0 0 auto !important;
            background: transparent !important;
            transition: background-color 160ms ease, color 160ms ease !important;
        }}
        button[data-baseweb="tab"]:hover {{
            color: var(--text-primary) !important;
            background: rgba(148, 163, 184, 0.12) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            border: 1px solid var(--tab-active-border) !important;
            background: var(--tab-active-bg) !important;
            color: var(--tab-active-color) !important;
            box-shadow: var(--tab-active-shadow) !important;
        }}

        /* Metrics */
        div[data-testid="stMetric"] {{
            background: var(--metric-bg) !important;
            backdrop-filter: blur(14px) !important;
            border: 1px solid var(--surface-border) !important;
            border-radius: 14px !important;
            padding: 14px 18px !important;
            box-shadow: var(--shadow-card) !important;
        }}
        div[data-testid="stMetricValue"] {{
            font-family: var(--font-mono) !important;
            color: var(--metric-val-color) !important;
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
        }}
        div[data-testid="stMetricLabel"] {{
            color: var(--text-muted) !important;
            font-size: 0.76rem !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
        }}

        /* Buttons */
        .stButton > button, .stDownloadButton > button {{
            min-block-size: 38px !important;
            background: var(--surface-card) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--surface-border) !important;
            border-radius: 12px !important;
            padding: 0.52rem 1.05rem !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            font-family: var(--font-sans) !important;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05) !important;
            transition: transform 150ms ease, box-shadow 150ms ease, border-color 150ms ease !important;
        }}
        .stButton > button:hover:not(:disabled),
        .stDownloadButton > button:hover:not(:disabled) {{
            border-color: var(--primary-indigo) !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 16px rgba(79, 70, 229, 0.16) !important;
        }}
        .stButton > button:active:not(:disabled),
        .stDownloadButton > button:active:not(:disabled) {{
            transform: scale(0.98) !important;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(255, 255, 255, 0.22) !important;
            box-shadow: 0 4px 14px rgba(79, 70, 229, 0.30) !important;
        }}
        .stButton > button[kind="primary"]:hover:not(:disabled) {{
            background: linear-gradient(135deg, #4338CA 0%, #4F46E5 100%) !important;
            box-shadow: 0 6px 20px rgba(79, 70, 229, 0.42) !important;
        }}

        /* Inputs & Containers */
        div[data-baseweb="input"],
        div[data-baseweb="textarea"] {{
            background: var(--input-bg) !important;
            border: 1px solid var(--input-border) !important;
            border-radius: 12px !important;
            color: var(--input-color) !important;
        }}
        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea {{
            color: var(--input-color) !important;
            background: transparent !important;
        }}
        div[data-baseweb="input"]:focus-within,
        div[data-baseweb="textarea"]:focus-within {{
            border-color: var(--primary-indigo) !important;
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.18) !important;
        }}
        div[data-baseweb="select"] > div {{
            background: var(--input-bg) !important;
            border: 1px solid var(--input-border) !important;
            border-radius: 12px !important;
            color: var(--input-color) !important;
        }}
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"] {{
            background: var(--surface-card) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--surface-border) !important;
            border-radius: 12px !important;
        }}
        ul[data-baseweb="menu"] li[role="option"] {{
            color: var(--text-primary) !important;
        }}
        ul[data-baseweb="menu"] li[role="option"]:hover,
        ul[data-baseweb="menu"] li[aria-selected="true"] {{
            background: var(--primary-indigo-soft) !important;
            color: var(--primary-indigo-fg) !important;
        }}
        div[data-testid="stTable"] table {{
            background: var(--surface-card) !important;
            color: var(--text-primary) !important;
            border-radius: 12px !important;
            overflow: hidden;
        }}
        div[data-testid="stTable"] th {{
            background: var(--surface-subtle) !important;
            color: var(--text-secondary) !important;
            border-color: var(--surface-border) !important;
        }}
        div[data-testid="stTable"] td {{
            color: var(--text-primary) !important;
            border-color: var(--surface-border) !important;
        }}
        div[data-testid="stFileUploaderDropzone"] {{
            background: var(--surface-subtle) !important;
            border: 1px dashed var(--surface-border-strong) !important;
            border-radius: 12px !important;
            color: var(--text-secondary) !important;
        }}
        div[data-testid="stExpander"] {{
            background: var(--surface-glass) !important;
            border: 1px solid var(--surface-border) !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04) !important;
        }}
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary p {{
            color: var(--text-primary) !important;
        }}

        /* Nucleotide Tiles & Sequence Cards */
        .seq-card {{
            background: var(--surface-card);
            border: 1px solid var(--surface-border);
            border-radius: 14px !important;
            padding: 16px 20px;
            margin-bottom: 14px;
            font-family: var(--font-mono);
            box-shadow: var(--shadow-card);
            overflow-x: auto;
        }}
        .seq-row-label {{
            display: inline-block;
            min-width: 112px;
            font-family: var(--font-sans);
            font-weight: 700;
            color: var(--text-secondary);
            font-size: 0.85rem;
        }}
        .base-tile {{
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-width: 30px;
            padding: 5px 7px;
            margin: 2px;
            border-radius: 8px !important;
            font-family: var(--font-mono);
            font-weight: 700;
            font-size: 0.98rem;
            line-height: 1.15;
            text-align: center;
        }}
        .base-tile sub {{
            font-size: 0.62rem;
            font-weight: 600;
            margin-top: 2px;
            opacity: 0.85;
        }}
        .base-tile.match-tile {{
            background: var(--tile-match-bg);
            color: var(--tile-match-fg);
            border: 1px solid var(--tile-match-border);
        }}
        .base-tile.mismatch-tile {{
            background: var(--tile-mismatch-bg);
            color: var(--tile-mismatch-fg);
            border: 1px solid var(--tile-mismatch-border);
        }}
        .base-tile.pam-tile {{
            background: var(--tile-pam-bg);
            color: var(--tile-pam-fg);
            border: 1px solid var(--tile-pam-border);
            padding-inline: 10px;
        }}
        .base-tile.seed-tile {{
            background: var(--tile-seed-bg);
            color: var(--tile-seed-fg);
            border: 1px solid var(--tile-seed-border);
        }}
        .base-tile.neutral-tile {{
            background: var(--tile-neutral-bg);
            color: var(--tile-neutral-fg);
            border: 1px solid var(--tile-neutral-border);
        }}
        .base-tile.target-edit-tile {{
            background: var(--accent-mint);
            color: #FFFFFF;
            border: 2px solid var(--surface-border-highlight);
            box-shadow: 0 2px 8px rgba(5, 150, 105, 0.35);
        }}
        .base-tile.bystander-tile {{
            background: var(--accent-rose);
            color: #FFFFFF;
            border: 2px solid var(--surface-border-highlight);
            box-shadow: 0 2px 8px rgba(225, 29, 72, 0.35);
        }}
        .base-tile.window-tile {{
            background: var(--primary-indigo-soft);
            color: var(--primary-indigo-fg);
            border: 1px dashed var(--primary-indigo);
        }}

        /* Explainer & Feature Grid */
        .explainer-box {{
            background: var(--surface-card);
            border: 1px solid var(--surface-border);
            border-radius: 14px !important;
            padding: 16px 20px;
            margin-bottom: 16px;
            color: var(--text-primary);
            box-shadow: var(--shadow-card);
        }}
        .feature-mini-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 12px;
            margin-top: 12px;
        }}
        .feature-mini-card {{
            background: var(--surface-subtle);
            border: 1px solid var(--surface-border);
            border-radius: 12px;
            padding: 13px 15px;
        }}
        .feature-mini-title {{
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 4px;
            font-size: 0.9rem;
        }}
        .feature-mini-desc {{
            color: var(--text-muted);
            font-size: 0.81rem;
            line-height: 1.45;
        }}
        .arrow-indicator {{
            color: var(--accent-amber);
            font-weight: 700;
            font-size: 1rem;
        }}

        /* Gene Badges */
        .gene-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 8px !important;
            font-size: 0.8rem;
            font-weight: 700;
        }}
        .badge-cancer {{ background: var(--alert-danger-bg); border: 1px solid var(--alert-danger-border); color: var(--alert-danger-title); }}
        .badge-exon {{ background: var(--alert-warn-bg); border: 1px solid var(--alert-warn-border); color: var(--alert-warn-title); }}
        .badge-safe {{ background: var(--alert-success-bg); border: 1px solid var(--alert-success-border); color: var(--alert-success-title); }}
        .badge-bulge {{ background: var(--primary-indigo-soft); border: 1px solid var(--primary-indigo); color: var(--primary-indigo-fg); }}
        .qc-pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 8px 0 12px 0;
        }}
        .qc-pill {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: var(--chip-bg);
            border: 1px solid var(--chip-border);
            color: var(--text-secondary);
        }}

        /* HDR Donor Blueprint Strip */
        .hdr-blueprint {{
            display: flex;
            flex-wrap: wrap;
            align-items: stretch;
            gap: 8px;
            padding: 14px 16px;
            border-radius: 14px;
            background: var(--surface-card);
            border: 1px solid var(--surface-border);
            box-shadow: var(--shadow-card);
            margin-bottom: 12px;
        }}
        .hdr-seg {{
            padding: 8px 12px;
            border-radius: 10px;
            font-family: var(--font-mono);
            font-size: 0.82rem;
            line-height: 1.4;
            word-break: break-all;
        }}
        .hdr-seg-title {{
            font-family: var(--font-sans);
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
            display: block;
        }}
        .hdr-arm {{
            flex: 1 1 210px;
            background: var(--primary-indigo-soft);
            border: 1px solid var(--tile-seed-border);
            color: var(--primary-indigo-fg);
        }}
        .hdr-edit {{
            flex: 0 1 auto;
            min-width: 110px;
            background: var(--alert-success-bg);
            border: 1.5px solid var(--alert-success-border);
            color: var(--alert-success-title);
            font-weight: 700;
        }}
        .hdr-shield {{
            flex: 0 1 auto;
            min-width: 130px;
            background: var(--alert-warn-bg);
            border: 1.5px solid var(--alert-warn-border);
            color: var(--alert-warn-title);
            font-weight: 700;
        }}

        /* Prime Editing pegRNA & Cloning Oligo Duplex Blueprints */
        .pe-blueprint {{
            display: flex;
            flex-wrap: wrap;
            align-items: stretch;
            gap: 8px;
            padding: 14px 16px;
            border-radius: 14px;
            background: var(--surface-card);
            border: 1px solid var(--surface-border);
            box-shadow: var(--shadow-card);
            margin-bottom: 12px;
        }}
        .pe-spacer {{
            flex: 1 1 160px;
            background: var(--primary-indigo-soft);
            border: 1px solid var(--tile-seed-border);
            color: var(--primary-indigo-fg);
        }}
        .pe-scaffold {{
            flex: 1 1 180px;
            background: var(--surface-subtle);
            border: 1px solid var(--surface-border-strong);
            color: var(--text-secondary);
        }}
        .pe-rtt {{
            flex: 0 1 auto;
            min-width: 130px;
            background: var(--alert-success-bg);
            border: 1.5px solid var(--alert-success-border);
            color: var(--alert-success-title);
            font-weight: 700;
        }}
        .pe-pbs {{
            flex: 0 1 auto;
            min-width: 115px;
            background: var(--tile-match-bg);
            border: 1.5px solid var(--tile-match-border);
            color: var(--tile-match-fg);
            font-weight: 700;
        }}
        .pe-motif {{
            flex: 1 1 160px;
            background: var(--alert-warn-bg);
            border: 1.5px solid var(--alert-warn-border);
            color: var(--alert-warn-title);
            font-weight: 700;
        }}
        .oligo-duplex-card {{
            background: var(--surface-card);
            border: 1px solid var(--surface-border);
            border-left: 4px solid var(--accent-teal);
            border-radius: 12px;
            padding: 14px 16px;
            font-family: var(--font-mono);
            font-size: 0.84rem;
            line-height: 1.7;
            box-shadow: var(--shadow-card);
            margin-bottom: 10px;
            overflow-x: auto;
        }}

        /* Sidebar Refinements */
        section[data-testid="stSidebar"] {{
            background: var(--sidebar-bg) !important;
            border-right: 1px solid var(--sidebar-border) !important;
        }}
        .sidebar-preview-pill {{
            margin-top: 8px;
            padding: 8px 12px;
            background: var(--surface-card);
            border: 1px solid var(--surface-border);
            border-radius: 10px;
            font-size: 0.82rem;
            color: var(--text-secondary);
        }}
        .rna-fold-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            padding: 12px 14px;
            background: var(--surface-card);
            border: 1px solid var(--surface-border);
            border-radius: 12px;
            font-family: var(--font-mono);
            margin-bottom: 10px;
        }}
        .rna-base-cell {{
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            min-width: 24px;
            padding: 4px 3px;
            border-radius: 7px;
            font-size: 0.8rem;
            font-weight: 700;
            border: 1px solid var(--surface-border);
        }}
        .rna-unpaired {{
            background: var(--tile-match-bg);
            color: var(--tile-match-fg);
            border-color: var(--tile-match-border);
        }}
        .rna-paired {{
            background: var(--alert-warn-bg);
            color: var(--alert-warn-title);
            border-color: var(--alert-warn-border);
        }}
        .rna-cross {{
            background: var(--tile-mismatch-bg);
            color: var(--tile-mismatch-fg);
            border-color: var(--tile-mismatch-border);
        }}

        /* Respect Reduced Motion */
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }}
        }}

        /* Forced Colors / Windows High Contrast Mode */
        @media (forced-colors: active) {{
            .glass-card, .hero-card, .gw-banner, .seq-card, .hud-chip, .base-tile {{
                border: 1px solid CanvasText !important;
                background: Canvas !important;
                color: CanvasText !important;
            }}
            button[data-baseweb="tab"][aria-selected="true"],
            div[data-testid="stSegmentedControl"] button[aria-checked="true"] {{
                border: 2px solid Highlight !important;
            }}
        }}

        /* Custom Scrollbars */
        @supports not (scrollbar-color: auto) {{
            ::-webkit-scrollbar {{ width: 7px; height: 7px; }}
            ::-webkit-scrollbar-track {{ background: var(--scrollbar-track); }}
            ::-webkit-scrollbar-thumb {{ background: var(--scrollbar-thumb); border-radius: 6px; }}
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_banner(variant: str, title: str, body_html: str) -> None:
    """Renders a theme-aware semantic alert banner (`danger`, `success`, `warn`, or `info`)."""
    safe_variant = variant if variant in {"danger", "success", "warn", "info"} else "info"
    st.markdown(
        f"""
        <div class="gw-banner gw-banner-{safe_variant}" role="status">
            <div class="gw-banner-title">{title}</div>
            <p>{body_html}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_glass_card(title: str, body_html: str, accent_color: str = "") -> None:
    """Renders a theme-aware glassmorphic card with an optional left accent stripe."""
    border_style = f"border-left: 4px solid {html.escape(accent_color)};" if accent_color else ""
    st.markdown(
        f"""
        <div class="glass-card" style="{border_style}">
            <h4 style="margin: 0 0 8px 0;">{title}</h4>
            <div style="color: var(--text-secondary); font-size: 0.92rem; line-height: 1.55;">
                {body_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_simple_guide(
    is_simple: bool,
    title: str,
    plain_summary: str,
    bullets: Optional[List[str]] = None,
) -> None:
    """Renders a jargon-free, beginner-friendly explanation card exclusively in Simple Mode."""
    if not is_simple:
        return
    bullet_html = ""
    if bullets:
        items = "".join(f"<li style='margin: 4px 0;'>{b}</li>" for b in bullets)
        bullet_html = f"<ul style='margin: 8px 0 0 18px; padding: 0; color: var(--text-secondary); font-size: 0.92rem; line-height: 1.5;'>{items}</ul>"
    st.markdown(
        f"""
        <div class="explainer-box" style="border-left: 4px solid var(--accent-teal);">
            <div style="font-weight: 700; color: var(--accent-teal); font-size: 0.98rem; margin-bottom: 5px;">
                🌱 Simple Guide · {html.escape(title)}
            </div>
            <div style="color: var(--text-primary); font-size: 0.94rem; line-height: 1.55;">
                {plain_summary}
            </div>
            {bullet_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
