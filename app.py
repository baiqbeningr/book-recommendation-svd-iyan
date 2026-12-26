import gc
import html
import os
import warnings
import zipfile
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import cross_validate, train_test_split

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Book-Crossing SVD | Sistem Rekomendasi Buku",
    page_icon="B",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clean_html(raw: str) -> str:
    """Strip leading indentation on every line so Markdown never renders HTML as a code block."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


# ---------------------------------------------------------------------------
# SVG Icons & Editorial Illustrations (Zero Emoji, Crisp Vector Quality)
# ---------------------------------------------------------------------------
LOGO_BOOK_SVG = _clean_html("""
<svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Book-Crossing Logo">
<rect x="4" y="4" width="56" height="56" rx="14" fill="rgba(255,209,161,0.14)" stroke="#FFD1A1" stroke-width="1.5"/>
<path d="M16 20C16 17.8 17.8 16 20 16H31V47H20C17.8 47 16 45.2 16 43V20Z" fill="#FDF9F3" fill-opacity="0.16" stroke="#FFD1A1" stroke-width="2" stroke-linejoin="round"/>
<path d="M48 20C48 17.8 46.2 16 44 16H33V47H44C46.2 47 48 45.2 48 43V20Z" fill="#FDF9F3" fill-opacity="0.10" stroke="#FFD1A1" stroke-width="2" stroke-linejoin="round"/>
<path d="M32 16V49" stroke="#C8923A" stroke-width="2.2" stroke-linecap="round"/>
<path d="M21 24H27M21 29H27M21 34H25" stroke="#FFD1A1" stroke-width="1.6" stroke-linecap="round"/>
<path d="M37 24H43M37 29H43M37 34H41" stroke="#FFD1A1" stroke-width="1.6" stroke-linecap="round"/>
<path d="M38 16V26L41 23.5L44 26V16" fill="#C8923A" stroke="#FFD1A1" stroke-width="1.2" stroke-linejoin="round"/>
</svg>
""")

SIDEBAR_LOGO_SVG = _clean_html("""
<svg width="36" height="36" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Logo">
<rect x="4" y="4" width="56" height="56" rx="12" fill="rgba(255,209,161,0.12)" stroke="#FFD1A1" stroke-width="1.6"/>
<path d="M16 20C16 18 17.8 16.5 20 16.5H31V46.5H20C17.8 46.5 16 45 16 43V20Z" stroke="#FFD1A1" stroke-width="2" stroke-linejoin="round"/>
<path d="M48 20C48 18 46.2 16.5 44 16.5H33V46.5H44C46.2 46.5 48 45 48 43V20Z" stroke="#FFD1A1" stroke-width="2" stroke-linejoin="round"/>
<path d="M38 16.5V26L41 23.5L44 26V16.5" fill="#C8923A"/>
</svg>
""")

ICON_BOOK = _clean_html("""
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C2D36" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>
<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>
<path d="M8 7h8M8 11h6"/>
</svg>
""")

ICON_USERS = _clean_html("""
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C2D36" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/>
<circle cx="9" cy="7" r="4"/>
<path d="M23 21v-2a4 4 0 0 0-3-3.87"/>
<path d="M16 3.13a4 4 0 0 1 0 7.75"/>
</svg>
""")

ICON_STAR = _clean_html("""
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C2D36" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>
</svg>
""")

ICON_RMSE = _clean_html("""
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#7C2D36" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
<circle cx="12" cy="12" r="9"/>
<circle cx="12" cy="12" r="5"/>
<circle cx="12" cy="12" r="1.5" fill="#7C2D36"/>
<path d="M12 3v2M12 19v2M3 12h2M19 12h2"/>
</svg>
""")

ICON_AUDIT_USER = _clean_html("""
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#7C2D36" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
<circle cx="12" cy="7" r="4"/>
</svg>
""")

ICON_AUDIT_BOOK = _clean_html("""
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#7C2D36" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>
<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>
</svg>
""")

ILLUST_YOUNG_ADULT = _clean_html("""
<svg width="54" height="54" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
<circle cx="32" cy="32" r="30" fill="rgba(255,209,161,0.16)" stroke="#C8923A" stroke-width="1.4"/>
<circle cx="24" cy="23" r="6" fill="#FFD1A1"/>
<path d="M14 42C14 35.8 18.5 32 24 32C29.5 32 34 35.8 34 42" fill="#E8B987"/>
<circle cx="41" cy="25" r="5.2" fill="#F4DEC3"/>
<path d="M33 42C33 36.8 36.5 33.5 41 33.5C45.5 33.5 49 36.8 49 42" fill="#C8923A"/>
<rect x="21" y="40" width="22" height="6" rx="2" fill="#FDF9F3" stroke="#5C3A2E" stroke-width="1.2"/>
</svg>
""")

ILLUST_US_FLAG = _clean_html("""
<svg width="64" height="44" viewBox="0 0 64 44" fill="none" xmlns="http://www.w3.org/2000/svg">
<rect x="1" y="1" width="62" height="42" rx="5" fill="#FDF9F3" stroke="#C8923A" stroke-width="1.4"/>
<rect x="2" y="2" width="60" height="3.2" fill="#9E2A2B"/>
<rect x="2" y="8.4" width="60" height="3.2" fill="#9E2A2B"/>
<rect x="2" y="14.8" width="60" height="3.2" fill="#9E2A2B"/>
<rect x="2" y="21.2" width="60" height="3.2" fill="#9E2A2B"/>
<rect x="2" y="27.6" width="60" height="3.2" fill="#9E2A2B"/>
<rect x="2" y="34" width="60" height="3.2" fill="#9E2A2B"/>
<rect x="2" y="40" width="60" height="2" fill="#9E2A2B"/>
<rect x="2" y="2" width="27" height="22.4" rx="2" fill="#23395D"/>
<circle cx="7" cy="6.5" r="1.1" fill="#FDF9F3"/><circle cx="13" cy="6.5" r="1.1" fill="#FDF9F3"/><circle cx="19" cy="6.5" r="1.1" fill="#FDF9F3"/><circle cx="25" cy="6.5" r="1.1" fill="#FDF9F3"/>
<circle cx="10" cy="10.5" r="1.1" fill="#FDF9F3"/><circle cx="16" cy="10.5" r="1.1" fill="#FDF9F3"/><circle cx="22" cy="10.5" r="1.1" fill="#FDF9F3"/>
<circle cx="7" cy="14.5" r="1.1" fill="#FDF9F3"/><circle cx="13" cy="14.5" r="1.1" fill="#FDF9F3"/><circle cx="19" cy="14.5" r="1.1" fill="#FDF9F3"/><circle cx="25" cy="14.5" r="1.1" fill="#FDF9F3"/>
<circle cx="10" cy="18.5" r="1.1" fill="#FDF9F3"/><circle cx="16" cy="18.5" r="1.1" fill="#FDF9F3"/><circle cx="22" cy="18.5" r="1.1" fill="#FDF9F3"/>
</svg>
""")

ILLUST_WILD_ANIMUS = _clean_html("""
<svg width="48" height="60" viewBox="0 0 48 60" fill="none" xmlns="http://www.w3.org/2000/svg">
<rect x="4" y="3" width="40" height="54" rx="4" fill="#5E2329" stroke="#FFD1A1" stroke-width="1.5"/>
<rect x="4" y="3" width="7" height="54" rx="2" fill="#3D1419"/>
<rect x="15" y="10" width="24" height="14" rx="2" fill="rgba(255,209,161,0.18)" stroke="#C8923A" stroke-width="1"/>
<path d="M18 15H36M21 19H33" stroke="#FFD1A1" stroke-width="1.5" stroke-linecap="round"/>
<path d="M18 44L25 32L31 39L35 34L39 44H18Z" fill="#C8923A" fill-opacity="0.85"/>
<circle cx="34" cy="29" r="2.2" fill="#FFD1A1"/>
</svg>
""")


def _star_rating_svg(rating_num: int) -> str:
    return _clean_html(f"""
    <svg width="58" height="58" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
    <polygon points="32,4 40.2,21.2 59,23.8 45.2,37 48.6,55.8 32,46.8 15.4,55.8 18.8,37 5,23.8 23.8,21.2" fill="#C8923A" stroke="#FFD1A1" stroke-width="2" stroke-linejoin="round"/>
    <text x="32" y="39" text-anchor="middle" fill="#2B1E1A" font-family="Castoro Titling, Georgia, serif" font-size="20" font-weight="700">{rating_num}</text>
    </svg>
    """)


# Verified Wikimedia Commons CC portraits with inline SVG monogram fallback
AUTHOR_PHOTO_URLS = {
    "Stephen King": "https://commons.wikimedia.org/wiki/Special:FilePath/Stephen_King,_Comicon.jpg?width=180",
    "Nora Roberts": "https://commons.wikimedia.org/wiki/Special:FilePath/NoraRoberts.jpg?width=180",
}


# ---------------------------------------------------------------------------
# Custom CSS: Heritage Academic Library Theme, Typography & Subtle Motion
# ---------------------------------------------------------------------------
CUSTOM_CSS = _clean_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cardo:ital,wght@0,400;0,700;1,400&family=Castoro+Titling&family=Metamorphous&display=swap');

:root {
    --bg-parchment: #FAF6F0;
    --bg-surface: #FFFFFF;
    --bg-warm-soft: #F4ECE1;
    --bg-brown-deep: #3B261E;
    --bg-brown-mid: #4E3328;
    --accent-peach: #FFD1A1;
    --accent-gold: #C8923A;
    --accent-burgundy: #7C2D36;
    --accent-burgundy-dark: #5B1E25;
    --accent-forest: #3E5C4E;
    --border-sand: #E4D6C3;
    --ink-dark: #2B1E1A;
    --ink-muted: #65564C;
}

/* Global Base */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-parchment);
    color: var(--ink-dark);
    font-family: 'Cardo', Georgia, serif;
}

.stMarkdown, .stMarkdown p, .stMarkdown li, label, .stTextInput input, .stSelectbox, .stNumberInput input {
    font-family: 'Cardo', Georgia, serif;
}

[data-testid="stHeader"] {
    background-color: rgba(250, 246, 240, 0.88);
    backdrop-filter: blur(8px);
}

/* Remove default top/side padding so full-width header reaches screen edges cleanly */
.block-container {
    padding-top: 0rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 100% !important;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #2B1E1A 0%, #3E2821 100%);
    border-right: 1px solid #52382E;
}

[data-testid="stSidebar"] * {
    color: #F7F0E6 !important;
}

[data-testid="stSidebar"] .stCaption {
    color: #DFCBB5 !important;
    font-size: 0.9rem;
}

/* Subtle Animations */
@keyframes fadeInSoft {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes goldShimmer {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes growProgress {
    from { width: 0%; }
    to { width: var(--target-w); }
}

/* Full-Width Header Banner */
.full-header {
    position: relative;
    margin-left: -2.2rem;
    margin-right: -2.2rem;
    margin-bottom: 1.5rem;
    padding: 3.1rem 2.6rem 2.2rem 2.6rem;
    background: linear-gradient(125deg, #2B1E1A 0%, #4C2127 58%, #6E2932 100%);
    color: #FDF9F3;
    border-bottom: 2px solid #C8923A;
    box-shadow: 0 10px 28px rgba(43, 30, 26, 0.16);
    animation: fadeInSoft 0.55s ease-out both;
}

@media (max-width: 768px) {
    .full-header {
        margin-left: -1rem;
        margin-right: -1rem;
        padding: 2.5rem 1.25rem 1.8rem 1.25rem;
    }
}

.full-header::after {
    content: "";
    position: absolute;
    bottom: -2px;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, #C8923A, #FFD1A1, #C8923A, #7C2D36);
    background-size: 220% 220%;
    animation: goldShimmer 8s ease infinite;
}

.header-inner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.4rem;
    flex-wrap: wrap;
}

.header-brand {
    display: flex;
    align-items: center;
    gap: 1.2rem;
}

.header-tag {
    display: inline-block;
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.85rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #FFD1A1;
    border: 1px solid rgba(255, 209, 161, 0.35);
    background: rgba(255, 209, 161, 0.08);
    padding: 0.22rem 0.78rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}

.header-title {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 2.15rem;
    font-weight: 400;
    line-height: 1.22;
    color: #FFFFFF;
    margin: 0 0 0.45rem 0;
    letter-spacing: 0.02em;
}

.header-desc {
    font-family: 'Cardo', Georgia, serif;
    font-size: 1.06rem;
    color: #EFE4D6;
    margin: 0;
    max-width: 780px;
    line-height: 1.5;
}

/* Header KPI Cards (White to #FFD1A1 Warm Gradient) */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
    margin: 0 0 1.5rem 0;
}

@media (max-width: 960px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.kpi-card {
    background: linear-gradient(148deg, #FFFFFF 0%, #FFF9F2 56%, #FFD1A1 100%);
    border: 1px solid #E8C59E;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 4px 14px rgba(92, 58, 46, 0.07);
    transition: transform 0.24s ease, box-shadow 0.24s ease;
    animation: fadeInSoft 0.55s ease-out both;
}

.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 22px rgba(92, 58, 46, 0.13);
}

.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.45rem;
}

.kpi-icon-wrap {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(124, 45, 54, 0.16);
    display: flex;
    align-items: center;
    justify-content: center;
}

.kpi-label {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.88rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5C4338;
}

.kpi-value {
    font-family: 'Castoro Titling', Georgia, serif;
    font-size: 1.85rem;
    color: var(--ink-dark);
    line-height: 1.15;
    margin: 0.15rem 0;
}

.kpi-sub {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.9rem;
    color: #634E42;
}

/* Soft Rounded Navigation Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.55rem;
    background: rgba(244, 236, 225, 0.72);
    padding: 0.45rem 0.55rem;
    border-radius: 18px;
    border: 1px solid rgba(200, 146, 58, 0.26);
    margin-bottom: 0.8rem;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Cardo', Georgia, serif;
    font-size: 1rem;
    font-weight: 400;
    border-radius: 14px;
    padding: 0.52rem 1.25rem;
    color: rgba(43, 30, 26, 0.68);
    background: rgba(255, 255, 255, 0.45);
    transition: all 0.22s ease;
    border: 1px solid transparent;
}

.stTabs [data-baseweb="tab"]:hover {
    background: rgba(255, 209, 161, 0.32);
    color: var(--ink-dark);
}

.stTabs [aria-selected="true"] {
    background: rgba(124, 45, 54, 0.88) !important;
    color: #FDF9F3 !important;
    border: 1px solid rgba(255, 209, 161, 0.45) !important;
    box-shadow: 0 4px 12px rgba(124, 45, 54, 0.18);
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Section Headings */
.sec-title {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 1.45rem;
    color: var(--ink-dark);
    margin: 0.5rem 0 0.9rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 1.5px solid #DFCEB8;
}

.sub-title {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 1.08rem;
    color: var(--accent-burgundy-dark);
    margin: 1rem 0 0.55rem 0;
}

/* Pipeline Strip & Audit Cards (Tab 1) */
.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.6rem 0 1.3rem 0;
}

@media (max-width: 850px) {
    .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.pipeline-box {
    background: linear-gradient(180deg, #FFFFFF 0%, #F7EFE4 100%);
    border: 1px solid #E2D1BC;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    text-align: center;
    transition: transform 0.2s ease;
}

.pipeline-box:hover { transform: translateY(-2px); }

.pipeline-step-label {
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--accent-burgundy);
}

.pipeline-step-val {
    font-family: 'Castoro Titling', Georgia, serif;
    font-size: 1.38rem;
    color: var(--ink-dark);
    margin: 0.2rem 0;
}

.pipeline-step-desc {
    font-size: 0.88rem;
    color: var(--ink-muted);
}

.audit-card {
    background: #FFFFFF;
    border: 1px solid #E4D6C3;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    height: 100%;
    box-shadow: 0 3px 12px rgba(43, 30, 26, 0.04);
}

.audit-head {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 1.05rem;
    color: var(--accent-burgundy);
    margin-bottom: 0.75rem;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid #EFE5D8;
}

.audit-card ul {
    margin: 0;
    padding-left: 1.2rem;
    font-size: 0.98rem;
    line-height: 1.65;
    color: var(--ink-dark);
}

/* Warm Brown Tables */
.brown-table-wrap {
    width: 100%;
    overflow-x: auto;
    max-height: 390px;
    overflow-y: auto;
    border-radius: 12px;
    border: 1px solid #CBB295;
    box-shadow: 0 4px 12px rgba(59, 38, 30, 0.06);
    margin: 0.4rem 0 1rem 0;
}

table.brown-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.96rem;
    background: #FFFFFF;
}

table.brown-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: #4E3328;
    color: #FDF7EF;
    font-weight: 700;
    text-align: left;
    padding: 0.72rem 0.9rem;
    border-bottom: 2px solid #C8923A;
    white-space: nowrap;
}

table.brown-table tbody td {
    padding: 0.62rem 0.9rem;
    border-bottom: 1px solid #EDE1D1;
    color: #2B1E1A;
    vertical-align: top;
}

table.brown-table tbody tr:nth-child(even) {
    background: #FAF3E9;
}

table.brown-table tbody tr:hover {
    background: #F4E4CE;
}

/* EDA 5-Finding Summary Panel (Warm Brown with Thin Gold Dividers) */
.eda-summary-panel {
    background: linear-gradient(145deg, #3A251D 0%, #4D3226 100%);
    border: 1px solid #C8923A;
    border-radius: 18px;
    padding: 1.5rem 1.6rem;
    margin: 0.5rem 0 1.6rem 0;
    box-shadow: 0 10px 26px rgba(43, 30, 26, 0.14);
    animation: fadeInSoft 0.55s ease-out both;
}

.eda-summary-header {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 1.2rem;
    color: #FFD1A1;
    margin-bottom: 0.25rem;
}

.eda-summary-sub {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.96rem;
    color: #E7D6C4;
    margin-bottom: 1.15rem;
    padding-bottom: 0.8rem;
    border-bottom: 1px solid rgba(200, 146, 58, 0.55);
}

.eda-kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0;
}

@media (max-width: 1150px) {
    .eda-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 1rem;
    }
}

.eda-kpi-item {
    padding: 0.7rem 1rem;
    border-right: 1px solid rgba(200, 146, 58, 0.45);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: background 0.22s ease;
    border-radius: 8px;
}

.eda-kpi-item:last-child {
    border-right: none;
}

.eda-kpi-item:hover {
    background: rgba(255, 209, 161, 0.08);
}

.eda-kpi-title {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 0.86rem;
    color: #FFD1A1;
    margin-bottom: 0.55rem;
    line-height: 1.3;
}

.eda-kpi-visual {
    margin: 0.25rem 0 0.65rem 0;
    min-height: 60px;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.eda-kpi-stat {
    font-family: 'Castoro Titling', Georgia, serif;
    font-size: 1.4rem;
    color: #FFFFFF;
    line-height: 1.15;
    margin-bottom: 0.3rem;
}

.eda-kpi-note {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.9rem;
    color: #EADBC9;
    line-height: 1.45;
}

.tagline-pill {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #2B1E1A;
    background: #FFD1A1;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    margin-bottom: 0.3rem;
}

.author-portraits {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.author-avatar {
    width: 48px;
    height: 48px;
    border-radius: 50%;
    object-fit: cover;
    border: 2px solid #FFD1A1;
    background: #5B3B2E;
}

.author-fallback {
    width: 48px;
    height: 48px;
    border-radius: 50%;
    border: 2px solid #FFD1A1;
    background: #6B3C2F;
    color: #FFD1A1;
    font-family: 'Castoro Titling', Georgia, serif;
    font-size: 0.95rem;
    display: none;
    align-items: center;
    justify-content: center;
}

/* Prominent Key Insight Callout */
.insight-callout {
    background: linear-gradient(100deg, #FFFBF5 0%, #FFF3E2 100%);
    border: 1px solid #E3C7A3;
    border-left: 5px solid #C8923A;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin: 0.6rem 0 1.4rem 0;
    box-shadow: 0 3px 10px rgba(78, 51, 40, 0.05);
}

.insight-eyebrow {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 0.82rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #7C2D36;
    margin-bottom: 0.25rem;
}

.insight-headline {
    font-family: 'Cardo', Georgia, serif;
    font-size: 1.12rem;
    font-weight: 700;
    color: #2B1E1A;
    margin-bottom: 0.25rem;
}

.insight-body {
    font-family: 'Cardo', Georgia, serif;
    font-size: 1.02rem;
    color: #4A3930;
    line-height: 1.55;
    margin: 0;
}

/* Feature Selector Cards (Tab 3) */
.mode-card {
    background: linear-gradient(145deg, #FFFFFF 0%, #FAF3E8 100%);
    border: 1.5px solid #E3D1BA;
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 0.5rem;
    transition: all 0.22s ease;
}

.mode-card-active {
    background: linear-gradient(145deg, #FFFDF9 0%, #FFE4C4 100%);
    border: 2px solid #7C2D36;
    box-shadow: 0 8px 20px rgba(124, 45, 54, 0.12);
}

.mode-card-title {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 1.08rem;
    color: #2B1E1A;
    margin-bottom: 0.3rem;
}

.mode-card-desc {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.96rem;
    color: #5C4B41;
    margin: 0;
    line-height: 1.45;
}

/* Top-3 Horizontal Book-Style Recommendation Cards */
.top3-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.1rem;
    margin: 0.9rem 0 1.35rem 0;
}

@media (max-width: 1020px) {
    .top3-grid { grid-template-columns: 1fr; }
}

.book-hcard {
    position: relative;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 205px;
    background: linear-gradient(135deg, #FFFFFF 0%, #FFF8EE 78%, #FFE5C6 100%);
    border: 1px solid #E2C7A4;
    border-left: 8px solid #7C2D36;
    border-radius: 10px 14px 14px 10px;
    padding: 1.05rem 1.2rem 1rem 1.25rem;
    box-shadow: 0 6px 16px rgba(59, 38, 30, 0.08);
    transition: transform 0.24s ease, box-shadow 0.24s ease;
    animation: fadeInSoft 0.5s ease-out both;
}

.book-hcard:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 24px rgba(124, 45, 54, 0.14);
}

.book-hcard-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.5rem;
}

.book-rank-pill {
    font-family: 'Castoro Titling', Georgia, serif;
    font-size: 0.78rem;
    background: #7C2D36;
    color: #FDF9F3;
    padding: 0.18rem 0.65rem;
    border-radius: 999px;
}

.book-year-tag {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.86rem;
    font-weight: 700;
    color: #5C4338;
    background: rgba(255, 255, 255, 0.75);
    border: 1px solid #E4CFAF;
    padding: 0.12rem 0.55rem;
    border-radius: 6px;
}

.book-hcard-title {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 0.98rem;
    line-height: 1.38;
    color: #2B1E1A;
    margin-bottom: 0.35rem;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.book-hcard-author {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: #7C2D36;
    margin-bottom: 0.2rem;
}

.book-hcard-meta {
    font-family: 'Cardo', Georgia, serif;
    font-size: 0.86rem;
    color: #65564C;
    margin-bottom: 0.65rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.score-footer {
    border-top: 1px solid rgba(200, 146, 58, 0.35);
    padding-top: 0.55rem;
}

.score-line {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.3rem;
}

.score-caption {
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #5C4338;
    font-weight: 700;
}

.score-val {
    font-family: 'Castoro Titling', Georgia, serif;
    font-size: 1.15rem;
    color: #5B1E25;
}

.score-track {
    width: 100%;
    height: 6px;
    background: #EADBC8;
    border-radius: 999px;
    overflow: hidden;
}

.score-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #C8923A 0%, #7C2D36 100%);
    animation: growProgress 0.75s ease-out both;
}

/* Prediction & Evaluation Academic Cards */
.eval-explain-card {
    background: #FFFFFF;
    border: 1px solid #E4D6C3;
    border-left: 4px solid #7C2D36;
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
    margin: 0.75rem 0 1.2rem 0;
    box-shadow: 0 3px 10px rgba(43, 30, 26, 0.04);
}

.eval-explain-title {
    font-family: 'Metamorphous', Georgia, serif;
    font-size: 1.02rem;
    color: #7C2D36;
    margin-bottom: 0.5rem;
}

.eval-explain-card p, .eval-explain-card li {
    font-family: 'Cardo', Georgia, serif;
    font-size: 1rem;
    color: #362822;
    line-height: 1.62;
}

.pred-result-box {
    background: linear-gradient(145deg, #FFFFFF 0%, #FFF4E4 100%);
    border: 1px solid #DFC4A2;
    border-left: 5px solid #7C2D36;
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    margin-top: 0.9rem;
    animation: fadeInSoft 0.45s ease-out both;
}

/* Primary Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #7C2D36 0%, #5B1E25 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-family: 'Cardo', Georgia, serif;
    font-size: 1rem;
    padding: 0.5rem 1.2rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(124, 45, 54, 0.26);
}

.sidebar-status-box {
    background: rgba(255, 209, 161, 0.09);
    border: 1px solid rgba(255, 209, 161, 0.3);
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    font-size: 0.9rem;
    line-height: 1.55;
    margin-bottom: 0.9rem;
}
</style>
""")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Matplotlib / Seaborn Theme
# ---------------------------------------------------------------------------
sns.set_theme(
    style="whitegrid",
    rc={
        "axes.facecolor": "#FFFDF9",
        "figure.facecolor": "#FAF6F0",
        "axes.edgecolor": "#DECDB8",
        "grid.color": "#EFE6DA",
        "text.color": "#2B1E1A",
        "axes.labelcolor": "#4E3E36",
        "xtick.color": "#5C4C44",
        "ytick.color": "#5C4C44",
        "font.family": "serif",
    },
)


# ---------------------------------------------------------------------------
# Auto-Locate Compressed ZIP (or CSV) Files in Repository
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_CANDIDATES = {
    "books": ["BX-Books.zip", "BX-Books.csv.zip", "BX-Books.csv"],
    "users": ["BX-Users.zip", "BX-Users.csv.zip", "BX-Users.csv"],
    "ratings": ["BX-Book-Ratings.zip", "BX-Book-Ratings.csv.zip", "BX-Book-Ratings.csv"],
}


def resolve_dataset_paths(search_dirs: list[str]) -> dict[str, Optional[str]]:
    """Find BX-Books, BX-Users, and BX-Book-Ratings (.zip or .csv) automatically."""
    resolved: dict[str, Optional[str]] = {"books": None, "users": None, "ratings": None}
    for key, filenames in DATASET_CANDIDATES.items():
        for folder in search_dirs:
            for fname in filenames:
                candidate = os.path.join(folder, fname)
                if os.path.exists(candidate):
                    resolved[key] = candidate
                    break
            if resolved[key]:
                break
    return resolved


def _read_bx_file(filepath: str, usecols=None) -> pd.DataFrame:
    """Read semicolon-delimited Book-Crossing CSV directly or from inside a ZIP archive."""
    read_kwargs = dict(
        sep=";",
        encoding="latin-1",
        on_bad_lines="skip",
        engine="python",
        usecols=usecols,
    )
    if filepath.lower().endswith(".zip"):
        with zipfile.ZipFile(filepath, "r") as zf:
            csv_members = [
                name
                for name in zf.namelist()
                if not name.endswith("/")
                and "__MACOSX" not in name
                and not os.path.basename(name).startswith("._")
                and name.lower().endswith(".csv")
            ]
            target_member = (
                csv_members[0]
                if csv_members
                else [
                    name
                    for name in zf.namelist()
                    if not name.endswith("/") and "__MACOSX" not in name
                ][0]
            )
            with zf.open(target_member) as member_stream:
                return pd.read_csv(member_stream, **read_kwargs)
    return pd.read_csv(filepath, **read_kwargs)


# ---------------------------------------------------------------------------
# Memory-Efficient Data Loading & Cleaning Pipeline (Unchanged Logic)
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=1, show_spinner="Memuat dan membersihkan dataset Book-Crossing...")
def load_and_clean_data(
    source_key: tuple,
    books_path: str,
    users_path: str,
    ratings_path: str,
):
    """Load, clean, merge, and precompute EDA summaries with low RAM footprint."""
    _ = source_key

    books_raw = _read_bx_file(
        books_path,
        usecols=["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"],
    )
    users_raw = _read_bx_file(users_path)
    ratings_raw = _read_bx_file(ratings_path)

    stats = {
        "raw_books": int(len(books_raw)),
        "raw_users": int(len(users_raw)),
        "raw_ratings": int(len(ratings_raw)),
    }

    # --- 1. Clean BX-Users ---
    users = users_raw
    loc_str = users["Location"].astype(str).str.title()
    loc_split = loc_str.str.split(",", n=2, expand=True)
    users["City"] = loc_split[0].str.strip().str.title()
    users["State"] = loc_split[1].str.strip().str.title() if loc_split.shape[1] > 1 else ""
    users["Country"] = loc_split[2].str.strip().str.title() if loc_split.shape[1] > 2 else ""
    users.drop(columns=["Location"], inplace=True)
    del loc_str, loc_split

    stats["missing_age_before"] = int(users["Age"].isna().sum())
    age_num = pd.to_numeric(users["Age"], errors="coerce")
    stats["age_under_7"] = int((age_num < 7).sum())
    stats["age_over_100"] = int((age_num > 100).sum())
    valid_age_mask = age_num.notna() & (age_num >= 7) & (age_num <= 100)
    users["Age_Clean"] = np.where(valid_age_mask, age_num.fillna(0).astype(np.int16), -1)
    users["Age"] = np.where(valid_age_mask, users["Age_Clean"].astype(str), "UNKNOWN")
    stats["unknown_age_after"] = int((~valid_age_mask).sum())
    del age_num, valid_age_mask

    # --- 2. Clean BX-Books ---
    books = books_raw
    year_num = pd.to_numeric(books["Year-Of-Publication"], errors="coerce")
    stats["year_zero"] = int((year_num == 0).sum())
    stats["year_future"] = int((year_num > 2026).sum())
    stats["year_non_numeric"] = int(year_num.isna().sum())
    valid_year = year_num.notna() & (year_num > 0) & (year_num <= 2026)
    books["Year-Of-Publication"] = pd.Series(
        np.where(valid_year, year_num.fillna(0), np.nan), index=books.index
    ).astype("Int64")
    stats["year_nan_after"] = int((~valid_year).sum())
    del year_num, valid_year

    # Normalize ISBN casing (X vs x)
    isbn_series = books["ISBN"].astype(str)
    isbn_with_x = isbn_series[isbn_series.str.contains(r"[Xx]", na=False)]
    isbn_norm = isbn_with_x.str.upper()
    dup_mask = isbn_norm.duplicated(keep=False)
    stats["isbn_dup_rows"] = int(dup_mask.sum())
    stats["isbn_dup_groups"] = int(isbn_norm[dup_mask].nunique())
    del isbn_series, isbn_with_x, isbn_norm, dup_mask

    books["ISBN"] = books["ISBN"].astype(str).str.upper()
    ratings = ratings_raw
    ratings["ISBN"] = ratings["ISBN"].astype(str).str.upper()
    ratings["User-ID"] = pd.to_numeric(ratings["User-ID"], errors="coerce")
    ratings = ratings.dropna(subset=["User-ID"]).copy()
    ratings["User-ID"] = ratings["User-ID"].astype(np.int32)
    ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce").fillna(0).astype(np.int8)

    books = books.drop_duplicates(subset="ISBN", keep="first").reset_index(drop=True)
    stats["unique_books_after"] = int(books["ISBN"].nunique())

    # --- 3. Merge & Precompute EDA ---
    valid_isbns = set(books["ISBN"])
    valid_users = set(users["User-ID"])
    ratings_merged = ratings[
        ratings["ISBN"].isin(valid_isbns) & ratings["User-ID"].isin(valid_users)
    ].copy()
    del ratings, valid_isbns, valid_users

    stats["merged_rows"] = int(len(ratings_merged))
    explicit_mask = ratings_merged["Book-Rating"] > 0
    stats["explicit_rows"] = int(explicit_mask.sum())
    stats["implicit_rows"] = int((~explicit_mask).sum())

    user_age_map = users.set_index("User-ID")["Age_Clean"]
    user_country_map = users.set_index("User-ID")["Country"]
    book_title_map = books.set_index("ISBN")["Book-Title"]
    book_author_map = books.set_index("ISBN")["Book-Author"]

    ages_merged = ratings_merged["User-ID"].map(user_age_map)
    valid_ages = ages_merged[ages_merged > 0].astype(np.int16).to_numpy()
    young_adult_pct = (
        float(((valid_ages >= 20) & (valid_ages <= 40)).mean() * 100.0)
        if len(valid_ages)
        else 0.0
    )

    country_series = ratings_merged["User-ID"].map(user_country_map)
    country_counts_all = country_series.value_counts()
    top_countries = country_counts_all.head(10)
    total_country_interactions = int(country_counts_all.sum()) if len(country_counts_all) else 1
    top_country_pct = (
        float(top_countries.iloc[0] / total_country_interactions * 100.0)
        if len(top_countries)
        else 0.0
    )

    top_books = ratings_merged["ISBN"].map(book_title_map).value_counts().head(10)
    top_authors = ratings_merged["ISBN"].map(book_author_map).value_counts().head(10)

    explicit_ratings = ratings_merged.loc[
        explicit_mask, ["User-ID", "ISBN", "Book-Rating"]
    ].reset_index(drop=True)
    explicit_rating_counts = explicit_ratings["Book-Rating"].value_counts().sort_index()
    mode_rating = int(explicit_rating_counts.idxmax()) if len(explicit_rating_counts) else 8
    mode_rating_pct = (
        float(explicit_rating_counts.loc[mode_rating] / len(explicit_ratings) * 100.0)
        if len(explicit_ratings)
        else 0.0
    )
    high_rating_pct = (
        float((explicit_ratings["Book-Rating"] >= 7).mean() * 100.0)
        if len(explicit_ratings)
        else 0.0
    )

    preview_books = books.head(20).copy()
    preview_books["Year-Of-Publication"] = preview_books["Year-Of-Publication"].astype(str).replace("<NA>", "-")
    preview_users = users[["User-ID", "Age", "City", "State", "Country"]].head(20).copy()
    preview_explicit = explicit_ratings.head(20).merge(books, on="ISBN", how="left")
    preview_explicit["Year-Of-Publication"] = preview_explicit["Year-Of-Publication"].astype(str).replace("<NA>", "-")

    explicit_isbns = set(explicit_ratings["ISBN"].unique())
    books_lookup = books[books["ISBN"].isin(explicit_isbns)].copy()
    books_lookup["Year-Of-Publication"] = books_lookup["Year-Of-Publication"].astype(str).replace("<NA>", "-")

    eda_data = {
        "valid_ages": valid_ages,
        "median_age": int(np.median(valid_ages)) if len(valid_ages) else 0,
        "young_adult_pct": young_adult_pct,
        "top_countries": top_countries,
        "top_country_pct": top_country_pct,
        "top_books": top_books,
        "top_authors": top_authors,
        "explicit_rating_counts": explicit_rating_counts,
        "mean_explicit_rating": float(explicit_ratings["Book-Rating"].mean()),
        "mode_rating": mode_rating,
        "mode_rating_pct": mode_rating_pct,
        "high_rating_pct": high_rating_pct,
    }
    previews = {
        "books": preview_books,
        "users": preview_users,
        "explicit": preview_explicit,
    }

    del ratings_merged, users, books, user_age_map, user_country_map, book_title_map, book_author_map, ages_merged, country_series
    gc.collect()

    return books_lookup, explicit_ratings, eda_data, previews, stats


# ---------------------------------------------------------------------------
# SVD Modeling & Vectorized Top-N Recommendation Functions (Unchanged Logic)
# ---------------------------------------------------------------------------
@st.cache_resource(max_entries=1, show_spinner="Melatih model SVD Recommendation System...")
def train_svd_model(
    _explicit_ratings: pd.DataFrame,
    dataset_signature: tuple,
    n_factors: int,
    test_size: float,
    random_state: int = 42,
):
    """Train Surprise SVD on explicit ratings (1-10) and evaluate on hold-out split."""
    _ = dataset_signature
    reader = Reader(rating_scale=(1, 10))
    data_surprise = Dataset.load_from_df(
        _explicit_ratings[["User-ID", "ISBN", "Book-Rating"]],
        reader,
    )
    trainset, testset = train_test_split(
        data_surprise, test_size=test_size, random_state=random_state
    )
    model = SVD(n_factors=n_factors, random_state=random_state)
    model.fit(trainset)
    predictions = model.test(testset)
    rmse = float(accuracy.rmse(predictions, verbose=False))
    mae = float(accuracy.mae(predictions, verbose=False))

    del testset, predictions, data_surprise
    gc.collect()
    return model, rmse, mae


def get_top_n_recommendations_fast(
    model: SVD,
    user_id: int,
    books_lookup: pd.DataFrame,
    explicit_ratings: pd.DataFrame,
    n: int = 6,
) -> pd.DataFrame:
    """Vectorized Top-N SVD recommendation (instant & low memory)."""
    uid = int(user_id)
    trainset = model.trainset
    read_books = set(explicit_ratings.loc[explicit_ratings["User-ID"] == uid, "ISBN"].unique())

    n_items = trainset.n_items
    mu = trainset.global_mean

    try:
        u_inner = trainset.to_inner_uid(uid)
        scores = mu + model.bu[u_inner] + model.bi + np.dot(model.qi, model.pu[u_inner])
    except ValueError:
        scores = mu + model.bi

    scores = np.clip(scores, 1.0, 10.0)

    for isbn in read_books:
        try:
            i_inner = trainset.to_inner_iid(isbn)
            scores[i_inner] = -np.inf
        except ValueError:
            pass

    k = min(n, n_items)
    top_inner_idx = np.argpartition(scores, -k)[-k:]
    top_inner_idx = top_inner_idx[np.argsort(scores[top_inner_idx])[::-1]]

    top_rows = [
        (trainset.to_raw_iid(int(idx)), round(float(scores[idx]), 2))
        for idx in top_inner_idx
        if np.isfinite(scores[idx])
    ]

    top_df = pd.DataFrame(top_rows, columns=["ISBN", "Prediksi Rating"])
    rekomendasi = top_df.merge(books_lookup, on="ISBN", how="left")
    return rekomendasi


# ---------------------------------------------------------------------------
# HTML Rendering Helpers (Zero-Indent Safe against Markdown Code-Block Bug)
# ---------------------------------------------------------------------------
def render_brown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a warm-brown themed HTML table matching the dashboard."""
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cell_txt = f"{val:.4f}" if abs(val) < 10 else f"{val:,.2f}"
            else:
                cell_txt = html.escape(str(val))
            cells.append(f"<td>{cell_txt}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")
    return _clean_html(f"""
    <div class="brown-table-wrap">
    <table class="brown-table">
    <thead><tr>{headers}</tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
    </table>
    </div>
    """)


def render_top3_book_cards(recs_top3: pd.DataFrame) -> str:
    """Render Top-3 recommended books as clean horizontal book-styled cards."""
    cards = ['<div class="top3-grid">']
    for rank_idx, (_, row) in enumerate(recs_top3.iterrows(), start=1):
        delay = rank_idx * 0.08
        title = html.escape(str(row.get("Book-Title", "Unknown Title")))
        author = html.escape(str(row.get("Book-Author", "Unknown Author")))
        publisher = html.escape(str(row.get("Publisher", "-")))
        year = html.escape(str(row.get("Year-Of-Publication", "-")))
        isbn = html.escape(str(row.get("ISBN", "-")))
        score = float(row.get("Prediksi Rating", 0.0))
        pct = max(0.0, min(100.0, (score / 10.0) * 100.0))

        card_block = _clean_html(f"""
        <div class="book-hcard" style="animation-delay: {delay:.2f}s;">
        <div>
        <div class="book-hcard-top">
        <span class="book-rank-pill">Peringkat #{rank_idx}</span>
        <span class="book-year-tag">{year}</span>
        </div>
        <div class="book-hcard-title" title="{title}">{title}</div>
        <div class="book-hcard-author">{author}</div>
        <div class="book-hcard-meta">{publisher} | ISBN {isbn}</div>
        </div>
        <div class="score-footer">
        <div class="score-line">
        <span class="score-caption">Prediksi Rating SVD</span>
        <span class="score-val">{score:.2f} / 10</span>
        </div>
        <div class="score-track">
        <div class="score-fill" style="--target-w: {pct:.1f}%; width: {pct:.1f}%;"></div>
        </div>
        </div>
        </div>
        """)
        cards.append(card_block)
    cards.append("</div>")
    return "\n".join(cards)


def _author_portrait_html(name: str, initials: str) -> str:
    url = AUTHOR_PHOTO_URLS.get(name, "")
    safe_name = html.escape(name)
    safe_init = html.escape(initials)
    if url:
        return _clean_html(f"""
        <img class="author-avatar" src="{url}" alt="{safe_name}" title="{safe_name}" onerror="this.style.display='none';this.nextElementSibling.style.display='flex';" />
        <div class="author-fallback" title="{safe_name}">{safe_init}</div>
        """)
    return f'<div class="author-fallback" style="display:flex;" title="{safe_name}">{safe_init}</div>'


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
paths = resolve_dataset_paths([BASE_DIR, ".", os.path.join(BASE_DIR, "data")])

st.sidebar.markdown(
    _clean_html(f"""
    <div style="display:flex; align-items:center; gap:0.75rem; padding:0.25rem 0 0.85rem 0;">
    {SIDEBAR_LOGO_SVG}
    <div>
    <div style="font-family:'Metamorphous', Georgia, serif; font-size:1.1rem; color:#FDF9F3; line-height:1.2;">Book-Crossing SVD</div>
    <div style="font-size:0.82rem; color:#DFCBB5; margin-top:0.15rem;">Baiq Bening Rahmadiani (5003241094)</div>
    </div>
    </div>
    """),
    unsafe_allow_html=True,
)

all_found = all(paths.values())
if all_found:
    st.sidebar.markdown(
        _clean_html(f"""
        <div class="sidebar-status-box">
        <div style="font-weight:700; color:#FFD1A1; margin-bottom:0.35rem;">Status Dataset: Tersedia</div>
        <div>• {html.escape(os.path.basename(paths['books']))}</div>
        <div>• {html.escape(os.path.basename(paths['users']))}</div>
        <div>• {html.escape(os.path.basename(paths['ratings']))}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )
else:
    missing_names = [k for k, v in paths.items() if not v]
    st.sidebar.error(f"File dataset belum ditemukan pada repository: {', '.join(missing_names)}")

st.sidebar.markdown("### Parameter Model SVD")
n_factors = st.sidebar.slider(
    "Jumlah Faktor Laten (n_factors)",
    min_value=10,
    max_value=150,
    value=50,
    step=10,
    help="Dimensi representasi laten pada dekomposisi matriks SVD (nilai standar notebook: 50).",
)
test_size = st.sidebar.slider(
    "Proporsi Data Uji (Test Split)",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05,
    help="Persentase data rating eksplisit yang disisihkan untuk evaluasi Hold-Out (nilai standar: 20%).",
)
st.sidebar.caption(
    "Dataset dan model disimpan pada cache server agar perpindahan tab tetap ringan pada Streamlit Community Cloud."
)

# ---------------------------------------------------------------------------
# Full-Width Header
# ---------------------------------------------------------------------------
st.markdown(
    _clean_html(f"""
    <div class="full-header">
    <div class="header-inner">
    <div class="header-brand">
    {LOGO_BOOK_SVG}
    <div>
    <div class="header-tag">Tugas W10 DMV K | Collaborative Filtering (SVD)</div>
    <h1 class="header-title">Book-Crossing Recommendation System</h1>
    <p class="header-desc">Dashboard analisis dataset Book-Crossing dan pemodelan sistem rekomendasi buku berbasis Singular Value Decomposition (SVD). Disusun oleh Baiq Bening Rahmadiani (5003241094).</p>
    </div>
    </div>
    </div>
    </div>
    """),
    unsafe_allow_html=True,
)

if not all_found:
    st.warning(
        "Pastikan file BX-Books.zip, BX-Users.zip, dan BX-Book-Ratings.zip berada di folder root repository yang sama dengan app.py."
    )
    st.stop()

source_key = (
    "repo_zip",
    os.path.abspath(paths["books"]), os.path.getsize(paths["books"]),
    os.path.abspath(paths["users"]), os.path.getsize(paths["users"]),
    os.path.abspath(paths["ratings"]), os.path.getsize(paths["ratings"]),
)

# Load Data & Train SVD Model (cached)
books_lookup, explicit_ratings, eda_data, previews, stats = load_and_clean_data(
    source_key, paths["books"], paths["users"], paths["ratings"]
)

dataset_sig = (source_key, stats["explicit_rows"], stats["unique_books_after"])
model_svd, test_rmse, test_mae = train_svd_model(
    explicit_ratings,
    dataset_signature=dataset_sig,
    n_factors=n_factors,
    test_size=test_size,
    random_state=42,
)

# ---------------------------------------------------------------------------
# Header KPI Strip (White to #FFD1A1 Gradient + Consistent SVG Icons)
# ---------------------------------------------------------------------------
st.markdown(
    _clean_html(f"""
    <div class="kpi-grid">
    <div class="kpi-card">
    <div class="kpi-top">
    <span class="kpi-label">Unique Books (Cleaned)</span>
    <span class="kpi-icon-wrap">{ICON_BOOK}</span>
    </div>
    <div class="kpi-value">{stats['unique_books_after']:,}</div>
    <div class="kpi-sub">Tersaring dari {stats['raw_books']:,} entri katalog awal</div>
    </div>
    <div class="kpi-card">
    <div class="kpi-top">
    <span class="kpi-label">Total Readers (Users)</span>
    <span class="kpi-icon-wrap">{ICON_USERS}</span>
    </div>
    <div class="kpi-value">{stats['raw_users']:,}</div>
    <div class="kpi-sub">Median usia pembaca valid: {eda_data['median_age']} tahun</div>
    </div>
    <div class="kpi-card">
    <div class="kpi-top">
    <span class="kpi-label">Explicit Ratings (1-10)</span>
    <span class="kpi-icon-wrap">{ICON_STAR}</span>
    </div>
    <div class="kpi-value">{stats['explicit_rows']:,}</div>
    <div class="kpi-sub">Rata-rata skor rating: {eda_data['mean_explicit_rating']:.2f} dari 10</div>
    </div>
    <div class="kpi-card">
    <div class="kpi-top">
    <span class="kpi-label">SVD Hold-Out RMSE</span>
    <span class="kpi-icon-wrap">{ICON_RMSE}</span>
    </div>
    <div class="kpi-value">{test_rmse:.4f}</div>
    <div class="kpi-sub">MAE: {test_mae:.4f} ({n_factors} faktor laten)</div>
    </div>
    </div>
    """),
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs (Rounded, Soft Opacity, Academic Order)
# ---------------------------------------------------------------------------
tab_overview, tab_eda, tab_rec, tab_eval = st.tabs(
    [
        "Overview & Cleaning",
        "Exploratory Data Analysis",
        "Recommendations",
        "Model Evaluation",
    ]
)

# ===========================================================================
# TAB 1: Overview & Cleaning
# ===========================================================================
with tab_overview:
    st.markdown('<div class="sec-title">Ringkasan Data Cleaning dan Penggabungan Dataset</div>', unsafe_allow_html=True)

    st.markdown(
        _clean_html(f"""
        <div class="pipeline-grid">
        <div class="pipeline-box">
        <div class="pipeline-step-label">Tahap 1: Raw Ratings</div>
        <div class="pipeline-step-val">{stats['raw_ratings']:,}</div>
        <div class="pipeline-step-desc">Total interaksi awal pada BX-Book-Ratings</div>
        </div>
        <div class="pipeline-box">
        <div class="pipeline-step-label">Tahap 2: Inner Merge</div>
        <div class="pipeline-step-val">{stats['merged_rows']:,}</div>
        <div class="pipeline-step-desc">Interaksi valid dengan ISBN dan User-ID terdaftar</div>
        </div>
        <div class="pipeline-box">
        <div class="pipeline-step-label">Tahap 3: Implicit (0)</div>
        <div class="pipeline-step-val">{stats['implicit_rows']:,}</div>
        <div class="pipeline-step-desc">Interaksi tanpa skor rating, dipisahkan dari SVD</div>
        </div>
        <div class="pipeline-box">
        <div class="pipeline-step-label">Tahap 4: Explicit (1-10)</div>
        <div class="pipeline-step-val">{stats['explicit_rows']:,}</div>
        <div class="pipeline-step-desc">Data rating eksplisit untuk pelatihan SVD</div>
        </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    col_u, col_b = st.columns(2)
    with col_u:
        st.markdown(
            _clean_html(f"""
            <div class="audit-card">
            <div class="audit-head">{ICON_AUDIT_USER}<span>Audit Cleaning BX-Users</span></div>
            <ul>
            <li>Kolom <code>Location</code> dipisahkan menjadi <code>City</code>, <code>State</code>, dan <code>Country</code> dengan format kapitalisasi seragam dan pembersihan spasi.</li>
            <li>Jumlah nilai <code>Age</code> kosong sebelum pembersihan: <strong>{stats['missing_age_before']:,}</strong> pengguna.</li>
            <li>Anomali usia di bawah 7 tahun: <strong>{stats['age_under_7']:,}</strong> baris; usia di atas 100 tahun: <strong>{stats['age_over_100']:,}</strong> baris.</li>
            <li>Total nilai <code>Age</code> yang distandardisasi menjadi <code>UNKNOWN</code>: <strong>{stats['unknown_age_after']:,}</strong> pengguna.</li>
            </ul>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            _clean_html(f"""
            <div class="audit-card">
            <div class="audit-head">{ICON_AUDIT_BOOK}<span>Audit Cleaning BX-Books dan ISBN</span></div>
            <ul>
            <li>Tahun terbit bernilai <code>0</code>: <strong>{stats['year_zero']:,}</strong> baris; tahun di atas <code>2026</code>: <strong>{stats['year_future']:,}</strong> baris; nilai non-numerik: <strong>{stats['year_non_numeric']:,}</strong> baris.</li>
            <li>Total anomali <code>Year-Of-Publication</code> yang diubah menjadi <code>NaN</code> (tipe <code>Int64</code>): <strong>{stats['year_nan_after']:,}</strong> buku.</li>
            <li>Perbedaan kapitalisasi <code>ISBN</code> (huruf <code>X</code> vs <code>x</code>) ditemukan pada <strong>{stats['isbn_dup_rows']:,}</strong> baris (<strong>{stats['isbn_dup_groups']:,}</strong> kelompok duplikat), lalu dinormalisasi ke huruf besar dan dideduplikasi.</li>
            </ul>
            </div>
            """),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sub-title" style="margin-top:1.4rem;">PREVIEW</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.tabs(["Books", "Users", "Merged Ratings (Explicit)"])
    with p1:
        st.markdown(render_brown_table(previews["books"]), unsafe_allow_html=True)
    with p2:
        st.markdown(render_brown_table(previews["users"]), unsafe_allow_html=True)
    with p3:
        st.markdown(render_brown_table(previews["explicit"]), unsafe_allow_html=True)


# ===========================================================================
# TAB 2: Exploratory Data Analysis & Key Insights
# ===========================================================================
with tab_eda:
    st.markdown('<div class="sec-title">Exploratory Data Analysis dan Temuan Utama</div>', unsafe_allow_html=True)

    # Compute exact figures for the 5-card EDA KPI Summary
    top_countries = eda_data["top_countries"]
    top_books = eda_data["top_books"]
    top_authors = eda_data["top_authors"]

    c_names = list(top_countries.index)
    top_country_1 = str(c_names[0]) if len(c_names) > 0 else "Usa"
    top_country_count = int(top_countries.iloc[0]) if len(top_countries) > 0 else 0
    top_country_2 = str(c_names[1]) if len(c_names) > 1 else "Canada"
    top_country_3 = str(c_names[2]) if len(c_names) > 2 else "United Kingdom"

    top_book_title = str(top_books.index[0]) if len(top_books) > 0 else "Wild Animus"
    top_book_count = int(top_books.iloc[0]) if len(top_books) > 0 else 0

    auth_names = list(top_authors.index)
    auth_1 = str(auth_names[0]) if len(auth_names) > 0 else "Stephen King"
    auth_1_cnt = int(top_authors.iloc[0]) if len(top_authors) > 0 else 0
    auth_2 = str(auth_names[1]) if len(auth_names) > 1 else "Nora Roberts"
    auth_2_cnt = int(top_authors.iloc[1]) if len(top_authors) > 1 else 0

    mode_rating = eda_data["mode_rating"]
    mode_rating_pct = eda_data["mode_rating_pct"]

    # A. 5-Card KPI Summary Panel (Warm Brown with Thin Gold Dividers, No Numbering)
    st.markdown(
        _clean_html(f"""
        <div class="eda-summary-panel">
        <div class="eda-summary-header">Ringkasan Temuan Utama EDA</div>
        <div class="eda-summary-sub">Lima pola utama demografi pembaca, popularitas katalog, dan distribusi skor pada dataset Book-Crossing.</div>
        <div class="eda-kpi-grid">

        <div class="eda-kpi-item">
        <div class="eda-kpi-title">Distribusi Umur Pembaca</div>
        <div class="eda-kpi-visual">{ILLUST_YOUNG_ADULT}</div>
        <div>
        <div class="eda-kpi-stat">{eda_data['young_adult_pct']:.1f}%</div>
        <div class="eda-kpi-note">Interaksi didominasi kelompok dewasa muda usia 20-40 tahun (median {eda_data['median_age']} tahun).</div>
        </div>
        </div>

        <div class="eda-kpi-item">
        <div class="eda-kpi-title">Top Negara Pembaca</div>
        <div class="eda-kpi-visual">{ILLUST_US_FLAG}</div>
        <div>
        <div class="eda-kpi-stat">USA ({eda_data['top_country_pct']:.1f}%)</div>
        <div class="eda-kpi-note">{top_country_count:,} interaksi berasal dari {html.escape(top_country_1.upper())}, diikuti oleh {html.escape(top_country_2)} dan {html.escape(top_country_3)}.</div>
        </div>
        </div>

        <div class="eda-kpi-item">
        <div class="eda-kpi-title">Buku Paling Populer</div>
        <div class="eda-kpi-visual">{ILLUST_WILD_ANIMUS}</div>
        <div>
        <span class="tagline-pill">Fiksi Tertinggi</span>
        <div class="eda-kpi-stat" style="font-size:1.15rem;">{html.escape(top_book_title)}</div>
        <div class="eda-kpi-note">Mencatat {top_book_count:,} interaksi pembaca, tertinggi di seluruh katalog.</div>
        </div>
        </div>

        <div class="eda-kpi-item">
        <div class="eda-kpi-title">Top Authors by Reader Interaction</div>
        <div class="eda-kpi-visual">
        <div class="author-portraits">
        {_author_portrait_html("Stephen King", "SK")}
        {_author_portrait_html("Nora Roberts", "NR")}
        </div>
        </div>
        <div>
        <div class="eda-kpi-stat" style="font-size:1.08rem;">{html.escape(auth_1)}</div>
        <div class="eda-kpi-note">{auth_1_cnt:,} interaksi, diikuti {html.escape(auth_2)} ({auth_2_cnt:,} interaksi).</div>
        </div>
        </div>

        <div class="eda-kpi-item">
        <div class="eda-kpi-title">Distribusi Rating Eksplisit</div>
        <div class="eda-kpi-visual">{_star_rating_svg(mode_rating)}</div>
        <div>
        <div class="eda-kpi-stat">Modus: {mode_rating} / 10</div>
        <div class="eda-kpi-note">Skor {mode_rating} mencakup {mode_rating_pct:.1f}% rating eksplisit; {eda_data['high_rating_pct']:.1f}% bernilai 7 ke atas.</div>
        </div>
        </div>

        </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # 1. Age Distribution
    st.markdown('<div class="sub-title">Demografi Pembaca: Distribusi Umur</div>', unsafe_allow_html=True)
    fig1, ax1 = plt.subplots(figsize=(10, 3.8))
    sns.histplot(eda_data["valid_ages"], bins=30, kde=True, color="#7C2D36", edgecolor="#FAF6F0", alpha=0.84, ax=ax1)
    ax1.set_title("Distribusi Umur Pembaca Book-Crossing", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Umur (Tahun)")
    ax1.set_ylabel("Jumlah Interaksi")
    sns.despine(ax=ax1)
    st.pyplot(fig1)
    plt.close(fig1)
    st.markdown(
        _clean_html(f"""
        <div class="insight-callout">
        <div class="insight-eyebrow">Key Insight</div>
        <div class="insight-headline">Kelompok Dewasa Muda (20-40 Tahun) Menyumbang {eda_data['young_adult_pct']:.1f}% Interaksi Valid</div>
        <p class="insight-body">Sebaran usia pembaca memuncak pada rentang 20 hingga 40 tahun dengan median {eda_data['median_age']} tahun, lalu menurun secara bertahap pada usia di atas 45 tahun. Pola ini menunjukkan basis pengguna utama didominasi pembaca usia produktif.</p>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # 2 & 5 Side by Side
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown('<div class="sub-title">Top 10 Negara dengan Pembaca Terbanyak</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6.2, 4.2))
        sns.barplot(
            x=top_countries.values,
            y=top_countries.index,
            hue=top_countries.index,
            palette=sns.color_palette("blend:#5B1E25,#C8923A", n_colors=len(top_countries)),
            legend=False,
            ax=ax2,
        )
        ax2.set_title("Top 10 Negara dengan Interaksi Tertinggi", fontsize=11.5, fontweight="bold", pad=10)
        ax2.set_xlabel("Total Interaksi")
        ax2.set_ylabel("")
        ax2.tick_params(axis="x", rotation=35)
        sns.despine(ax=ax2)
        st.pyplot(fig2)
        plt.close(fig2)
        st.markdown(
            _clean_html(f"""
            <div class="insight-callout">
            <div class="insight-eyebrow">Key Insight</div>
            <div class="insight-headline">Amerika Serikat Mendominasi {eda_data['top_country_pct']:.1f}% dari Seluruh Interaksi</div>
            <p class="insight-body">{html.escape(top_country_1.upper())} mencatat {top_country_count:,} interaksi, jauh melampaui {html.escape(top_country_2)} dan {html.escape(top_country_3)}. Konsentrasi geografis ini menjelaskan dominasi katalog buku berbahasa Inggris dalam dataset.</p>
            </div>
            """),
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown('<div class="sub-title">Distribusi Rating Eksplisit (Skala 1-10)</div>', unsafe_allow_html=True)
        rating_counts = eda_data["explicit_rating_counts"]
        fig5, ax5 = plt.subplots(figsize=(6.2, 4.2))
        sns.barplot(
            x=rating_counts.index.astype(str),
            y=rating_counts.values,
            hue=rating_counts.index.astype(str),
            palette=sns.color_palette("blend:#DFC29B,#7C2D36", n_colors=len(rating_counts)),
            legend=False,
            ax=ax5,
        )
        ax5.set_title("Distribusi Explicit Ratings (1-10)", fontsize=11.5, fontweight="bold", pad=10)
        ax5.set_xlabel("Skor Rating")
        ax5.set_ylabel("Jumlah")
        sns.despine(ax=ax5)
        st.pyplot(fig5)
        plt.close(fig5)
        st.markdown(
            _clean_html(f"""
            <div class="insight-callout">
            <div class="insight-eyebrow">Key Insight</div>
            <div class="insight-headline">Kecenderungan Rating Positif dengan Modus pada Skor {mode_rating}</div>
            <p class="insight-body">Sebanyak {eda_data['high_rating_pct']:.1f}% rating eksplisit berada pada rentang 7 hingga 10 dengan rata-rata {eda_data['mean_explicit_rating']:.2f}. Pembaca cenderung lebih sering memberikan penilaian ketika menyukai buku yang dibaca.</p>
            </div>
            """),
            unsafe_allow_html=True,
        )

    # 3 & 4 Side by Side
    col_b3, col_b4 = st.columns(2)
    with col_b3:
        st.markdown('<div class="sub-title">Top 10 Buku Paling Populer</div>', unsafe_allow_html=True)
        short_titles = [t if len(str(t)) <= 36 else str(t)[:33] + "..." for t in top_books.index]
        fig3, ax3 = plt.subplots(figsize=(6.2, 4.6))
        sns.barplot(
            x=top_books.values,
            y=short_titles,
            hue=short_titles,
            palette=sns.color_palette("blend:#3E5C4E,#A7C4B5", n_colors=len(top_books)),
            legend=False,
            ax=ax3,
        )
        ax3.set_title("Top 10 Buku Paling Populer", fontsize=11.5, fontweight="bold", pad=10)
        ax3.set_xlabel("Jumlah Interaksi")
        ax3.set_ylabel("")
        ax3.tick_params(axis="y", labelsize=8.8)
        sns.despine(ax=ax3)
        st.pyplot(fig3)
        plt.close(fig3)
        st.markdown(
            _clean_html(f"""
            <div class="insight-callout">
            <div class="insight-eyebrow">Key Insight</div>
            <div class="insight-headline">{html.escape(top_book_title)} Menempati Peringkat Pertama ({top_book_count:,} Interaksi)</div>
            <p class="insight-body">Interaksi katalog terpusat pada beberapa novel fiksi populer. Penggunaan SVD membantu menyeimbangkan popularitas dengan preferensi unik tiap pembaca agar rekomendasi lebih personal.</p>
            </div>
            """),
            unsafe_allow_html=True,
        )

    with col_b4:
        st.markdown('<div class="sub-title">Top 10 Penulis dengan Interaksi Terbanyak</div>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(6.2, 4.6))
        sns.barplot(
            x=top_authors.values,
            y=top_authors.index,
            hue=top_authors.index,
            palette=sns.color_palette("blend:#7C2D36,#D99B52", n_colors=len(top_authors)),
            legend=False,
            ax=ax4,
        )
        ax4.set_title("Top 10 Penulis dengan Interaksi Terbanyak", fontsize=11.5, fontweight="bold", pad=10)
        ax4.set_xlabel("Total Interaksi")
        ax4.set_ylabel("")
        ax4.tick_params(axis="y", labelsize=9)
        sns.despine(ax=ax4)
        st.pyplot(fig4)
        plt.close(fig4)
        st.markdown(
            _clean_html(f"""
            <div class="insight-callout">
            <div class="insight-eyebrow">Key Insight</div>
            <div class="insight-headline">{html.escape(auth_1)} dan {html.escape(auth_2)} Memimpin Total Interaksi</div>
            <p class="insight-body">{html.escape(auth_1)} mencatat {auth_1_cnt:,} interaksi dan {html.escape(auth_2)} mencatat {auth_2_cnt:,} interaksi. Penulis dengan katalog karya yang luas memperoleh keterlibatan berulang dari pembaca yang sama.</p>
            </div>
            """),
            unsafe_allow_html=True,
        )


# ===========================================================================
# TAB 3: Recommendations (Dual Feature Selector + Fixed Top-3 Cards & Table 4-6)
# ===========================================================================
with tab_rec:
    st.markdown('<div class="sec-title">Sistem Rekomendasi dan Prediksi Rating (SVD)</div>', unsafe_allow_html=True)

    if "rec_feature_mode" not in st.session_state:
        st.session_state["rec_feature_mode"] = "recommendations"

    # A. Two Balanced Feature Selector Cards at the Top of Tab 3
    f_col1, f_col2 = st.columns(2)
    is_rec_mode = st.session_state["rec_feature_mode"] == "recommendations"

    with f_col1:
        active_cls = "mode-card mode-card-active" if is_rec_mode else "mode-card"
        st.markdown(
            _clean_html(f"""
            <div class="{active_cls}">
            <div class="mode-card-title">Book Recommendations</div>
            <p class="mode-card-desc">Menghasilkan daftar rekomendasi buku terbaik untuk seorang pembaca berdasarkan pola interaksi historisnya pada model SVD.</p>
            </div>
            """),
            unsafe_allow_html=True,
        )
        if st.button(
            "Gunakan Book Recommendations",
            key="btn_mode_rec",
            type="primary" if is_rec_mode else "secondary",
            use_container_width=True,
        ):
            st.session_state["rec_feature_mode"] = "recommendations"
            st.rerun()

    with f_col2:
        active_cls = "mode-card mode-card-active" if not is_rec_mode else "mode-card"
        st.markdown(
            _clean_html(f"""
            <div class="{active_cls}">
            <div class="mode-card-title">Rating Prediction</div>
            <p class="mode-card-desc">Memperkirakan skor rating (skala 1-10) yang kemungkinan diberikan oleh User-ID tertentu terhadap satu buku berdasarkan ISBN.</p>
            </div>
            """),
            unsafe_allow_html=True,
        )
        if st.button(
            "Gunakan Rating Prediction",
            key="btn_mode_pred",
            type="primary" if not is_rec_mode else "secondary",
            use_container_width=True,
        ):
            st.session_state["rec_feature_mode"] = "prediction"
            st.rerun()

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    default_user = int(explicit_ratings["User-ID"].iloc[0])
    active_users = [int(u) for u in explicit_ratings["User-ID"].value_counts().head(200).index.tolist()]
    if default_user not in active_users:
        active_users.insert(0, default_user)

    # --- MODE 1: BOOK RECOMMENDATIONS ---
    if st.session_state["rec_feature_mode"] == "recommendations":
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1.2])
        with col_ctrl1:
            selected_user = st.selectbox(
                "Pilih User-ID aktif (atau sampel default notebook):",
                options=active_users,
                index=active_users.index(default_user),
            )
        with col_ctrl2:
            custom_user_str = st.text_input(
                "Atau masukkan User-ID secara manual:",
                value="",
                placeholder=f"Contoh: {default_user}",
            )
        with col_ctrl3:
            top_n = st.slider("Jumlah Rekomendasi (Top-N)", min_value=3, max_value=15, value=6)

        target_user = int(selected_user)
        if custom_user_str.strip():
            try:
                target_user = int(custom_user_str.strip())
            except ValueError:
                st.warning("User-ID harus berupa bilangan bulat. Sistem kembali menggunakan User-ID terpilih.")

        user_history = (
            explicit_ratings[explicit_ratings["User-ID"] == target_user]
            .merge(books_lookup[["ISBN", "Book-Title", "Book-Author"]], on="ISBN", how="left")
            .sort_values(by="Book-Rating", ascending=False)[["ISBN", "Book-Title", "Book-Author", "Book-Rating"]]
        )

        with st.expander(f"Riwayat Rating Eksplisit Reader #{target_user} ({len(user_history)} buku)", expanded=False):
            if user_history.empty:
                st.write("Belum ditemukan riwayat rating eksplisit untuk User-ID ini (kondisi cold-start).")
            else:
                st.markdown(render_brown_table(user_history.head(30)), unsafe_allow_html=True)

        recs = get_top_n_recommendations_fast(
            model=model_svd,
            user_id=target_user,
            books_lookup=books_lookup,
            explicit_ratings=explicit_ratings,
            n=top_n,
        )

        st.markdown(
            f'<div class="sub-title">Curated Top-{top_n} Picks for Reader #{target_user}</div>',
            unsafe_allow_html=True,
        )

        # Top 3 as horizontal book-styled cards
        recs_top3 = recs.head(3).reset_index(drop=True)
        st.markdown(render_top3_book_cards(recs_top3), unsafe_allow_html=True)

        # Ranks 4 to N in a compact warm-brown table
        if len(recs) > 3:
            recs_rest = recs.iloc[3:].copy().reset_index(drop=True)
            recs_rest.insert(0, "Peringkat", [f"#{i}" for i in range(4, 4 + len(recs_rest))])
            table_cols = [
                c
                for c in ["Peringkat", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher", "ISBN", "Prediksi Rating"]
                if c in recs_rest.columns
            ]
            end_rank = 3 + len(recs_rest)
            st.markdown(
                f'<div class="sub-title">Rekomendasi Peringkat 4-{end_rank}</div>',
                unsafe_allow_html=True,
            )
            recs_rest_display = recs_rest[table_cols].rename(
                columns={
                    "Book-Title": "Judul Buku",
                    "Book-Author": "Penulis",
                    "Year-Of-Publication": "Tahun",
                    "Publisher": "Penerbit",
                    "Prediksi Rating": "Prediksi Rating",
                }
            )
            recs_rest_display["Prediksi Rating"] = recs_rest_display["Prediksi Rating"].map(lambda x: f"{float(x):.2f} / 10")
            st.markdown(render_brown_table(recs_rest_display), unsafe_allow_html=True)

    # --- MODE 2: RATING PREDICTION ---
    else:
        st.markdown('<div class="sub-title">Simulasi Prediksi Rating Tunggal</div>', unsafe_allow_html=True)
        st.write(
            "Masukkan kombinasi User-ID dan ISBN buku untuk melihat estimasi skor rating yang dihasilkan oleh model SVD dibandingkan dengan rating aktual (jika tersedia)."
        )
        default_isbn = str(explicit_ratings["ISBN"].iloc[0])
        sim_col1, sim_col2, sim_col3 = st.columns([2, 2, 1.2])
        with sim_col1:
            sim_user = st.number_input("User-ID", value=default_user, step=1)
        with sim_col2:
            sim_isbn = st.text_input("Book ISBN", value=default_isbn).strip().upper()
        with sim_col3:
            st.markdown("<div style='height:1.8rem;'></div>", unsafe_allow_html=True)
            run_pred = st.button("Hitung Prediksi Rating", type="primary", use_container_width=True)

        if run_pred:
            pred = model_svd.predict(uid=int(sim_user), iid=sim_isbn)
            actual_match = explicit_ratings[
                (explicit_ratings["User-ID"] == int(sim_user)) & (explicit_ratings["ISBN"] == sim_isbn)
            ]
            book_match = books_lookup[books_lookup["ISBN"] == sim_isbn]
            book_title = html.escape(str(book_match["Book-Title"].iloc[0])) if not book_match.empty else "Judul tidak ditemukan di katalog eksplisit"
            book_author = html.escape(str(book_match["Book-Author"].iloc[0])) if not book_match.empty else "-"
            book_year = html.escape(str(book_match["Year-Of-Publication"].iloc[0])) if not book_match.empty else "-"

            if not actual_match.empty:
                actual_num = int(actual_match["Book-Rating"].iloc[0])
                actual_val = f"{actual_num} / 10"
                diff_note = f"Selisih absolut terhadap rating aktual: {abs(pred.est - actual_num):.2f} poin."
            else:
                actual_val = "Belum dirating"
                diff_note = "Buku ini belum pernah diberi rating eksplisit oleh pengguna tersebut, sehingga prediksi merupakan estimasi pada item baru."

            st.markdown(
                _clean_html(f"""
                <div class="pred-result-box">
                <div style="font-size:0.84rem; text-transform:uppercase; letter-spacing:0.07em; color:#65564C; font-weight:700;">Hasil Prediksi Model SVD | User #{int(sim_user)}</div>
                <div style="font-family:'Metamorphous', Georgia, serif; font-size:1.22rem; color:#2B1E1A; margin:0.35rem 0 0.2rem 0;">{book_title}</div>
                <div style="font-size:0.95rem; color:#7C2D36; font-weight:700; margin-bottom:0.9rem;">{book_author} ({book_year}) | ISBN {html.escape(sim_isbn)}</div>
                <div style="display:flex; gap:2.5rem; flex-wrap:wrap; margin-bottom:0.65rem;">
                <div>
                <div style="font-size:0.8rem; color:#65564C; text-transform:uppercase; font-weight:700;">Predicted Rating</div>
                <div style="font-family:'Castoro Titling', Georgia, serif; font-size:1.8rem; color:#7C2D36;">{pred.est:.2f} / 10</div>
                </div>
                <div>
                <div style="font-size:0.8rem; color:#65564C; text-transform:uppercase; font-weight:700;">Actual Rating</div>
                <div style="font-family:'Castoro Titling', Georgia, serif; font-size:1.8rem; color:#3E5C4E;">{actual_val}</div>
                </div>
                </div>
                <div style="font-size:0.94rem; color:#4A3930;">{diff_note}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 4: Model Evaluation & Academic Interpretation
# ===========================================================================
with tab_eval:
    st.markdown('<div class="sec-title">Evaluasi Model dan Validasi Silang (5-Fold CV)</div>', unsafe_allow_html=True)

    train_pct = int(round((1 - test_size) * 100))
    test_pct = int(round(test_size * 100))
    st.markdown(
        f'<div class="sub-title">Evaluasi Hold-Out Test Split ({train_pct}% Data Latih / {test_pct}% Data Uji)</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        _clean_html(f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(3, minmax(0, 1fr));">
        <div class="kpi-card">
        <div class="kpi-top">
        <span class="kpi-label">SVD Hold-Out RMSE</span>
        <span class="kpi-icon-wrap">{ICON_RMSE}</span>
        </div>
        <div class="kpi-value">{test_rmse:.4f}</div>
        <div class="kpi-sub">Root Mean Squared Error (skala 1-10)</div>
        </div>
        <div class="kpi-card">
        <div class="kpi-top">
        <span class="kpi-label">Hold-Out MAE</span>
        <span class="kpi-icon-wrap">{ICON_STAR}</span>
        </div>
        <div class="kpi-value">{test_mae:.4f}</div>
        <div class="kpi-sub">Mean Absolute Error (skala 1-10)</div>
        </div>
        <div class="kpi-card">
        <div class="kpi-top">
        <span class="kpi-label">Latent Factors</span>
        <span class="kpi-icon-wrap">{ICON_BOOK}</span>
        </div>
        <div class="kpi-value">{n_factors}</div>
        <div class="kpi-sub">Konfigurasi SVD (random_state = 42)</div>
        </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # Academic Interpretation of Hold-Out RMSE & MAE
    st.markdown(
        _clean_html(f"""
        <div class="eval-explain-card">
        <div class="eval-explain-title">Interpretasi Metrik Evaluasi Hold-Out</div>
        <p><strong>1. SVD Hold-Out RMSE ({test_rmse:.4f}):</strong> Root Mean Squared Error (RMSE) mengukur akar dari rata-rata kuadrat selisih antara rating yang diprediksi model dan rating aktual pada data uji yang tidak dilibatkan saat pelatihan. Metrik ini umum digunakan pada sistem rekomendasi karena memberikan penalti lebih besar terhadap kesalahan prediksi yang meleset jauh. Semakin kecil nilai RMSE mendekati 0, semakin dekat prediksi model dengan penilaian asli pembaca. Pada skala rating 1 hingga 10, nilai <strong>{test_rmse:.4f}</strong> menunjukkan bahwa rata-rata simpangan kesalahan prediksi berada di kisaran 1,6 poin. Dalam konteks data interaksi buku yang bersifat jarang (sparse), tingkat kesalahan ini tergolong wajar untuk membedakan buku yang cenderung disukai dari yang kurang diminati, meskipun masih menyisakan ruang perbaikan untuk prediksi skor yang sangat presisi.</p>
        <p><strong>2. Hold-Out MAE ({test_mae:.4f}):</strong> Mean Absolute Error (MAE) menghitung rata-rata selisih absolut antara rating prediksi dan rating aktual tanpa mengkuadratkan galat. Nilai <strong>{test_mae:.4f}</strong> berarti secara rata-rata prediksi model meleset sekitar {test_mae:.2f} poin pada skala 1-10. Perbedaan antara RMSE ({test_rmse:.4f}) dan MAE ({test_mae:.4f}) mengindikasikan adanya sebagian kecil interaksi yang memiliki kesalahan prediksi lebih besar dibandingkan rata-rata, biasanya terjadi pada buku atau pembaca dengan riwayat rating yang sangat sedikit.</p>
        <p style="margin-bottom:0;"><strong>Makna terhadap Generalisasi Model:</strong> Karena kedua metrik dihitung pada {test_pct}% data uji yang disembunyikan selama proses pelatihan, angka tersebut mencerminkan kemampuan model SVD dalam memperkirakan preferensi pembaca terhadap buku yang belum pernah mereka nilai sebelumnya.</p>
        </div>
        """),
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sub-title">Validasi Silang 5-Fold Cross Validation</div>', unsafe_allow_html=True)
    st.write(
        "Validasi silang 5-Fold membagi seluruh dataset rating eksplisit menjadi lima bagian secara bergantian sebagai data uji dan data latih. Pengujian ini bertujuan memastikan bahwa performa model konsisten dan tidak bergantung pada satu kebetulan pembagian data saja."
    )

    if st.button("Jalankan 5-Fold Cross Validation", type="primary"):
        with st.spinner("Menjalankan 5-Fold Cross Validation secara sekuensial..."):
            gc.collect()
            reader = Reader(rating_scale=(1, 10))
            cv_data = Dataset.load_from_df(
                explicit_ratings[["User-ID", "ISBN", "Book-Rating"]],
                reader,
            )
            cv_model = SVD(n_factors=n_factors, random_state=42)
            cv_results = cross_validate(
                cv_model,
                cv_data,
                measures=["RMSE", "MAE"],
                cv=5,
                n_jobs=1,
                verbose=False,
            )
            del cv_data, cv_model
            gc.collect()

        cv_df = pd.DataFrame(
            {
                "Fold": [f"Fold {i}" for i in range(1, 6)],
                "RMSE": np.round(cv_results["test_rmse"], 4),
                "MAE": np.round(cv_results["test_mae"], 4),
                "Fit Time (s)": np.round(cv_results["fit_time"], 2),
                "Test Time (s)": np.round(cv_results["test_time"], 2),
            }
        )

        m_rmse = float(np.mean(cv_results["test_rmse"]))
        s_rmse = float(np.std(cv_results["test_rmse"]))
        m_mae = float(np.mean(cv_results["test_mae"]))
        s_mae = float(np.std(cv_results["test_mae"]))

        st.markdown(
            _clean_html(f"""
            <div class="kpi-grid">
            <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">Mean RMSE (5-Fold)</span></div>
            <div class="kpi-value">{m_rmse:.4f}</div>
            <div class="kpi-sub">Rata-rata galat kuadrat 5 fold</div>
            </div>
            <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">Std RMSE</span></div>
            <div class="kpi-value">{s_rmse:.4f}</div>
            <div class="kpi-sub">Simpangan antar fold</div>
            </div>
            <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">Mean MAE (5-Fold)</span></div>
            <div class="kpi-value">{m_mae:.4f}</div>
            <div class="kpi-sub">Rata-rata galat absolut 5 fold</div>
            </div>
            <div class="kpi-card">
            <div class="kpi-top"><span class="kpi-label">Std MAE</span></div>
            <div class="kpi-value">{s_mae:.4f}</div>
            <div class="kpi-sub">Simpangan antar fold</div>
            </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

        cv_col1, cv_col2 = st.columns([1.15, 1])
        with cv_col1:
            st.markdown(render_brown_table(cv_df), unsafe_allow_html=True)
        with cv_col2:
            fig_cv, ax_cv = plt.subplots(figsize=(5.5, 3.2))
            x_pos = np.arange(len(cv_df))
            width = 0.36
            ax_cv.bar(x_pos - width / 2, cv_df["RMSE"], width, label="RMSE", color="#7C2D36")
            ax_cv.bar(x_pos + width / 2, cv_df["MAE"], width, label="MAE", color="#C8923A")
            ax_cv.set_xticks(x_pos)
            ax_cv.set_xticklabels(cv_df["Fold"])
            ax_cv.set_title("Perbandingan RMSE dan MAE per Fold", fontsize=11, fontweight="bold")
            ax_cv.set_ylabel("Nilai Error (Skala 1-10)")
            ax_cv.legend(frameon=False)
            sns.despine(ax=ax_cv)
            st.pyplot(fig_cv)
            plt.close(fig_cv)

        st.markdown(
            _clean_html(f"""
            <div class="eval-explain-card">
            <div class="eval-explain-title">Interpretasi Hasil 5-Fold Cross Validation</div>
            <p style="margin-bottom:0;">Rata-rata RMSE sebesar <strong>{m_rmse:.4f}</strong> (simpangan baku <strong>{s_rmse:.4f}</strong>) dan rata-rata MAE sebesar <strong>{m_mae:.4f}</strong> (simpangan baku <strong>{s_mae:.4f}</strong>) menunjukkan bahwa kinerja model tetap stabil di seluruh partisi data uji. Simpangan baku yang sangat kecil menandakan tidak terdapat fluktuasi galat yang ekstrem antar fold, sehingga performa SVD dapat direproduksi secara konsisten pada subset data yang berbeda.</p>
            </div>
            """),
            unsafe_allow_html=True,
        )