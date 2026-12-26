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
    page_title="Book-Crossing SVD — Literary Recommendation Dashboard",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS: Warm Bookshop / Heritage Library Theme + Smooth Animations
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --bg-parchment: #FAF6F0;
    --bg-card: #FFFFFF;
    --bg-warm-tint: #F4ECE1;
    --border-sand: #E6DAC8;
    --ink-espresso: #2B1E1A;
    --ink-muted: #6C5D53;
    --accent-burgundy: #7C2D36;
    --accent-burgundy-dark: #5B1E25;
    --accent-gold: #C8923A;
    --accent-forest: #3E5C4E;
}

/* Global Typography & Background */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-parchment);
    color: var(--ink-espresso);
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stHeader"] {
    background-color: rgba(250, 246, 240, 0.85);
    backdrop-filter: blur(8px);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #2B1E1A 0%, #3B2722 100%);
    border-right: 1px solid #4A342E;
}

[data-testid="stSidebar"] * {
    color: #F6EFE6 !important;
}

[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stCaption {
    color: #E2D5C5 !important;
}

/* Keyframe Animations */
@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes shimmerFlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes floatGentle {
    0%, 100% { transform: translateY(0px) rotate(0deg); }
    50% { transform: translateY(-6px) rotate(-2deg); }
}

@keyframes growBar {
    from { width: 0%; }
    to { width: var(--target-width); }
}

@keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(1.25); }
}

/* Hero Banner */
.library-hero {
    position: relative;
    background: linear-gradient(135deg, #2B1E1A 0%, #4E2027 55%, #7C2D36 100%);
    border-radius: 18px;
    padding: 2rem 2.4rem;
    margin-bottom: 1.5rem;
    color: #FDF9F3;
    overflow: hidden;
    box-shadow: 0 14px 34px rgba(43, 30, 26, 0.16);
    animation: fadeInUp 0.65s ease-out both;
}

.library-hero::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #C8923A, #F3D19C, #C8923A, #7C2D36);
    background-size: 250% 250%;
    animation: shimmerFlow 6s ease infinite;
}

.library-hero-flex {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.5rem;
    flex-wrap: wrap;
}

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #F3D19C;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(243, 209, 156, 0.3);
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.75rem;
}

.live-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #6EE7B7;
    display: inline-block;
    animation: pulseDot 2s infinite;
}

.hero-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.25rem;
    font-weight: 700;
    line-height: 1.2;
    margin: 0 0 0.45rem 0;
    color: #FFFFFF;
}

.hero-subtitle {
    font-size: 0.98rem;
    color: #EADFD2;
    margin: 0;
    max-width: 720px;
}

.hero-emblem {
    font-size: 3.6rem;
    line-height: 1;
    filter: drop-shadow(0 8px 16px rgba(0, 0, 0, 0.25));
    animation: floatGentle 4.2s ease-in-out infinite;
    user-select: none;
}

/* KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}

@media (max-width: 900px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-sand);
    border-top: 3px solid var(--accent-burgundy);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 4px 14px rgba(43, 30, 26, 0.05);
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
    animation: fadeInUp 0.6s ease-out both;
}

.kpi-card:nth-child(1) { animation-delay: 0.05s; border-top-color: #7C2D36; }
.kpi-card:nth-child(2) { animation-delay: 0.12s; border-top-color: #C8923A; }
.kpi-card:nth-child(3) { animation-delay: 0.19s; border-top-color: #3E5C4E; }
.kpi-card:nth-child(4) { animation-delay: 0.26s; border-top-color: #4A3832; }

.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 24px rgba(43, 30, 26, 0.10);
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.75rem;
    font-weight: 700;
    color: var(--ink-espresso);
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.78rem;
    color: var(--ink-muted);
    margin-top: 0.35rem;
}

/* Section Headers */
.section-heading {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--ink-espresso);
    margin: 0.25rem 0 0.9rem 0;
    padding-bottom: 0.45rem;
    border-bottom: 2px solid var(--border-sand);
}

.sub-heading {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--accent-burgundy-dark);
    margin: 0.75rem 0 0.5rem 0;
}

/* Audit & Info Cards */
.audit-card {
    background: var(--bg-card);
    border: 1px solid var(--border-sand);
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    height: 100%;
    box-shadow: 0 4px 12px rgba(43, 30, 26, 0.04);
    animation: fadeInUp 0.55s ease-out both;
}

.audit-card h4 {
    font-family: 'Playfair Display', Georgia, serif;
    color: var(--accent-burgundy);
    margin: 0 0 0.75rem 0;
    font-size: 1.12rem;
}

.audit-card ul {
    margin: 0;
    padding-left: 1.15rem;
    color: var(--ink-espresso);
    font-size: 0.92rem;
    line-height: 1.65;
}

/* Pipeline Strip */
.pipeline-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.85rem 0 1.35rem 0;
}

@media (max-width: 850px) {
    .pipeline-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.pipeline-step {
    background: var(--bg-warm-tint);
    border: 1px dashed #CDBBA4;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    text-align: center;
    animation: fadeInUp 0.5s ease-out both;
}

.pipeline-step .step-num {
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--accent-burgundy);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.pipeline-step .step-val {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--ink-espresso);
    margin: 0.15rem 0;
}

.pipeline-step .step-desc {
    font-size: 0.78rem;
    color: var(--ink-muted);
}

/* Insight Callout Box */
.insight-box {
    background: linear-gradient(90deg, #FDF8F0 0%, #FFFFFF 100%);
    border: 1px solid var(--border-sand);
    border-left: 4px solid var(--accent-gold);
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin: 0.45rem 0 1.25rem 0;
    font-size: 0.88rem;
    color: var(--ink-espresso);
    line-height: 1.55;
    animation: fadeInUp 0.5s ease-out both;
}

.insight-box strong {
    color: var(--accent-burgundy);
}

/* Bookshop Recommendation Cards */
.book-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 1.15rem;
    margin: 1rem 0 1.4rem 0;
}

.book-card {
    position: relative;
    background: var(--bg-card);
    border: 1px solid var(--border-sand);
    border-radius: 16px;
    padding: 1.25rem 1.3rem 1.15rem 1.3rem;
    box-shadow: 0 6px 18px rgba(43, 30, 26, 0.06);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease, border-color 0.28s ease;
    animation: fadeInUp 0.55s ease-out both;
    overflow: hidden;
}

.book-card::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 6px;
    height: 100%;
    background: linear-gradient(180deg, #7C2D36 0%, #C8923A 100%);
}

.book-card:hover {
    transform: translateY(-6px);
    box-shadow: 0 16px 30px rgba(124, 45, 54, 0.14);
    border-color: #D2B48C;
}

.book-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.65rem;
    padding-left: 0.35rem;
}

.rank-badge {
    background: #7C2D36;
    color: #FDF9F3;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    letter-spacing: 0.04em;
}

.year-pill {
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--ink-muted);
    background: var(--bg-warm-tint);
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
}

.book-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--ink-espresso);
    line-height: 1.35;
    margin: 0 0 0.4rem 0;
    padding-left: 0.35rem;
}

.book-author {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--accent-burgundy);
    margin: 0 0 0.3rem 0;
    padding-left: 0.35rem;
}

.book-meta {
    font-size: 0.78rem;
    color: var(--ink-muted);
    margin-bottom: 0.9rem;
    padding-left: 0.35rem;
}

.score-wrap {
    padding-left: 0.35rem;
    padding-top: 0.65rem;
    border-top: 1px solid #F0E7DB;
}

.score-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.35rem;
}

.score-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
    font-weight: 600;
}

.score-num {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--accent-burgundy-dark);
}

.score-bar-bg {
    width: 100%;
    height: 7px;
    background: #EFE6DA;
    border-radius: 999px;
    overflow: hidden;
}

.score-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #C8923A 0%, #7C2D36 100%);
    animation: growBar 0.85s ease-out both;
}

/* Prediction Result Card */
.pred-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #FAF3E8 100%);
    border: 1px solid #DFCBB0;
    border-radius: 16px;
    padding: 1.35rem 1.6rem;
    margin-top: 0.85rem;
    box-shadow: 0 8px 20px rgba(43, 30, 26, 0.06);
    animation: fadeInUp 0.45s ease-out both;
}

/* Tabs Styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: var(--bg-warm-tint);
    padding: 0.4rem;
    border-radius: 12px;
    border: 1px solid var(--border-sand);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    padding: 0.55rem 1.05rem;
    font-weight: 600;
    color: var(--ink-muted);
    transition: all 0.2s ease;
}

.stTabs [aria-selected="true"] {
    background-color: var(--accent-burgundy) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 10px rgba(124, 45, 54, 0.22);
}

/* Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #7C2D36 0%, #5B1E25 100%);
    border: none;
    color: #FFFFFF;
    font-weight: 600;
    border-radius: 10px;
    padding: 0.55rem 1.25rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(124, 45, 54, 0.28);
}

.sidebar-status-box {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(243, 209, 156, 0.28);
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    font-size: 0.82rem;
    line-height: 1.55;
    margin-bottom: 0.8rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Matplotlib / Seaborn Warm Bookshop Styling
# ---------------------------------------------------------------------------
sns.set_theme(
    style="whitegrid",
    rc={
        "axes.facecolor": "#FFFDF9",
        "figure.facecolor": "#FAF6F0",
        "axes.edgecolor": "#E0D3C0",
        "grid.color": "#EFE6DA",
        "text.color": "#2B1E1A",
        "axes.labelcolor": "#4E3E36",
        "xtick.color": "#5C4C44",
        "ytick.color": "#5C4C44",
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
            target_member = csv_members[0] if csv_members else [
                name for name in zf.namelist() if not name.endswith("/") and "__MACOSX" not in name
            ][0]
            with zf.open(target_member) as member_stream:
                return pd.read_csv(member_stream, **read_kwargs)
    return pd.read_csv(filepath, **read_kwargs)


# ---------------------------------------------------------------------------
# Memory-Efficient Data Loading & Cleaning Pipeline (Streamlit Cloud Safe)
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=1, show_spinner="Membaca & membersihkan dataset Book-Crossing...")
def load_and_clean_data(
    source_key: tuple,
    books_path: str,
    users_path: str,
    ratings_path: str,
):
    """Load, clean, merge, and precompute EDA summaries with low RAM footprint."""
    _ = source_key

    # Drop unused Image-URL columns immediately to save ~350 MB RAM on Streamlit Cloud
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

    # Map lightweight columns for EDA
    user_age_map = users.set_index("User-ID")["Age_Clean"]
    user_country_map = users.set_index("User-ID")["Country"]
    book_title_map = books.set_index("ISBN")["Book-Title"]
    book_author_map = books.set_index("ISBN")["Book-Author"]

    ages_merged = ratings_merged["User-ID"].map(user_age_map)
    valid_ages = ages_merged[ages_merged > 0].astype(np.int16).to_numpy()

    top_countries = ratings_merged["User-ID"].map(user_country_map).value_counts().head(10)
    top_books = ratings_merged["ISBN"].map(book_title_map).value_counts().head(10)
    top_authors = ratings_merged["ISBN"].map(book_author_map).value_counts().head(10)

    explicit_ratings = ratings_merged.loc[
        explicit_mask, ["User-ID", "ISBN", "Book-Rating"]
    ].reset_index(drop=True)
    explicit_rating_counts = explicit_ratings["Book-Rating"].value_counts().sort_index()

    # Keep 20-row previews
    preview_books = books.head(20).copy()
    preview_books["Year-Of-Publication"] = preview_books["Year-Of-Publication"].astype(str).replace("<NA>", "-")
    preview_users = users[["User-ID", "Age", "City", "State", "Country"]].head(20).copy()
    preview_explicit = explicit_ratings.head(20).merge(books, on="ISBN", how="left")
    preview_explicit["Year-Of-Publication"] = preview_explicit["Year-Of-Publication"].astype(str).replace("<NA>", "-")

    # Keep only books present in explicit ratings for fast lookup
    explicit_isbns = set(explicit_ratings["ISBN"].unique())
    books_lookup = books[books["ISBN"].isin(explicit_isbns)].copy()
    books_lookup["Year-Of-Publication"] = books_lookup["Year-Of-Publication"].astype(str).replace("<NA>", "-")

    eda_data = {
        "valid_ages": valid_ages,
        "median_age": int(np.median(valid_ages)) if len(valid_ages) else 0,
        "top_countries": top_countries,
        "top_books": top_books,
        "top_authors": top_authors,
        "explicit_rating_counts": explicit_rating_counts,
        "mean_explicit_rating": float(explicit_ratings["Book-Rating"].mean()),
    }
    previews = {
        "books": preview_books,
        "users": preview_users,
        "explicit": preview_explicit,
    }

    del ratings_merged, users, books, user_age_map, user_country_map, book_title_map, book_author_map, ages_merged
    gc.collect()

    return books_lookup, explicit_ratings, eda_data, previews, stats


# ---------------------------------------------------------------------------
# SVD Modeling & Vectorized Top-N Recommendation Functions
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


def render_book_cards(recs: pd.DataFrame) -> str:
    """Render Top-N book recommendations as animated warm bookshop cards."""
    cards_html = ['<div class="book-grid">']
    for idx, row in recs.iterrows():
        rank = idx + 1
        delay = min(rank * 0.06, 0.7)
        title = html.escape(str(row.get("Book-Title", "Unknown Title")))
        author = html.escape(str(row.get("Book-Author", "Unknown Author")))
        publisher = html.escape(str(row.get("Publisher", "-")))
        year = html.escape(str(row.get("Year-Of-Publication", "-")))
        isbn = html.escape(str(row.get("ISBN", "-")))
        score = float(row.get("Prediksi Rating", 0.0))
        pct = max(0.0, min(100.0, (score / 10.0) * 100.0))
        stars_full = int(round(score / 2.0))
        stars_str = "★" * stars_full + "☆" * (5 - stars_full)

        cards_html.append(
            f"""
            <div class="book-card" style="animation-delay: {delay:.2f}s;">
                <div>
                    <div class="book-card-top">
                        <span class="rank-badge">#{rank} Pick</span>
                        <span class="year-pill">{year}</span>
                    </div>
                    <div class="book-title">{title}</div>
                    <div class="book-author">by {author}</div>
                    <div class="book-meta">{publisher} &bull; ISBN {isbn}</div>
                </div>
                <div class="score-wrap">
                    <div class="score-row">
                        <span class="score-label">SVD Score &nbsp; <span style="color:#C8923A;">{stars_str}</span></span>
                        <span class="score-num">{score:.2f}<span style="font-size:0.78rem;color:#6C5D53;">/10</span></span>
                    </div>
                    <div class="score-bar-bg">
                        <div class="score-bar-fill" style="--target-width: {pct:.1f}%; width: {pct:.1f}%;"></div>
                    </div>
                </div>
            </div>
            """
        )
    cards_html.append("</div>")
    return "".join(cards_html)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
paths = resolve_dataset_paths([BASE_DIR, ".", os.path.join(BASE_DIR, "data")])

st.sidebar.markdown(
    """
    <div style="padding: 0.25rem 0 0.75rem 0;">
        <div style="font-family: 'Playfair Display', Georgia, serif; font-size: 1.45rem; font-weight: 700; color: #FDF9F3;">
            📚 Book-Crossing SVD
        </div>
        <div style="font-size: 0.8rem; color: #D8C7B4; margin-top: 0.2rem;">
            DMV W10 &bull; Baiq Bening Rahmadiani (5003241094)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

all_found = all(paths.values())
if all_found:
    st.sidebar.markdown(
        f"""
        <div class="sidebar-status-box">
            <div style="font-weight:700; color:#A7F3D0; margin-bottom:0.35rem;">
                ● Dataset Otomatis Siap
            </div>
            <div>• {html.escape(os.path.basename(paths['books']))}</div>
            <div>• {html.escape(os.path.basename(paths['users']))}</div>
            <div>• {html.escape(os.path.basename(paths['ratings']))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    missing_names = [k for k, v in paths.items() if not v]
    st.sidebar.error(f"File dataset belum ditemukan di repo: {', '.join(missing_names)}")

st.sidebar.markdown("### Konfigurasi Model SVD")
n_factors = st.sidebar.slider(
    "Latent Factors (n_factors)",
    min_value=10,
    max_value=150,
    value=50,
    step=10,
    help="Jumlah dimensi laten pada Matrix Factorization SVD (default notebook: 50).",
)
test_size = st.sidebar.slider(
    "Test Split Ratio",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05,
    help="Proporsi data uji untuk evaluasi Hold-Out (default notebook: 20%).",
)
st.sidebar.caption(
    "Model dilatih otomatis dengan *caching* agar tetap cepat dan hemat memori di Streamlit Cloud."
)

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="library-hero">
        <div class="library-hero-flex">
            <div>
                <div class="hero-eyebrow">
                    <span class="live-dot"></span>
                    Tugas W10 DMV K &bull; Collaborative Filtering (SVD)
                </div>
                <h1 class="hero-title">Book-Crossing Recommendation System</h1>
                <p class="hero-subtitle">
                    Analisis data pembaca, eksplorasi literatur global, dan sistem rekomendasi buku berbasis
                    <strong>Singular Value Decomposition (SVD)</strong> &mdash; oleh
                    <em>Baiq Bening Rahmadiani (5003241094)</em>.
                </p>
            </div>
            <div class="hero-emblem">📖</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not all_found:
    st.warning(
        "Pastikan file `BX-Books.zip`, `BX-Users.zip`, dan `BX-Book-Ratings.zip` berada di folder root repository yang sama dengan `app.py`."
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
# Top KPI Strip (Template 1 Academic Flow + Template 2 Visual Styling)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Unique Books (Cleaned)</div>
            <div class="kpi-value">{stats['unique_books_after']:,}</div>
            <div class="kpi-sub">Dari {stats['raw_books']:,} entri awal</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Total Pembaca (Users)</div>
            <div class="kpi-value">{stats['raw_users']:,}</div>
            <div class="kpi-sub">Median umur valid: {eda_data['median_age']} thn</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Explicit Ratings (1–10)</div>
            <div class="kpi-value">{stats['explicit_rows']:,}</div>
            <div class="kpi-sub">Rata-rata rating: {eda_data['mean_explicit_rating']:.2f} / 10</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">SVD Hold-Out RMSE</div>
            <div class="kpi-value">{test_rmse:.4f}</div>
            <div class="kpi-sub">MAE: {test_mae:.4f} &bull; {n_factors} latent factors</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs (Academic Report Order)
# ---------------------------------------------------------------------------
tab_overview, tab_eda, tab_rec, tab_eval = st.tabs(
    [
        "🧹 Overview & Cleaning",
        "📊 EDA & Insights",
        "🎯 Recommendations",
        "✅ Model Evaluation",
    ]
)

# ===========================================================================
# TAB 1: Overview & Data Cleaning
# ===========================================================================
with tab_overview:
    st.markdown('<div class="section-heading">Data Cleaning & Merging Summary</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="pipeline-strip">
            <div class="pipeline-step">
                <div class="step-num">1. Raw Ratings</div>
                <div class="step-val">{stats['raw_ratings']:,}</div>
                <div class="step-desc">Total interaksi mentah</div>
            </div>
            <div class="pipeline-step">
                <div class="step-num">2. Inner Merged</div>
                <div class="step-val">{stats['merged_rows']:,}</div>
                <div class="step-desc">Cocok Books & Users</div>
            </div>
            <div class="pipeline-step">
                <div class="step-num">3. Implicit (0)</div>
                <div class="step-val">{stats['implicit_rows']:,}</div>
                <div class="step-desc">Disisihkan dari SVD</div>
            </div>
            <div class="pipeline-step">
                <div class="step-num">4. Explicit (1–10)</div>
                <div class="step-val">{stats['explicit_rows']:,}</div>
                <div class="step-desc">Input pemodelan SVD</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_u, col_b = st.columns(2)
    with col_u:
        st.markdown(
            f"""
            <div class="audit-card">
                <h4>👤 Audit Cleaning BX-Users</h4>
                <ul>
                    <li>Memecah kolom <code>Location</code> menjadi <code>City</code>, <code>State</code>, dan <code>Country</code> (format <em>Title Case</em> &amp; bebas spasi berlebih).</li>
                    <li>Missing <code>Age</code> sebelum cleaning: <strong>{stats['missing_age_before']:,}</strong> pengguna.</li>
                    <li>Anomali umur <code>&lt; 7</code> tahun: <strong>{stats['age_under_7']:,}</strong> baris &bull; umur <code>&gt; 100</code> tahun: <strong>{stats['age_over_100']:,}</strong> baris.</li>
                    <li>Total <code>Age</code> yang distandardisasi menjadi <code>'UNKNOWN'</code>: <strong>{stats['unknown_age_after']:,}</strong> pengguna.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            f"""
            <div class="audit-card">
                <h4>📘 Audit Cleaning BX-Books &amp; ISBN</h4>
                <ul>
                    <li>Tahun terbit <code>== 0</code>: <strong>{stats['year_zero']:,}</strong> &bull; Tahun <code>&gt; 2026</code>: <strong>{stats['year_future']:,}</strong> &bull; Non-numerik: <strong>{stats['year_non_numeric']:,}</strong>.</li>
                    <li>Total anomali <code>Year-Of-Publication</code> diubah ke <code>NaN</code> (<code>Int64</code>): <strong>{stats['year_nan_after']:,}</strong> buku.</li>
                    <li>Inkonsistensi kapitalisasi <code>ISBN</code> (<code>X</code> vs <code>x</code>): <strong>{stats['isbn_dup_rows']:,}</strong> baris (<strong>{stats['isbn_dup_groups']:,}</strong> grup duplikat) dinormalisasi ke huruf besar dan dideduplikasi.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sub-heading" style="margin-top:1.3rem;">Pratinjau Dataset Hasil Cleaning (20 Baris Pertama)</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.tabs(["📘 Books", "👤 Users", "⭐ Merged Ratings (Explicit)"])
    with p1:
        st.dataframe(previews["books"], use_container_width=True, hide_index=True)
    with p2:
        st.dataframe(previews["users"], use_container_width=True, hide_index=True)
    with p3:
        st.dataframe(previews["explicit"], use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2: Exploratory Data Analysis & Insights
# ===========================================================================
with tab_eda:
    st.markdown('<div class="section-heading">Exploratory Data Analysis & Key Insights</div>', unsafe_allow_html=True)

    # 1. Age Distribution
    st.markdown('<div class="sub-heading">1. Demografi Pembaca: Distribusi Umur</div>', unsafe_allow_html=True)
    fig1, ax1 = plt.subplots(figsize=(10, 3.8))
    sns.histplot(eda_data["valid_ages"], bins=30, kde=True, color="#7C2D36", edgecolor="#FAF6F0", alpha=0.82, ax=ax1)
    ax1.set_title("Distribusi Umur Pembaca Book-Crossing", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Umur (Tahun)")
    ax1.set_ylabel("Jumlah Interaksi")
    sns.despine(ax=ax1)
    st.pyplot(fig1)
    plt.close(fig1)
    st.markdown(
        f"""
        <div class="insight-box">
            <strong>Key Insight:</strong> Aktivitas pembaca sangat terkonsentrasi pada kelompok dewasa muda (usia 20–40 tahun)
            dengan median umur <strong>{eda_data['median_age']} tahun</strong>, kemudian menurun secara landai pada kelompok usia lanjut.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2 & 5 side by side
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown('<div class="sub-heading">2. Top 10 Negara dengan Pembaca Terbanyak</div>', unsafe_allow_html=True)
        top_countries = eda_data["top_countries"]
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
        top_country_name = str(top_countries.index[0]) if len(top_countries) else "-"
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Key Insight:</strong> Komunitas Book-Crossing didominasi oleh pembaca dari <strong>{html.escape(top_country_name)}</strong>,
                diikuti oleh negara berbahasa Inggris dan Eropa Barat lainnya.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown('<div class="sub-heading">5. Distribusi Rating Eksplisit (1–10)</div>', unsafe_allow_html=True)
        rating_counts = eda_data["explicit_rating_counts"]
        fig5, ax5 = plt.subplots(figsize=(6.2, 4.2))
        sns.barplot(
            x=rating_counts.index.astype(str),
            y=rating_counts.values,
            hue=rating_counts.index.astype(str),
            palette=sns.color_palette("blend:#D9B88C,#7C2D36", n_colors=len(rating_counts)),
            legend=False,
            ax=ax5,
        )
        ax5.set_title("Distribusi Explicit Ratings (1–10)", fontsize=11.5, fontweight="bold", pad=10)
        ax5.set_xlabel("Skor Rating")
        ax5.set_ylabel("Jumlah")
        sns.despine(ax=ax5)
        st.pyplot(fig5)
        plt.close(fig5)
        mode_rating = int(rating_counts.idxmax()) if len(rating_counts) else 8
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Key Insight:</strong> Distribusi rating bersifat <em>left-skewed</em> (condong positif) dengan puncak terbanyak
                pada skor <strong>{mode_rating}</strong> dan rata-rata <strong>{eda_data['mean_explicit_rating']:.2f}</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3 & 4 side by side
    col_b3, col_b4 = st.columns(2)
    with col_b3:
        st.markdown('<div class="sub-heading">3. Top 10 Buku Paling Populer</div>', unsafe_allow_html=True)
        top_books = eda_data["top_books"]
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
        ax3.set_xlabel("Jumlah Pembaca / Interaksi")
        ax3.set_ylabel("")
        ax3.tick_params(axis="y", labelsize=8.5)
        sns.despine(ax=ax3)
        st.pyplot(fig3)
        plt.close(fig3)
        top_book_name = str(top_books.index[0]) if len(top_books) else "-"
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Key Insight:</strong> Judul paling populer adalah <strong>{html.escape(top_book_name)}</strong>.
                Buku fiksi populer mendominasi interaksi sehingga penting memakai SVD agar rekomendasi tidak hanya bias ke buku populer.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_b4:
        st.markdown('<div class="sub-heading">4. Top 10 Penulis dengan Interaksi Terbanyak</div>', unsafe_allow_html=True)
        top_authors = eda_data["top_authors"]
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
        top_author_name = str(top_authors.index[0]) if len(top_authors) else "-"
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Key Insight:</strong> <strong>{html.escape(top_author_name)}</strong> menempati posisi teratas penulis dengan
                total interaksi terbanyak, mencerminkan tingginya loyalitas pembaca terhadap penulis produktif.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# TAB 3: Personalized Recommendations (Bookshop Cards + Single Prediction)
# ===========================================================================
with tab_rec:
    st.markdown('<div class="section-heading">Personalized Book Recommendations (SVD)</div>', unsafe_allow_html=True)

    default_user = int(explicit_ratings["User-ID"].iloc[0])
    active_users = [int(u) for u in explicit_ratings["User-ID"].value_counts().head(200).index.tolist()]
    if default_user not in active_users:
        active_users.insert(0, default_user)

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1.2])
    with col_ctrl1:
        selected_user = st.selectbox(
            "Pilih User-ID aktif (atau sampel default notebook):",
            options=active_users,
            index=active_users.index(default_user),
        )
    with col_ctrl2:
        custom_user_str = st.text_input(
            "Atau ketik User-ID tertentu:",
            value="",
            placeholder=f"Contoh: {default_user}",
        )
    with col_ctrl3:
        top_n = st.slider("Jumlah Top-N", min_value=3, max_value=18, value=6)

    target_user = int(selected_user)
    if custom_user_str.strip():
        try:
            target_user = int(custom_user_str.strip())
        except ValueError:
            st.warning("User-ID harus berupa angka bulat. Menggunakan User-ID terpilih.")

    user_history = (
        explicit_ratings[explicit_ratings["User-ID"] == target_user]
        .merge(books_lookup[["ISBN", "Book-Title", "Book-Author"]], on="ISBN", how="left")
        .sort_values(by="Book-Rating", ascending=False)[["ISBN", "Book-Title", "Book-Author", "Book-Rating"]]
    )

    with st.expander(f"Riwayat Rating Eksplisit User {target_user} ({len(user_history)} buku)", expanded=False):
        if user_history.empty:
            st.write("Belum ada riwayat rating eksplisit untuk User-ID ini (cold-start user).")
        else:
            st.dataframe(user_history, use_container_width=True, hide_index=True)

    # Generate recommendations immediately so the bookshop cards always shine on load
    recs = get_top_n_recommendations_fast(
        model=model_svd,
        user_id=target_user,
        books_lookup=books_lookup,
        explicit_ratings=explicit_ratings,
        n=top_n,
    )

    st.markdown(
        f'<div class="sub-heading">✨ Curated Top-{top_n} Picks for Reader #{target_user}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(render_book_cards(recs), unsafe_allow_html=True)

    with st.expander("Lihat dalam format tabel lengkap", expanded=False):
        display_cols = [
            c
            for c in ["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher", "Prediksi Rating"]
            if c in recs.columns
        ]
        st.dataframe(
            recs[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Prediksi Rating": st.column_config.NumberColumn("Prediksi Rating", format="%.2f")
            },
        )

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Single Rating Prediction Simulation</div>', unsafe_allow_html=True)

    default_isbn = str(explicit_ratings["ISBN"].iloc[0])
    sim_col1, sim_col2, sim_col3 = st.columns([2, 2, 1])
    with sim_col1:
        sim_user = st.number_input("User-ID", value=default_user, step=1)
    with sim_col2:
        sim_isbn = st.text_input("Book ISBN", value=default_isbn).strip().upper()
    with sim_col3:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        run_pred = st.button("Prediksi Rating", type="primary", use_container_width=True)

    if run_pred:
        pred = model_svd.predict(uid=int(sim_user), iid=sim_isbn)
        actual_match = explicit_ratings[
            (explicit_ratings["User-ID"] == int(sim_user)) & (explicit_ratings["ISBN"] == sim_isbn)
        ]
        book_match = books_lookup[books_lookup["ISBN"] == sim_isbn]
        book_title = html.escape(str(book_match["Book-Title"].iloc[0])) if not book_match.empty else "Unknown Title"
        book_author = html.escape(str(book_match["Book-Author"].iloc[0])) if not book_match.empty else "-"
        actual_val = f"{int(actual_match['Book-Rating'].iloc[0])} / 10" if not actual_match.empty else "Belum dirating"

        st.markdown(
            f"""
            <div class="pred-card">
                <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; color:#6C5D53; font-weight:700;">
                    Hasil Simulasi Prediksi &bull; User #{int(sim_user)}
                </div>
                <div style="font-family:'Playfair Display', Georgia, serif; font-size:1.3rem; font-weight:700; color:#2B1E1A; margin:0.25rem 0 0.15rem 0;">
                    {book_title}
                </div>
                <div style="font-size:0.88rem; color:#7C2D36; font-weight:600; margin-bottom:0.9rem;">
                    by {book_author} &bull; ISBN {html.escape(sim_isbn)}
                </div>
                <div style="display:flex; gap:2rem; flex-wrap:wrap;">
                    <div>
                        <div style="font-size:0.75rem; color:#6C5D53; text-transform:uppercase; font-weight:600;">Predicted Rating</div>
                        <div style="font-family:'Playfair Display', Georgia, serif; font-size:1.75rem; font-weight:700; color:#7C2D36;">
                            {pred.est:.2f} <span style="font-size:0.95rem; color:#6C5D53;">/ 10</span>
                        </div>
                    </div>
                    <div>
                        <div style="font-size:0.75rem; color:#6C5D53; text-transform:uppercase; font-weight:600;">Actual Rating</div>
                        <div style="font-family:'Playfair Display', Georgia, serif; font-size:1.75rem; font-weight:700; color:#3E5C4E;">
                            {actual_val}
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# TAB 4: Model Evaluation & 5-Fold Cross Validation
# ===========================================================================
with tab_eval:
    st.markdown('<div class="section-heading">Model Evaluation & Robustness (5-Fold CV)</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="sub-heading">Hold-Out Test Split ({int((1 - test_size) * 100)}% Train / {int(test_size * 100)}% Test)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(3, minmax(0, 1fr));">
            <div class="kpi-card">
                <div class="kpi-label">Test RMSE</div>
                <div class="kpi-value">{test_rmse:.4f}</div>
                <div class="kpi-sub">Root Mean Squared Error</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Test MAE</div>
                <div class="kpi-value">{test_mae:.4f}</div>
                <div class="kpi-sub">Mean Absolute Error</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">SVD Latent Factors</div>
                <div class="kpi-value">{n_factors}</div>
                <div class="kpi-sub">random_state = 42</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sub-heading">5-Fold Cross Validation</div>', unsafe_allow_html=True)
    st.write(
        "Jalankan **5-Fold Cross Validation** pada seluruh rating eksplisit untuk menguji stabilitas akurasi model di berbagai pembagian data."
    )

    if st.button("Jalankan 5-Fold Cross Validation", type="primary"):
        with st.spinner("Menjalankan 5-Fold Cross Validation (mode hemat RAM)..."):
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
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Mean RMSE</div>
                    <div class="kpi-value">{m_rmse:.4f}</div>
                    <div class="kpi-sub">Rata-rata 5 fold</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Std RMSE</div>
                    <div class="kpi-value">{s_rmse:.4f}</div>
                    <div class="kpi-sub">Stabilitas antar fold</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Mean MAE</div>
                    <div class="kpi-value">{m_mae:.4f}</div>
                    <div class="kpi-sub">Rata-rata error absolut</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Std MAE</div>
                    <div class="kpi-value">{s_mae:.4f}</div>
                    <div class="kpi-sub">Stabilitas antar fold</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cv_col1, cv_col2 = st.columns([1.15, 1])
        with cv_col1:
            st.dataframe(cv_df, use_container_width=True, hide_index=True)
        with cv_col2:
            fig_cv, ax_cv = plt.subplots(figsize=(5.5, 3.2))
            x_pos = np.arange(len(cv_df))
            width = 0.36
            ax_cv.bar(x_pos - width / 2, cv_df["RMSE"], width, label="RMSE", color="#7C2D36")
            ax_cv.bar(x_pos + width / 2, cv_df["MAE"], width, label="MAE", color="#C8923A")
            ax_cv.set_xticks(x_pos)
            ax_cv.set_xticklabels(cv_df["Fold"])
            ax_cv.set_title("Perbandingan RMSE & MAE per Fold", fontsize=11, fontweight="bold")
            ax_cv.set_ylabel("Error")
            ax_cv.legend(frameon=False)
            sns.despine(ax=ax_cv)
            st.pyplot(fig_cv)
            plt.close(fig_cv)

        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Key Insight:</strong> Standar deviasi RMSE sebesar <strong>{s_rmse:.4f}</strong> dan MAE sebesar
                <strong>{s_mae:.4f}</strong> menunjukkan performa model SVD sangat stabil dan konsisten di seluruh lipatan data.
            </div>
            """,
            unsafe_allow_html=True,
        )