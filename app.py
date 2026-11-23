import gc
import os
import warnings
from io import BytesIO
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import cross_validate, train_test_split

warnings.filterwarnings("ignore", category=DeprecationWarning)
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Book-Crossing Recommendation System (SVD)",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Memory-Efficient Data Loading & Cleaning Pipeline (Streamlit Cloud Safe)
# ---------------------------------------------------------------------------
def _read_bx_csv(source: Union[str, bytes], usecols=None) -> pd.DataFrame:
    """Read a semicolon-delimited Book-Crossing CSV using notebook settings."""
    buf = BytesIO(source) if isinstance(source, bytes) else source
    return pd.read_csv(
        buf,
        sep=";",
        encoding="latin-1",
        on_bad_lines="skip",
        engine="python",
        usecols=usecols,
    )


@st.cache_data(max_entries=1, show_spinner="Loading and cleaning Book-Crossing datasets...")
def load_and_clean_data(
    source_key: tuple,
    _books_source: Union[str, bytes],
    _users_source: Union[str, bytes],
    _ratings_source: Union[str, bytes],
):
    """Load, clean, merge, and precompute EDA summaries with low RAM footprint."""
    _ = source_key  # cache key

    # Drop unused Image-URL columns immediately to save ~350 MB RAM on Streamlit Cloud
    books_raw = _read_bx_csv(
        _books_source,
        usecols=["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"],
    )
    users_raw = _read_bx_csv(_users_source)
    ratings_raw = _read_bx_csv(_ratings_source)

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
    ratings["User-ID"] = pd.to_numeric(ratings["User-ID"], errors="coerce").dropna().astype(np.int32)
    ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce").fillna(0).astype(np.int8)

    books = books.drop_duplicates(subset="ISBN", keep="first").reset_index(drop=True)
    stats["unique_books_after"] = int(books["ISBN"].nunique())

    # --- 3. Merge & Precompute EDA (without keeping 1M-row wide DataFrame in RAM) ---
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

    explicit_ratings = ratings_merged.loc[explicit_mask, ["User-ID", "ISBN", "Book-Rating"]].reset_index(drop=True)
    explicit_rating_counts = explicit_ratings["Book-Rating"].value_counts().sort_index()

    # Keep previews (20 rows only)
    preview_books = books.head(20).copy()
    preview_books["Year-Of-Publication"] = preview_books["Year-Of-Publication"].astype(str).replace("<NA>", "-")
    preview_users = users[["User-ID", "Age", "City", "State", "Country"]].head(20).copy()
    preview_explicit = explicit_ratings.head(20).merge(books, on="ISBN", how="left")
    preview_explicit["Year-Of-Publication"] = preview_explicit["Year-Of-Publication"].astype(str).replace("<NA>", "-")

    # Keep only books that exist in explicit ratings for fast lookup
    explicit_isbns = set(explicit_ratings["ISBN"].unique())
    books_lookup = books[books["ISBN"].isin(explicit_isbns)].copy()
    books_lookup["Year-Of-Publication"] = books_lookup["Year-Of-Publication"].astype(str).replace("<NA>", "-")

    eda_data = {
        "valid_ages": valid_ages,
        "top_countries": top_countries,
        "top_books": top_books,
        "top_authors": top_authors,
        "explicit_rating_counts": explicit_rating_counts,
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
@st.cache_resource(max_entries=1, show_spinner="Training SVD recommendation model...")
def train_svd_model(
    _explicit_ratings: pd.DataFrame,
    dataset_signature: tuple,
    n_factors: int,
    test_size: float,
    random_state: int = 42,
):
    """Train Surprise SVD on explicit ratings (1-10) and evaluate on test split."""
    _ = dataset_signature  # cache key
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
    n: int = 5,
) -> pd.DataFrame:
    """Vectorized Top-N SVD recommendation (100x faster and low memory)."""
    uid = int(user_id)
    trainset = model.trainset
    read_books = set(explicit_ratings.loc[explicit_ratings["User-ID"] == uid, "ISBN"].unique())

    n_items = trainset.n_items
    mu = trainset.global_mean

    try:
        u_inner = trainset.to_inner_uid(uid)
        scores = mu + model.bu[u_inner] + model.bi + np.dot(model.qi, model.pu[u_inner])
    except ValueError:
        # Cold-start user not present in trainset
        scores = mu + model.bi

    scores = np.clip(scores, 1.0, 10.0)

    # Mask already-read books by setting their score to -inf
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
# Sidebar: Data Source & Model Controls
# ---------------------------------------------------------------------------
st.sidebar.title("📚 Book-Crossing SVD")
st.sidebar.caption("DMV W10 Task — Baiq Bening Rahmadiani (5003241094)")
st.sidebar.divider()

st.sidebar.subheader("1. Data Source")
data_mode = st.sidebar.radio(
    "Choose how to load CSV files:",
    options=["Upload CSV Files", "Local Folder Path"],
    index=0,
)

books_src = users_src = ratings_src = None
source_key = None

if data_mode == "Upload CSV Files":
    up_books = st.sidebar.file_uploader("BX-Books.csv", type=["csv"])
    up_users = st.sidebar.file_uploader("BX-Users.csv", type=["csv"])
    up_ratings = st.sidebar.file_uploader("BX-Book-Ratings.csv", type=["csv"])
    if up_books and up_users and up_ratings:
        books_src = up_books.getvalue()
        users_src = up_users.getvalue()
        ratings_src = up_ratings.getvalue()
        source_key = (
            "upload",
            up_books.name, up_books.size,
            up_users.name, up_users.size,
            up_ratings.name, up_ratings.size,
        )
else:
    data_dir = st.sidebar.text_input("Directory containing BX CSVs", value=".")
    b_path = os.path.join(data_dir, "BX-Books.csv")
    u_path = os.path.join(data_dir, "BX-Users.csv")
    r_path = os.path.join(data_dir, "BX-Book-Ratings.csv")
    if all(os.path.exists(p) for p in (b_path, u_path, r_path)):
        books_src, users_src, ratings_src = b_path, u_path, r_path
        source_key = (
            "local",
            os.path.abspath(b_path), os.path.getsize(b_path),
            os.path.abspath(u_path), os.path.getsize(u_path),
            os.path.abspath(r_path), os.path.getsize(r_path),
        )
    else:
        missing = [os.path.basename(p) for p in (b_path, u_path, r_path) if not os.path.exists(p)]
        st.sidebar.warning(f"Missing in `{data_dir}`: {', '.join(missing)}")

st.sidebar.divider()
st.sidebar.subheader("2. SVD Hyperparameters")
n_factors = st.sidebar.slider("Latent Factors (n_factors)", min_value=10, max_value=150, value=50, step=10)
test_size = st.sidebar.slider("Test Split Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)


# ---------------------------------------------------------------------------
# Main App Header
# ---------------------------------------------------------------------------
st.title("📚 Book-Crossing Recommendation System (SVD)")
st.markdown(
    "Interactive Streamlit app based on **Tugas W10 DMV K: Recommendation System** "
    "by *Baiq Bening Rahmadiani (5003241094)*."
)

if not (books_src and users_src and ratings_src and source_key):
    st.info(
        "Upload `BX-Books.csv`, `BX-Users.csv`, and `BX-Book-Ratings.csv` in the sidebar "
        "(or switch to **Local Folder Path** if running locally) to get started."
    )
    st.stop()

books_lookup, explicit_ratings, eda_data, previews, stats = load_and_clean_data(
    source_key, books_src, users_src, ratings_src
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_eda, tab_rec, tab_eval = st.tabs(
    [
        "🧹 Data Cleaning & Overview",
        "📊 Exploratory Data Analysis",
        "🎯 SVD Recommendations",
        "✅ Model Evaluation & 5-Fold CV",
    ]
)

# ===========================================================================
# TAB 1: Data Cleaning & Overview
# ===========================================================================
with tab_overview:
    st.header("Data Cleaning & Merging Summary")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique Books (Cleaned)", f"{stats['unique_books_after']:,}")
    c2.metric("Total Users", f"{stats['raw_users']:,}")
    c3.metric("Merged Interactions", f"{stats['merged_rows']:,}")
    c4.metric("Explicit Ratings (1–10)", f"{stats['explicit_rows']:,}")

    st.subheader("Cleaning Audit")
    col_u, col_b = st.columns(2)
    with col_u:
        st.markdown("**BX-Users Cleaning (`Location` & `Age`)**")
        st.markdown(
            f"- Split `Location` into `City`, `State`, and `Country` (title-cased & stripped).\n"
            f"- Missing `Age` before cleaning: **{stats['missing_age_before']:,}**\n"
            f"- Anomalous `Age < 7`: **{stats['age_under_7']:,}** rows\n"
            f"- Anomalous `Age > 100`: **{stats['age_over_100']:,}** rows\n"
            f"- Total `Age` set to `'UNKNOWN'`: **{stats['unknown_age_after']:,}** users"
        )
    with col_b:
        st.markdown("**BX-Books Cleaning (`Year-Of-Publication` & `ISBN`)**")
        st.markdown(
            f"- Year `== 0`: **{stats['year_zero']:,}** rows | Year `> 2026`: **{stats['year_future']:,}** rows | Non-numeric: **{stats['year_non_numeric']:,}** rows\n"
            f"- Total `Year-Of-Publication` anomalies set to `NaN` (`Int64`): **{stats['year_nan_after']:,}** books\n"
            f"- Case-inconsistent `ISBN` (`X` vs `x`): **{stats['isbn_dup_rows']:,}** rows (**{stats['isbn_dup_groups']:,}** duplicate groups) normalized to uppercase and deduplicated."
        )

    st.subheader("Cleaned Dataset Previews")
    p1, p2, p3 = st.tabs(["Books", "Users", "Merged Ratings (Explicit)"])
    with p1:
        st.dataframe(previews["books"], use_container_width=True, hide_index=True)
    with p2:
        st.dataframe(previews["users"], use_container_width=True, hide_index=True)
    with p3:
        st.dataframe(previews["explicit"], use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2: Exploratory Data Analysis (EDA)
# ===========================================================================
with tab_eda:
    st.header("Exploratory Data Analysis")

    # 1. Age Distribution
    st.subheader("1. Demografi Pembaca: Distribusi Umur")
    fig1, ax1 = plt.subplots(figsize=(9, 4))
    sns.histplot(eda_data["valid_ages"], bins=30, kde=True, color="skyblue", ax=ax1)
    ax1.set_title("Distribusi Umur Pembaca Book-Crossing", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Umur (Tahun)")
    ax1.set_ylabel("Jumlah Interaksi")
    st.pyplot(fig1)
    plt.close(fig1)
    st.caption(
        "Interaksi didominasi kelompok dewasa muda (20–40 tahun), lalu menurun seiring bertambahnya usia."
    )

    # 2 & 5 side by side
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("2. Top 10 Negara dengan Pembaca Terbanyak")
        top_countries = eda_data["top_countries"]
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.barplot(
            x=top_countries.values,
            y=top_countries.index,
            hue=top_countries.index,
            palette="viridis",
            legend=False,
            ax=ax2,
        )
        ax2.set_title("Top 10 Negara dengan Interaksi Tertinggi", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Total Interaksi")
        ax2.set_ylabel("Negara")
        ax2.tick_params(axis="x", rotation=45)
        st.pyplot(fig2)
        plt.close(fig2)

    with col_right:
        st.subheader("5. Distribusi Rating Eksplisit (1–10)")
        rating_counts = eda_data["explicit_rating_counts"]
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        sns.barplot(
            x=rating_counts.index.astype(str),
            y=rating_counts.values,
            hue=rating_counts.index.astype(str),
            palette="coolwarm",
            legend=False,
            ax=ax5,
        )
        ax5.set_title("Distribusi Explicit Ratings (1–10)", fontsize=12, fontweight="bold")
        ax5.set_xlabel("Skor Rating")
        ax5.set_ylabel("Jumlah")
        st.pyplot(fig5)
        plt.close(fig5)

    # 3 & 4 side by side
    col_b3, col_b4 = st.columns(2)
    with col_b3:
        st.subheader("3. Top 10 Buku Paling Populer")
        top_books = eda_data["top_books"]
        fig3, ax3 = plt.subplots(figsize=(6, 4.5))
        sns.barplot(
            x=top_books.values,
            y=top_books.index,
            hue=top_books.index,
            palette="mako",
            legend=False,
            ax=ax3,
        )
        ax3.set_title("Top 10 Buku Paling Populer", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Jumlah Pembaca/Interaksi")
        ax3.set_ylabel("Judul Buku")
        ax3.tick_params(axis="y", labelsize=8)
        st.pyplot(fig3)
        plt.close(fig3)

    with col_b4:
        st.subheader("4. Top 10 Penulis dengan Interaksi Terbanyak")
        top_authors = eda_data["top_authors"]
        fig4, ax4 = plt.subplots(figsize=(6, 4.5))
        sns.barplot(
            x=top_authors.values,
            y=top_authors.index,
            hue=top_authors.index,
            palette="flare",
            legend=False,
            ax=ax4,
        )
        ax4.set_title("Top 10 Penulis dengan Interaksi Terbanyak", fontsize=12, fontweight="bold")
        ax4.set_xlabel("Total Interaksi")
        ax4.set_ylabel("Nama Penulis")
        st.pyplot(fig4)
        plt.close(fig4)


# ===========================================================================
# Train SVD Model (cached, low memory)
# ===========================================================================
dataset_sig = (source_key, stats["explicit_rows"], stats["unique_books_after"])
model_svd, test_rmse, test_mae = train_svd_model(
    explicit_ratings,
    dataset_signature=dataset_sig,
    n_factors=n_factors,
    test_size=test_size,
    random_state=42,
)

# ===========================================================================
# TAB 3: SVD Recommendations & Single Prediction
# ===========================================================================
with tab_rec:
    st.header("Personalized Book Recommendations (SVD)")

    default_user = int(explicit_ratings["User-ID"].iloc[0])
    active_users = [int(u) for u in explicit_ratings["User-ID"].value_counts().head(200).index.tolist()]
    if default_user not in active_users:
        active_users.insert(0, default_user)

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1])
    with col_ctrl1:
        selected_user = st.selectbox(
            "Select an active User-ID (or default notebook sample):",
            options=active_users,
            index=active_users.index(default_user),
        )
    with col_ctrl2:
        custom_user_str = st.text_input(
            "Or enter any specific User-ID:",
            value="",
            placeholder=f"e.g. {default_user}",
        )
    with col_ctrl3:
        top_n = st.slider("Top-N Books", min_value=1, max_value=20, value=5)

    target_user = int(selected_user)
    if custom_user_str.strip():
        try:
            target_user = int(custom_user_str.strip())
        except ValueError:
            st.warning("User-ID must be an integer. Falling back to the selected User-ID.")

    # Show target user's explicit rating history
    user_history = (
        explicit_ratings[explicit_ratings["User-ID"] == target_user]
        .merge(books_lookup[["ISBN", "Book-Title", "Book-Author"]], on="ISBN", how="left")
        .sort_values(by="Book-Rating", ascending=False)[["ISBN", "Book-Title", "Book-Author", "Book-Rating"]]
    )

    with st.expander(f"User {target_user} Explicit Rating History ({len(user_history)} books)", expanded=False):
        if user_history.empty:
            st.write("No explicit ratings found for this User-ID (cold-start user).")
        else:
            st.dataframe(user_history, use_container_width=True, hide_index=True)

    # Top-N Recommendations (Vectorized — instant & OOM-safe)
    if st.button("Generate Top-N Recommendations", type="primary"):
        with st.spinner(f"Generating Top-{top_n} recommendations for User {target_user}..."):
            recs = get_top_n_recommendations_fast(
                model=model_svd,
                user_id=target_user,
                books_lookup=books_lookup,
                explicit_ratings=explicit_ratings,
                n=top_n,
            )

        st.subheader(f"Top-{top_n} Recommended Books for User {target_user}")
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

    st.divider()

    # Single Rating Prediction Simulator
    st.subheader("Single Rating Prediction Simulation")
    default_isbn = str(explicit_ratings["ISBN"].iloc[0])
    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        sim_user = st.number_input("User-ID", value=default_user, step=1)
    with sim_col2:
        sim_isbn = st.text_input("Book ISBN", value=default_isbn).strip().upper()

    if st.button("Predict Rating"):
        pred = model_svd.predict(uid=int(sim_user), iid=sim_isbn)
        actual_match = explicit_ratings[
            (explicit_ratings["User-ID"] == int(sim_user)) & (explicit_ratings["ISBN"] == sim_isbn)
        ]
        book_match = books_lookup[books_lookup["ISBN"] == sim_isbn]
        book_title = book_match["Book-Title"].iloc[0] if not book_match.empty else "Unknown Title"
        actual_val = f"{int(actual_match['Book-Rating'].iloc[0])}" if not actual_match.empty else "Not rated"

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Rating", f"{pred.est:.2f} / 10")
        m2.metric("Actual Rating", actual_val)
        m3.metric("Book Title", book_title)


# ===========================================================================
# TAB 4: Model Evaluation & 5-Fold Cross Validation
# ===========================================================================
with tab_eval:
    st.header("Model Evaluation & Robustness (5-Fold CV)")

    st.subheader(f"Hold-Out Test Split ({int((1 - test_size) * 100)}% Train / {int(test_size * 100)}% Test)")
    e1, e2, e3 = st.columns(3)
    e1.metric("Test RMSE", f"{test_rmse:.4f}")
    e2.metric("Test MAE", f"{test_mae:.4f}")
    e3.metric("SVD Latent Factors", f"{n_factors}")

    st.divider()
    st.subheader("5-Fold Cross Validation")
    st.write(
        "Click below to run 5-Fold Cross Validation on the explicit ratings dataset "
        "to verify model accuracy and stability across splits."
    )

    if st.button("Run 5-Fold Cross Validation"):
        with st.spinner("Running 5-Fold Cross Validation (sequentially to stay within Cloud RAM)..."):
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

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mean RMSE", f"{m_rmse:.4f}")
        k2.metric("Std RMSE", f"{s_rmse:.4f}")
        k3.metric("Mean MAE", f"{m_mae:.4f}")
        k4.metric("Std MAE", f"{s_mae:.4f}")

        st.dataframe(cv_df, use_container_width=True, hide_index=True)