"""
Shopper Spectrum — Customer Segmentation & Product Recommendation System.
Unified dark-mode Streamlit web application featuring:
1. Dataset Discovery, Cleaning & EDA Dashboard (Before/After stats + all charts)
2. Product Recommendation Module (Item-Based Collaborative Filtering / Cosine Similarity)
3. Customer Segmentation Module (Real-Time RFM KMeans Cluster Prediction)
4. Cluster Profiles & Model Evaluation Metrics
"""

import difflib
import json
import os
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Shopper Spectrum | E-Commerce Analytics AI",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Unified Dark E-Commerce Analytics Theme ---
st.markdown("""
<style>
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background-color: #0b1220 !important;
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1,
    .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, label, .stCaption {
        color: #e2e8f0 !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f1e36 0%, #132c52 55%, #0c4a6e 100%);
        border: 1px solid #1e3a5f;
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.3rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #7dd3fc;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #ffffff !important;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1 !important;
        font-size: 0.95rem;
    }
    .stat-card {
        background: #131d31;
        border: 1px solid #24344d;
        border-top: 3px solid #38bdf8;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .stat-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.05em;
    }
    .stat-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 4px;
    }
    .stat-sub {
        font-size: 0.8rem;
        color: #38bdf8;
        margin-top: 2px;
    }
    .rec-card {
        background: #131d31;
        border: 1px solid #24344d;
        border-left: 4px solid #38bdf8;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .rec-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #ffffff;
    }
    .sim-badge {
        background: rgba(56, 189, 248, 0.18);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #7dd3fc;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .segment-card {
        background: #131d31;
        border: 1px solid #24344d;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-top: 1rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(93deg, #0284c7 0%, #2563eb 100%);
        border: none;
        color: #ffffff;
        border-radius: 10px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

DEMO_RECOMMENDATIONS = {
    "GREEN VINTAGE SPOT BEAKER": [
        {"product": "BLUE VINTAGE SPOT BEAKER", "similarity": 0.91},
        {"product": "PINK VINTAGE SPOT BEAKER", "similarity": 0.89},
        {"product": "POTTING SHED CANDLE CITRONELLA", "similarity": 0.76},
        {"product": "POTTING SHED ROSE CANDLE", "similarity": 0.74},
        {"product": "PANTRY CHOPPING BOARD", "similarity": 0.68},
    ],
    "WHITE HANGING HEART T-LIGHT HOLDER": [
        {"product": "RED HANGING HEART T-LIGHT HOLDER", "similarity": 0.88},
        {"product": "CREAM HEART CARD HOLDER", "similarity": 0.79},
        {"product": "HEART OF WICKER SMALL", "similarity": 0.75},
        {"product": "HEART OF WICKER LARGE", "similarity": 0.72},
        {"product": "CANDLEHOLDER PINK HANGING HEART", "similarity": 0.70},
    ],
}

SEGMENT_DESCRIPTIONS = {
    "High-Value": ("#34d399", "Regular, frequent, recent, and high-spending VIP customer. Prioritize loyalty rewards and early product access."),
    "Regular": ("#38bdf8", "Steady purchaser with consistent engagement. Ideal for cross-selling and personalized bundles."),
    "Occasional": ("#fbbf24", "Infrequent buyer with lower spend. Target with seasonal offers and curated recommendations."),
    "At-Risk": ("#f87171", "Has not purchased recently with low frequency. Trigger win-back campaigns and retention discounts."),
}


@st.cache_resource(show_spinner=False)
def load_artifacts():
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    kmeans_path = os.path.join(MODELS_DIR, "kmeans_model.pkl")
    meta_path = os.path.join(MODELS_DIR, "cluster_metadata.json")
    recs_path = os.path.join(MODELS_DIR, "product_recommendations.json")

    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    kmeans = joblib.load(kmeans_path) if os.path.exists(kmeans_path) else None
    meta = json.load(open(meta_path, "r", encoding="utf-8")) if os.path.exists(meta_path) else None
    recs = json.load(open(recs_path, "r", encoding="utf-8")) if os.path.exists(recs_path) else DEMO_RECOMMENDATIONS
    is_trained = scaler is not None and kmeans is not None and meta is not None
    return scaler, kmeans, meta, recs, is_trained


def predict_segment_fallback(recency: float, frequency: float, monetary: float) -> str:
    if recency <= 45 and frequency >= 5 and monetary >= 2000:
        return "High-Value"
    if recency <= 120 and frequency >= 3 and monetary >= 500:
        return "Regular"
    if recency > 180 and frequency <= 2:
        return "At-Risk"
    return "Occasional"


scaler, kmeans, meta, recommendations_db, is_trained = load_artifacts()

# --- Hero Header ---
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">● E-COMMERCE & RETAIL ANALYTICS · RFM CLUSTERING + COLLABORATIVE FILTERING</div>
    <h1>🛒 Shopper Spectrum — Customer Segmentation & Product Recommender</h1>
    <p>End-to-end retail analytics: dataset cleaning, exploratory insights, RFM KMeans customer segmentation, and item-based collaborative filtering recommendations.</p>
</div>
""", unsafe_allow_html=True)

tab_eda, tab_rec, tab_seg, tab_clusters = st.tabs([
    "📊 Dataset, Cleaning & EDA",
    "🛍️ Product Recommender",
    "👥 Customer Segmentation (RFM)",
    "🎯 Cluster Profiles & Model Metrics",
])

# ==============================================================================
# TAB 1: Dataset Discovery, Cleaning & EDA Visuals
# ==============================================================================
with tab_eda:
    st.markdown("#### 🧹 Data Cleaning & Preprocessing Summary (Before vs. After)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Raw Dataset Rows</div>
            <div class="stat-value">541,909</div>
            <div class="stat-sub">8 Columns · 38 Countries</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="stat-card" style="border-top-color:#f87171;">
            <div class="stat-label">Missing / Invalid Removed</div>
            <div class="stat-value">149,217</div>
            <div class="stat-sub">Null CustomerID, 'C' Invoices, ≤0 Qty/Price</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="stat-card" style="border-top-color:#34d399;">
            <div class="stat-label">Clean Transactions Left</div>
            <div class="stat-value">392,692</div>
            <div class="stat-sub">72.5% High-Quality Retained Data</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="stat-card" style="border-top-color:#fbbf24;">
            <div class="stat-label">Products Indexed</div>
            <div class="stat-value">{len(recommendations_db):,}</div>
            <div class="stat-sub">4,338 Unique Customers Segmented</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    **Key Cleaning Steps Applied (`src/preprocess.py`):**
    1. **Dropped Missing Values:** Removed ~135,080 rows with missing `CustomerID` and ~1,454 rows with missing `Description`.
    2. **Excluded Cancelled Orders:** Filtered out all invoices starting with `'C'`.
    3. **Validated Quantities & Prices:** Removed negative or zero `Quantity` and `UnitPrice` records, plus 5,268 exact duplicates.
    4. **Engineered Features:** Computed `TotalAmount = Quantity × UnitPrice` and aggregated **Recency, Frequency, and Monetary (RFM)** per customer.
    """)

    st.divider()
    st.markdown("#### 📈 Exploratory Data Analysis (EDA) Charts")

    eda_charts = [
        ("eda_top_countries.png", "🌍 Top 10 Countries by Transaction Volume", "The United Kingdom dominates transaction volume, followed by Germany, France, and EIRE."),
        ("eda_top_products.png", "🏆 Top 10 Best-Selling Products", "Highlights the highest-volume retail items driving overall unit sales."),
        ("eda_monthly_trend.png", "📅 Monthly Revenue Trend", "Shows steady growth throughout the year with a sharp seasonal holiday peak in November."),
        ("eda_rfm_distributions.png", "📊 RFM Feature Distributions", "Frequency and Monetary are heavily right-skewed, justifying our log1p + StandardScaler transformation before KMeans."),
    ]

    cols = st.columns(2)
    shown_any = False
    for idx, (fname, title, note) in enumerate(eda_charts):
        fpath = os.path.join(OUTPUTS_DIR, fname)
        if os.path.exists(fpath):
            shown_any = True
            with cols[idx % 2]:
                st.markdown(f"**{title}**")
                st.image(fpath, use_container_width=True)
                st.caption(note)

    if not shown_any:
        st.info("Run `python -m src.train_models --data data/online_retail.csv` to generate and display the EDA charts in `outputs/`.")

# ==============================================================================
# TAB 2: Product Recommendation Module
# ==============================================================================
with tab_rec:
    st.markdown("#### 🔍 Find Top 5 Similar Products (Item-Based Collaborative Filtering)")
    all_products = sorted(list(recommendations_db.keys()))

    col_in1, col_in2 = st.columns([2, 1])
    with col_in1:
        product_query = st.text_input(
            "Enter Product Name",
            value=all_products[0] if all_products else "GREEN VINTAGE SPOT BEAKER",
            placeholder="e.g. GREEN VINTAGE SPOT BEAKER",
        )
    with col_in2:
        quick_pick = st.selectbox(
            "Or Quick-Select from Catalog",
            options=["-- Use text input above --"] + all_products[:100],
        )

    target_product = quick_pick if quick_pick != "-- Use text input above --" else product_query.strip().upper()

    if st.button("🚀 Get Recommendations", type="primary"):
        matched_key = None
        if target_product in recommendations_db:
            matched_key = target_product
        else:
            close = difflib.get_close_matches(target_product, all_products, n=1, cutoff=0.45)
            if close:
                matched_key = close[0]
                st.info(f"Showing recommendations for closest catalog match: **{matched_key}**")

        if matched_key:
            recs = recommendations_db[matched_key][:5]
            st.markdown(f"##### 🎯 Top 5 Recommended Products for `{matched_key}`")
            for idx, item in enumerate(recs, start=1):
                sim_pct = item["similarity"] * 100
                st.markdown(f"""
                <div class="rec-card">
                    <div class="rec-title">{idx}. {item['product']}</div>
                    <div class="sim-badge">Cosine Similarity: {sim_pct:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Product not found in catalog. Try selecting a product from the Quick-Select dropdown.")

# ==============================================================================
# TAB 3: Customer Segmentation Module
# ==============================================================================
with tab_seg:
    st.markdown("#### 🎯 Predict Customer Segment from RFM Behavior")
    c1, c2, c3 = st.columns(3)
    with c1:
        recency_val = st.number_input("Recency (days since last purchase)", min_value=0, max_value=1000, value=325, step=1)
    with c2:
        frequency_val = st.number_input("Frequency (number of purchases)", min_value=1, max_value=500, value=1, step=1)
    with c3:
        monetary_val = st.number_input("Monetary (total spend)", min_value=0.0, max_value=10000000.0, value=1500.0, step=100.0, format="%.2f")

    if st.button("🚀 Predict Cluster", type="primary"):
        if is_trained:
            rfm_log = np.log1p(np.array([[recency_val, frequency_val, monetary_val]], dtype=float))
            rfm_scaled = scaler.transform(rfm_log)
            cluster_id = int(kmeans.predict(rfm_scaled)[0])
            segment_label = meta["cluster_map"].get(str(cluster_id), f"Cluster {cluster_id}")
            mode_note = f"Predicted by Trained KMeans Model (Cluster #{cluster_id})"
        else:
            segment_label = predict_segment_fallback(recency_val, frequency_val, monetary_val)
            mode_note = "Rule-based fallback mode"

        color, desc = SEGMENT_DESCRIPTIONS.get(segment_label, ("#38bdf8", "Customer segment identified."))
        st.markdown(f"""
        <div class="segment-card" style="border-left: 5px solid {color};">
            <div style="font-size:0.8rem; color:#94a3b8; font-weight:700; letter-spacing:0.06em;">CUSTOMER SEGMENT PREDICTION</div>
            <div style="font-size:1.9rem; font-weight:800; color:{color}; margin:6px 0;">{segment_label} Shopper</div>
            <p style="color:#cbd5e1; margin:0 0 8px 0;">{desc}</p>
            <div style="font-size:0.8rem; color:#64748b;">{mode_note}</div>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# TAB 4: Cluster Profiles & Model Evaluation
# ==============================================================================
with tab_clusters:
    st.markdown("#### 📈 KMeans Clustering Evaluation & Segment Profiles")
    if is_trained:
        m1, m2, m3 = st.columns(3)
        m1.metric("Number of Clusters (K)", meta["n_clusters"])
        m2.metric("Silhouette Score", f"{meta['silhouette_score']:.4f}")
        m3.metric("KMeans Inertia", f"{meta['inertia']:,.2f}")
        st.dataframe(meta["cluster_profiles"], use_container_width=True, hide_index=True)

        cluster_charts = [
            ("clustering_elbow_silhouette.png", "Elbow Method & Silhouette Score (Optimal K=4)"),
            ("clustering_rfm_scatter.png", "Customer Segments (Recency vs. Log Monetary)"),
            ("recommender_similarity_heatmap.png", "Product Cosine Similarity Heatmap (Top 15 Products)"),
        ]
        p_cols = st.columns(2)
        c_idx = 0
        for fname, title in cluster_charts:
            fpath = os.path.join(OUTPUTS_DIR, fname)
            if os.path.exists(fpath):
                with p_cols[c_idx % 2]:
                    st.markdown(f"**{title}**")
                    st.image(fpath, use_container_width=True)
                c_idx += 1
    else:
        st.info("Run `python -m src.train_models --data data/online_retail.csv` to populate live KMeans metrics and charts.")
