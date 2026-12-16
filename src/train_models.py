"""
End-to-End Training Pipeline for Shopper Spectrum:
1. Cleans Online Retail transaction data
2. Generates EDA & Clustering plots (Country volume, Top products, Monthly trend, Elbow, RFM clusters)
3. Trains KMeans on log-transformed + StandardScaled RFM features & maps clusters to labels:
   High-Value, Regular, Occasional, At-Risk
4. Builds Item-Based Collaborative Filtering (Cosine Similarity) and exports compact
   top-5 recommendations JSON (GitHub & Streamlit Cloud friendly)
"""

import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import load_and_clean_data, compute_rfm


def generate_eda_plots(df: pd.DataFrame, rfm: pd.DataFrame, output_dir: str = "outputs") -> None:
    """Generates and saves key EDA visualizations."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Top 10 Countries by Transaction Volume
    plt.figure(figsize=(10, 5))
    top_countries = df["Country"].value_counts().head(10)
    sns.barplot(x=top_countries.values, y=top_countries.index, palette="Blues_r")
    plt.title("Top 10 Countries by Transaction Volume")
    plt.xlabel("Number of Transactions")
    plt.ylabel("Country")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_top_countries.png"), dpi=150)
    plt.close()

    # 2. Top 10 Best-Selling Products
    plt.figure(figsize=(10, 5))
    top_products = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)
    sns.barplot(x=top_products.values, y=top_products.index, palette="viridis")
    plt.title("Top 10 Best-Selling Products (by Quantity)")
    plt.xlabel("Total Quantity Sold")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_top_products.png"), dpi=150)
    plt.close()

    # 3. Monthly Revenue Trend
    plt.figure(figsize=(10, 4.5))
    monthly = df.set_index("InvoiceDate").resample("ME")["TotalAmount"].sum()
    plt.plot(monthly.index, monthly.values, marker="o", linewidth=2, color="#0284c7")
    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Total Revenue")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_monthly_trend.png"), dpi=150)
    plt.close()

    # 4. RFM Distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(rfm["Recency"], bins=30, kde=True, ax=axes[0], color="#38bdf8")
    axes[0].set_title("Recency Distribution (Days)")
    sns.histplot(np.log1p(rfm["Frequency"]), bins=30, kde=True, ax=axes[1], color="#34d399")
    axes[1].set_title("Log(Frequency) Distribution")
    sns.histplot(np.log1p(rfm["Monetary"]), bins=30, kde=True, ax=axes[2], color="#f59e0b")
    axes[2].set_title("Log(Monetary) Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_rfm_distributions.png"), dpi=150)
    plt.close()


def assign_segment_labels(cluster_summary: pd.DataFrame) -> dict:
    """
    Dynamically maps 4 KMeans cluster IDs to business segment labels
    (High-Value, Regular, Occasional, At-Risk) based on RFM averages.
    """
    summary = cluster_summary.copy()
    # Higher score = better customer (low recency, high frequency, high monetary)
    summary["score"] = (
        summary["Monetary"].rank(ascending=True)
        + summary["Frequency"].rank(ascending=True)
        + summary["Recency"].rank(ascending=False)
    )
    ordered_ids = summary.sort_values("score", ascending=False).index.tolist()
    labels = ["High-Value", "Regular", "Occasional", "At-Risk"]
    return {int(cid): labels[idx] for idx, cid in enumerate(ordered_ids)}


def train_rfm_clustering(rfm: pd.DataFrame, models_dir: str = "models", output_dir: str = "outputs"):
    """
    Applies log1p + StandardScaler, evaluates K=2..8 (Elbow + Silhouette),
    trains KMeans(n_clusters=4), saves model artifacts and cluster visualizations.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    rfm_log = np.log1p(rfm[["Recency", "Frequency", "Monetary"]].clip(lower=0))
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)

    # Elbow & Silhouette analysis
    k_range = list(range(2, 9))
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        preds = km.fit_predict(rfm_scaled)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(rfm_scaled, preds)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(k_range, inertias, marker="o", color="#0284c7")
    axes[0].set_title("Elbow Method (Inertia vs. K)")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(k_range, silhouettes, marker="o", color="#10b981")
    axes[1].set_title("Silhouette Score vs. K")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "clustering_elbow_silhouette.png"), dpi=150)
    plt.close()

    # Train final 4-cluster KMeans model
    final_k = 4
    kmeans = KMeans(n_clusters=final_k, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)
    final_sil = float(silhouette_score(rfm_scaled, rfm["Cluster"]))

    cluster_summary = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean().round(2)
    cluster_map = assign_segment_labels(cluster_summary)
    rfm["Segment"] = rfm["Cluster"].map(cluster_map)

    # Save 2D Cluster Scatter Plot (Recency vs. Monetary)
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=rfm,
        x="Recency",
        y="Monetary",
        hue="Segment",
        size="Frequency",
        sizes=(20, 300),
        alpha=0.75,
        palette="viridis",
    )
    plt.yscale("log")
    plt.title("Customer Segments (Recency vs. Log Monetary)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "clustering_rfm_scatter.png"), dpi=150)
    plt.close()

    # Save artifacts
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(kmeans, os.path.join(models_dir, "kmeans_model.pkl"))

    profile_records = []
    for cid, row in cluster_summary.iterrows():
        profile_records.append({
            "cluster_id": int(cid),
            "segment": cluster_map[int(cid)],
            "customer_count": int((rfm["Cluster"] == cid).sum()),
            "avg_recency_days": float(row["Recency"]),
            "avg_frequency": float(row["Frequency"]),
            "avg_monetary": float(row["Monetary"]),
        })

    meta = {
        "n_clusters": final_k,
        "silhouette_score": round(final_sil, 4),
        "inertia": round(float(kmeans.inertia_), 2),
        "cluster_map": {str(k): v for k, v in cluster_map.items()},
        "cluster_profiles": profile_records,
    }
    with open(os.path.join(models_dir, "cluster_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"KMeans (K={final_k}) saved! Silhouette Score: {final_sil:.4f}")
    return meta


def build_item_recommender(df: pd.DataFrame, models_dir: str = "models", output_dir: str = "outputs", top_n: int = 5):
    """
    Builds Item-Based Collaborative Filtering using Cosine Similarity on a
    CustomerID x Description matrix and exports compact top-5 recommendations per product.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Filter to products purchased at least 5 times for clean, meaningful recommendations
    product_counts = df.groupby("Description")["InvoiceNo"].nunique()
    popular_products = product_counts[product_counts >= 5].index
    filtered_df = df[df["Description"].isin(popular_products)]

    pivot = filtered_df.pivot_table(
        index="CustomerID", columns="Description", values="Quantity", aggfunc="sum", fill_value=0
    )
    # Convert to binary purchase indicator (or keep quantities) for cosine similarity
    item_matrix = pivot.T  # shape: (n_products, n_customers)
    sim_matrix = cosine_similarity(item_matrix)
    product_names = item_matrix.index.tolist()

    # Save top-15 product similarity heatmap for EDA
    top15 = product_counts.sort_values(ascending=False).head(15).index
    top15_idx = [product_names.index(p) for p in top15 if p in product_names]
    if len(top15_idx) >= 5:
        sub_sim = sim_matrix[np.ix_(top15_idx, top15_idx)]
        short_labels = [product_names[i][:22] for i in top15_idx]
        plt.figure(figsize=(10, 8))
        sns.heatmap(sub_sim, xticklabels=short_labels, yticklabels=short_labels, cmap="YlGnBu")
        plt.title("Product Similarity Heatmap (Top 15 Products)")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "recommender_similarity_heatmap.png"), dpi=150)
        plt.close()

    # Export compact top-5 lookup dictionary (small JSON file -> instant Streamlit Cloud loads!)
    recommendations = {}
    for idx, prod in enumerate(product_names):
        scores = sim_matrix[idx]
        top_indices = np.argsort(scores)[::-1]
        recs = []
        for j in top_indices:
            if j == idx:
                continue
            recs.append({
                "product": product_names[j],
                "similarity": round(float(scores[j]), 4),
            })
            if len(recs) >= top_n:
                break
        recommendations[prod] = recs

    out_path = os.path.join(models_dir, "product_recommendations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(recommendations, f)

    print(f"Saved item-based collaborative filtering recommendations for {len(recommendations)} products -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train Shopper Spectrum Clustering & Recommender Models")
    parser.add_argument("--data", type=str, required=True, help="Path to online_retail.csv")
    args = parser.parse_args()

    print("=== 1. Loading & Cleaning Dataset ===")
    df = load_and_clean_data(args.data)
    print(f"Cleaned rows: {len(df):,} | Unique Customers: {df['CustomerID'].nunique():,} | Unique Products: {df['Description'].nunique():,}")

    print("=== 2. Computing RFM Features ===")
    rfm = compute_rfm(df)

    print("=== 3. Generating EDA Visualizations ===")
    generate_eda_plots(df, rfm, output_dir="outputs")

    print("=== 4. Training RFM KMeans Clustering ===")
    train_rfm_clustering(rfm, models_dir="models", output_dir="outputs")

    print("=== 5. Building Item-Based Collaborative Filtering Recommender ===")
    build_item_recommender(df, models_dir="models", output_dir="outputs", top_n=5)

    print("\nAll models and visualizations generated successfully!")


if __name__ == "__main__":
    main()
