# 🛒 Shopper Spectrum: Customer Segmentation & Product Recommendations

An end-to-end E-Commerce & Retail Analytics project combining **RFM-based Unsupervised Clustering (KMeans)** and **Item-Based Collaborative Filtering (Cosine Similarity)**, deployed as an interactive dark-mode **Streamlit** web application.

---

## 📌 Problem Statement & Business Use Cases
- **Targeted Marketing:** Segment customers into *High-Value*, *Regular*, *Occasional*, and *At-Risk* groups using Recency, Frequency, and Monetary (RFM) behavior.
- **Personalized Recommendations:** Suggest top-5 similar products based on historical co-purchase patterns.
- **Churn Prevention:** Identify *At-Risk* customers early for retention campaigns.

---

## 🗂️ Project Structure
```text
shopper_spectrum/
├── app.py                                           # Unified dark-mode Streamlit app (Recommender + Segmentation + Insights)
├── notebooks/
│   └── shopper_spectrum_eda_and_modeling.ipynb      # Complete EDA, RFM clustering & collaborative filtering notebook
├── src/
│   ├── __init__.py
│   ├── preprocess.py                                # Data cleaning (CustomerID, cancelled 'C' invoices, >0 qty/price) & RFM
│   └── train_models.py                              # EDA plots, Elbow/Silhouette KMeans training, Cosine Similarity export
├── data/                                            # Place online_retail.csv here (ignored by git)
├── models/                                          # Saved scaler.pkl, kmeans_model.pkl, cluster_metadata.json, product_recommendations.json
├── outputs/                                         # Auto-generated EDA & clustering plots (.png)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models & Generate EDA Plots
Place your `online_retail.csv` dataset inside the `data/` folder and run:
```bash
python -m src.train_models --data data/online_retail.csv
```
*(Or run all cells inside `notebooks/shopper_spectrum_eda_and_modeling.ipynb`.)*

### 3. Launch the Streamlit App
```bash
streamlit run app.py
```

---

## 👤 Author
**Himanshu Shrivastava**  
AI/ML Intern — Labmentix
