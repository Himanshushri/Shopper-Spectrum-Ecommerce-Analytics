"""
Data Loading, Cleaning, and RFM Feature Engineering for Shopper Spectrum.
"""

import pandas as pd
import numpy as np


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """
    Loads the Online Retail CSV dataset and applies required preprocessing:
    1. Drop rows with missing CustomerID
    2. Exclude cancelled invoices (InvoiceNo starting with 'C')
    3. Remove negative or zero Quantity and UnitPrice
    4. Clean product Descriptions and compute TotalAmount
    """
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="ISO-8859-1")

    # Drop missing CustomerID and Description
    df = df.dropna(subset=["CustomerID", "Description"]).copy()

    # Standardize types
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str).str.strip().str.upper()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])

    # Exclude cancelled invoices (InvoiceNo starting with 'C')
    df = df[~df["InvoiceNo"].str.startswith("C")]

    # Remove negative or zero quantities and unit prices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # Drop exact duplicate rows
    df = df.drop_duplicates()

    # Compute line-item monetary value
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
    return df


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Recency (days since last purchase), Frequency (unique invoices),
    and Monetary (total spend) for every CustomerID.
    """
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
        )
        .reset_index()
    )
    rfm["Monetary"] = rfm["Monetary"].round(2)
    return rfm
