"""Clean and standardize raw cybercrime datasets."""
import pandas as pd

def _clean_text_columns(df):
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return df

def preprocess_atm(atm):
    df = _clean_text_columns(atm).drop_duplicates(subset=["atm_id"])
    for col in ["latitude", "longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["risk_zone"] = df["risk_zone"].str.lower()
    return df

def preprocess_complaints(complaints):
    df = _clean_text_columns(complaints).drop_duplicates(subset=["complaint_id"])
    df["complaint_date"] = pd.to_datetime(df["complaint_date"], errors="coerce")
    df["complaint_type"] = df["complaint_type"].str.lower().str.replace(" ", "_")
    df["status"] = df["status"].str.lower()
    return df

def preprocess_withdrawals(withdrawals):
    df = _clean_text_columns(withdrawals).drop_duplicates(subset=["transaction_id"])
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["fraud_label"] = pd.to_numeric(df["fraud_label"], errors="coerce")
    df["channel"] = df["channel"].str.upper()
    df["transaction_status"] = df["transaction_status"].str.lower()
    return df

def preprocess_all(data):
    return {
        "atm": preprocess_atm(data["atm"]),
        "complaints": preprocess_complaints(data["complaints"]),
        "withdrawals": preprocess_withdrawals(data["withdrawals"]),
    }
