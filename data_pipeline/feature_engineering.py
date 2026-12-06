"""Create transaction-level features for exploratory analysis/model training."""
import pandas as pd

def build_features(data):
    withdrawals = data["withdrawals"].copy()
    atm = data["atm"].copy()
    complaints = data["complaints"].copy()

    # Complaint counts by ATM, based only on the supplied complaint records.
    complaint_counts = (
        complaints.groupby("atm_id").size().rename("atm_complaint_count").reset_index()
        if not complaints.empty else
        pd.DataFrame(columns=["atm_id", "atm_complaint_count"])
    )
    result = withdrawals.merge(atm, on="atm_id", how="left", validate="many_to_one")
    result = result.merge(complaint_counts, on="atm_id", how="left")
    result["atm_complaint_count"] = result["atm_complaint_count"].fillna(0).astype(int)

    ts = result["transaction_timestamp"]
    result["transaction_hour"] = ts.dt.hour
    result["transaction_day"] = ts.dt.day
    result["transaction_weekday"] = ts.dt.dayofweek
    result["is_weekend"] = result["transaction_weekday"].isin([5, 6]).astype(int)
    result["is_night_transaction"] = ts.dt.hour.isin([0, 1, 2, 3, 4, 5]).astype(int)
    result["is_high_amount"] = (result["amount"] >= 5000).astype(int)
    result["is_failed_transaction"] = (result["transaction_status"] == "failed").astype(int)
    result["risk_zone"] = result["risk_zone"].fillna("unknown").str.lower()
    result["risk_zone_code"] = result["risk_zone"].map(
        {"low": 0, "medium": 1, "high": 2}
    ).fillna(-1).astype(int)

    # This is a transparent rule-based indicator for review, not a trained prediction.
    result["review_flag"] = (
        (result["is_night_transaction"] == 1) &
        ((result["is_high_amount"] == 1) | (result["is_failed_transaction"] == 1))
    ).astype(int)
    return result
