"""Schema and value checks for the input and processed datasets."""
REQUIRED_COLUMNS = {
    "atm": {"atm_id", "atm_name", "city", "latitude", "longitude", "risk_zone"},
    "complaints": {"complaint_id", "customer_id", "atm_id", "complaint_date",
                   "complaint_type", "description", "status"},
    "withdrawals": {"transaction_id", "account_id", "atm_id", "transaction_timestamp",
                    "amount", "channel", "transaction_status", "fraud_label"},
}

def validate_datasets(data):
    errors = []
    for name, required in REQUIRED_COLUMNS.items():
        if name not in data:
            errors.append(f"Missing dataset: {name}")
            continue
        missing = required - set(data[name].columns)
        if missing:
            errors.append(f"{name}: missing required columns {sorted(missing)}")
    if errors:
        return False, errors

    atm_ids = set(data["atm"]["atm_id"].dropna().astype(str))
    for name in ["complaints", "withdrawals"]:
        unknown = set(data[name]["atm_id"].dropna().astype(str)) - atm_ids
        if unknown:
            errors.append(f"{name}: unknown atm_id values: {sorted(unknown)[:10]}")

    if (data["withdrawals"]["amount"].dropna() < 0).any():
        errors.append("withdrawals: amount cannot be negative")
    labels = set(data["withdrawals"]["fraud_label"].dropna().unique())
    if not labels.issubset({0, 1, 0.0, 1.0}):
        errors.append("withdrawals: fraud_label must contain only 0 or 1")
    if data["atm"]["atm_id"].duplicated().any():
        errors.append("atm: atm_id values must be unique")
    return len(errors) == 0, errors
