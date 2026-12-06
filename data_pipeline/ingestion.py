"""Load the raw CSV files used by the cybercrime analytics pipeline."""
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "datasets"

def load_datasets(data_dir: Path = DATA_DIR):
    """Return the ATM, complaint and withdrawal tables as pandas DataFrames."""
    required = {
        "atm": data_dir / "atm_location.csv",
        "complaints": data_dir / "complaints.csv",
        "withdrawals": data_dir / "withdrawal_events.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing dataset file(s): " + ", ".join(missing))
    return {name: pd.read_csv(path) for name, path in required.items()}
