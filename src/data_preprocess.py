import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
RAW_FILE = DATA_DIR / "raw" / "UCI_Credit_Card.csv"  
PROCESSED_FILE = DATA_DIR / "processed" / "credit_default_processed.csv"

RAW_TARGET_COL = "default.payment.next.month"
TARGET_COL = "default"


def load_raw() -> pd.DataFrame:
    """Load raw CSV from data/raw."""
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw data file not found: {RAW_FILE}")
    return pd.read_csv(RAW_FILE)


def clean_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Clean categorical variables like EDUCATION and MARRIAGE."""
    df = df.copy()

    # EDUCATION: 1 = graduate school, 2 = university, 3 = high school, 4 = others
    # Values 0, 5, 6 are invalid -> map to 4 (others)
    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})

    # MARRIAGE: 1 = married, 2 = single, 3 = others
    # Value 0 is invalid -> map to 3 (others)
    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning and target renaming."""
    df = df.copy()

    # Rename target column
    if RAW_TARGET_COL in df.columns:
        df = df.rename(columns={RAW_TARGET_COL: TARGET_COL})
    elif TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column not found. Expected '{RAW_TARGET_COL}' or '{TARGET_COL}'."
        )

    # Drop ID-like column
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    # Clean categoricals
    df = clean_categorical(df)

    # Drop rows with missing values (if any)
    df = df.dropna()

    # Ensure target is integer 0/1
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    return df


def main() -> None:
    print(f"[INFO] Loading raw data from {RAW_FILE}")
    df_raw = load_raw()

    print("[INFO] Preprocessing data...")
    df_processed = preprocess(df_raw)

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(PROCESSED_FILE, index=False)
    print(f"[INFO] Saved processed data to {PROCESSED_FILE}")
    print("[INFO] Processed data shape:", df_processed.shape)


if __name__ == "__main__":
    main()
