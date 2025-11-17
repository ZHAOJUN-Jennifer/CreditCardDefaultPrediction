from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path("data/processed/credit_default_processed.csv")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "logreg_baseline.pkl"
SCALER_FILE = MODEL_DIR / "scaler.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    df = pd.read_csv(DATA_FILE)
    if "default" not in df.columns:
        raise ValueError("Target column 'default' not found in processed data.")

    X = df.drop(columns=["default"])
    y = df["default"]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def main() -> None:
    print(f"Loading processed data from {DATA_FILE}")
    X_train, X_test, y_train, y_test = load_data()

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Baseline Logistic Regression
    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=-1,
    )

    print("Training Logistic Regression baseline model...")
    clf.fit(X_train_scaled, y_train)

    # Evaluation
    y_pred = clf.predict(X_test_scaled)
    y_proba = clf.predict_proba(X_test_scaled)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    auc = roc_auc_score(y_test, y_proba)
    print(f"ROC AUC: {auc:.3f}")

    # Save model and scaler
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

    print(f"\nSaved model to {MODEL_FILE}")
    print(f"Saved scaler to {SCALER_FILE}")


if __name__ == "__main__":
    main()
