"""
Anomaly Detection Model — Training & Inference
Uses Isolation Forest (unsupervised) to learn normal log patterns
and score new entries for anomalous behavior.

Why Isolation Forest?
- No labeled data required (unsupervised)
- Efficient on high-dimensional data
- Industry standard for IT operations anomaly detection
- Interpretable anomaly scores (-1 to 1 range)
- Handles mixed feature types well
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from feature_engineering import (
    extract_window_features, get_feature_matrix,
    get_feature_names, FEATURE_COLUMNS
)


# ─── Model Configuration ─────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "n_estimators": 200,
    "contamination": 0.05,      # Expected anomaly ratio (~5%)
    "max_samples": "auto",
    "max_features": 1.0,
    "random_state": 42,
    "window_minutes": 5,
    "slide_minutes": 1,
}

# Anomaly score thresholds for severity classification
SEVERITY_THRESHOLDS = {
    "HIGH": -0.15,      # Scores below this → high severity
    "MEDIUM": -0.05,    # Scores between HIGH and this → medium
    # Anything above MEDIUM threshold but still anomalous → LOW
}


# ─── Training ─────────────────────────────────────────────────────────────────

def train_model(logs_df: pd.DataFrame,
                config: dict = None) -> tuple:
    """
    Train the Isolation Forest anomaly detector.

    Args:
        logs_df: Raw log DataFrame (timestamp, log_level, service, source_ip, message)
        config: Model hyperparameters (uses DEFAULT_CONFIG if None)

    Returns:
        Tuple of (model, scaler, features_df, config)
    """
    config = config or DEFAULT_CONFIG.copy()

    print("📊 Extracting windowed features...")
    features_df = extract_window_features(
        logs_df,
        window_minutes=config["window_minutes"],
        slide_minutes=config["slide_minutes"]
    )

    X = get_feature_matrix(features_df)
    print(f"   → {X.shape[0]} windows, {X.shape[1]} features each")

    # Scale features
    print("⚖️  Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    print("🌲 Training Isolation Forest...")
    model = IsolationForest(
        n_estimators=config["n_estimators"],
        contamination=config["contamination"],
        max_samples=config["max_samples"],
        max_features=config["max_features"],
        random_state=config["random_state"],
    )
    model.fit(X_scaled)

    # Score training data
    features_df["anomaly_score"] = model.decision_function(X_scaled)
    features_df["prediction"] = model.predict(X_scaled)  # 1 = normal, -1 = anomaly
    features_df["is_predicted_anomaly"] = (features_df["prediction"] == -1).astype(int)
    features_df["severity"] = features_df["anomaly_score"].apply(classify_severity)

    # Evaluation against ground truth
    if "anomaly_ratio" in features_df.columns:
        ground_truth = (features_df["anomaly_ratio"] > 0.1).astype(int)
        predicted = features_df["is_predicted_anomaly"]
        print("\n📈 Evaluation against ground truth (windows with >10% anomalous entries):")
        print(classification_report(ground_truth, predicted,
                                    target_names=["Normal", "Anomaly"],
                                    zero_division=0))

    n_anomalies = features_df["is_predicted_anomaly"].sum()
    print(f"\n✅ Training complete: {n_anomalies} anomalous windows detected "
          f"({n_anomalies/len(features_df)*100:.1f}%)")

    return model, scaler, features_df, config


def classify_severity(score: float) -> str:
    """Classify anomaly severity based on decision function score."""
    if score < SEVERITY_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif score < SEVERITY_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    elif score < 0:
        return "LOW"
    else:
        return "NORMAL"


# ─── Inference ────────────────────────────────────────────────────────────────

def predict_anomalies(logs_df: pd.DataFrame, model, scaler,
                      window_minutes: int = 5,
                      slide_minutes: int = 1) -> pd.DataFrame:
    """
    Score new log data for anomalies.

    Args:
        logs_df: New log data to analyze
        model: Trained Isolation Forest model
        scaler: Fitted StandardScaler
        window_minutes: Window size (must match training)
        slide_minutes: Slide step (must match training)

    Returns:
        DataFrame with anomaly scores and severity classifications
    """
    features_df = extract_window_features(logs_df, window_minutes, slide_minutes)

    if len(features_df) == 0:
        return features_df

    X = get_feature_matrix(features_df)
    X_scaled = scaler.transform(X)

    features_df["anomaly_score"] = model.decision_function(X_scaled)
    features_df["prediction"] = model.predict(X_scaled)
    features_df["is_predicted_anomaly"] = (features_df["prediction"] == -1).astype(int)
    features_df["severity"] = features_df["anomaly_score"].apply(classify_severity)

    return features_df


# ─── Model Persistence ───────────────────────────────────────────────────────

def save_model(model, scaler, config: dict, path: str = "models/"):
    """Save trained model, scaler, and config to disk."""
    os.makedirs(path, exist_ok=True)

    joblib.dump(model, os.path.join(path, "isolation_forest.joblib"))
    joblib.dump(scaler, os.path.join(path, "scaler.joblib"))

    config["trained_at"] = datetime.now().isoformat()
    config["feature_names"] = get_feature_names()
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"💾 Model saved to {path}")


def load_model(path: str = "models/") -> tuple:
    """Load model, scaler, and config from disk."""
    model = joblib.load(os.path.join(path, "isolation_forest.joblib"))
    scaler = joblib.load(os.path.join(path, "scaler.joblib"))

    with open(os.path.join(path, "config.json"), "r") as f:
        config = json.load(f)

    print(f"📂 Model loaded from {path} (trained: {config.get('trained_at', 'unknown')})")
    return model, scaler, config


# ─── CLI Entry Point ─────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train anomaly detection model")
    parser.add_argument("--data", "-d", default="data/server_logs.csv",
                        help="Path to log CSV file")
    parser.add_argument("--model-dir", "-m", default="models/",
                        help="Directory to save model artifacts")
    parser.add_argument("--contamination", type=float, default=0.05,
                        help="Expected anomaly fraction (default: 0.05)")
    parser.add_argument("--window", type=int, default=5,
                        help="Window size in minutes (default: 5)")
    args = parser.parse_args()

    # Load data
    print(f"📂 Loading logs from {args.data}...")
    df = pd.read_csv(args.data)
    print(f"   → {len(df):,} log entries loaded")

    # Configure and train
    config = DEFAULT_CONFIG.copy()
    config["contamination"] = args.contamination
    config["window_minutes"] = args.window

    model, scaler, features_df, config = train_model(df, config)

    # Save
    save_model(model, scaler, config, args.model_dir)

    # Save scored features for analysis
    features_df.to_csv(os.path.join(args.model_dir, "scored_windows.csv"), index=False)
    print(f"📊 Scored windows saved to {args.model_dir}/scored_windows.csv")


if __name__ == "__main__":
    main()
