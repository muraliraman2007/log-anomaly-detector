"""
Feature Engineering Pipeline
Transforms raw log entries into structured ML features using sliding time windows.

Features extracted per time window:
- Temporal: hour_of_day, is_business_hours, minute_of_hour
- Volume: log_count, logs_per_second
- Severity: error_rate, critical_count, warn_ratio, severity_score
- Diversity: unique_services, unique_ips, unique_messages
- Pattern: message_repetition_rate, top_message_frequency, ip_concentration
- Trend: error_rate_delta (change vs previous window)
"""

import pandas as pd
import numpy as np
from typing import Optional


# ─── Constants ────────────────────────────────────────────────────────────────

LOG_LEVEL_SEVERITY = {
    "DEBUG": 0,
    "INFO": 1,
    "WARN": 2,
    "ERROR": 3,
    "CRITICAL": 4
}

FEATURE_COLUMNS = [
    "hour_of_day", "is_business_hours", "minute_of_hour",
    "log_count", "logs_per_second",
    "error_rate", "critical_count", "warn_ratio", "severity_score",
    "unique_services", "unique_ips", "unique_messages",
    "message_repetition_rate", "top_message_frequency", "ip_concentration",
    "error_rate_delta"
]


# ─── Per-Entry Features ──────────────────────────────────────────────────────

def add_entry_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-entry features for individual log scoring."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["minute_of_hour"] = df["timestamp"].dt.minute
    df["is_business_hours"] = df["hour_of_day"].between(8, 18).astype(int)
    df["severity_num"] = df["log_level"].map(LOG_LEVEL_SEVERITY).fillna(1)
    df["is_error"] = (df["log_level"].isin(["ERROR", "CRITICAL"])).astype(int)
    return df


# ─── Windowed Feature Extraction ─────────────────────────────────────────────

def extract_window_features(df: pd.DataFrame,
                            window_minutes: int = 5,
                            slide_minutes: int = 1) -> pd.DataFrame:
    """
    Extract features using sliding time windows.

    Args:
        df: DataFrame with parsed log entries
        window_minutes: Size of each analysis window in minutes
        slide_minutes: How far the window slides each step

    Returns:
        DataFrame with one row per window, containing engineered features
    """
    df = add_entry_features(df)

    start_time = df["timestamp"].min()
    end_time = df["timestamp"].max()
    window_size = pd.Timedelta(minutes=window_minutes)
    slide_size = pd.Timedelta(minutes=slide_minutes)

    windows = []
    prev_error_rate = 0.0
    current_start = start_time

    while current_start + window_size <= end_time:
        current_end = current_start + window_size
        mask = (df["timestamp"] >= current_start) & (df["timestamp"] < current_end)
        window_df = df[mask]

        if len(window_df) == 0:
            current_start += slide_size
            continue

        # Temporal features
        mid_time = current_start + window_size / 2
        hour = mid_time.hour
        minute = mid_time.minute
        is_biz = 1 if 8 <= hour <= 18 else 0

        # Volume features
        log_count = len(window_df)
        logs_per_second = log_count / (window_minutes * 60)

        # Severity features
        error_count = window_df["is_error"].sum()
        error_rate = error_count / log_count if log_count > 0 else 0
        critical_count = (window_df["log_level"] == "CRITICAL").sum()
        warn_count = (window_df["log_level"] == "WARN").sum()
        warn_ratio = warn_count / log_count if log_count > 0 else 0
        severity_score = window_df["severity_num"].mean()

        # Diversity features
        unique_services = window_df["service"].nunique()
        unique_ips = window_df["source_ip"].nunique()
        unique_messages = window_df["message"].nunique()

        # Pattern features
        msg_counts = window_df["message"].value_counts()
        top_msg_freq = msg_counts.iloc[0] / log_count if log_count > 0 else 0
        message_repetition = 1 - (unique_messages / log_count) if log_count > 1 else 0
        ip_counts = window_df["source_ip"].value_counts()
        ip_concentration = ip_counts.iloc[0] / log_count if log_count > 0 else 0

        # Trend features
        error_rate_delta = error_rate - prev_error_rate
        prev_error_rate = error_rate

        # Ground truth (for evaluation only — not used in training)
        anomaly_ratio = window_df["is_anomaly"].mean() if "is_anomaly" in window_df.columns else 0

        windows.append({
            "window_start": current_start,
            "window_end": current_end,
            "hour_of_day": hour,
            "minute_of_hour": minute,
            "is_business_hours": is_biz,
            "log_count": log_count,
            "logs_per_second": logs_per_second,
            "error_rate": error_rate,
            "critical_count": critical_count,
            "warn_ratio": warn_ratio,
            "severity_score": severity_score,
            "unique_services": unique_services,
            "unique_ips": unique_ips,
            "unique_messages": unique_messages,
            "message_repetition_rate": message_repetition,
            "top_message_frequency": top_msg_freq,
            "ip_concentration": ip_concentration,
            "error_rate_delta": error_rate_delta,
            "anomaly_ratio": anomaly_ratio,
        })

        current_start += slide_size

    features_df = pd.DataFrame(windows)
    return features_df


def extract_entry_features(df: pd.DataFrame,
                           window_minutes: int = 5) -> pd.DataFrame:
    """
    Extract features per log entry using a lookback window.
    Used for per-entry anomaly scoring in the dashboard.

    Each entry gets features computed from the surrounding window of logs.
    """
    df = add_entry_features(df)
    df = df.sort_values("timestamp").reset_index(drop=True)

    window_size = pd.Timedelta(minutes=window_minutes)
    results = []

    for idx, row in df.iterrows():
        current_time = row["timestamp"]
        window_start = current_time - window_size

        mask = (df["timestamp"] >= window_start) & (df["timestamp"] <= current_time)
        window_df = df[mask]

        log_count = len(window_df)

        # Compute contextual features for this entry
        error_rate = window_df["is_error"].sum() / log_count if log_count > 0 else 0
        critical_count = (window_df["log_level"] == "CRITICAL").sum()
        warn_ratio = (window_df["log_level"] == "WARN").sum() / log_count if log_count > 0 else 0
        severity_score = window_df["severity_num"].mean()
        unique_ips = window_df["source_ip"].nunique()
        unique_services = window_df["service"].nunique()
        unique_messages = window_df["message"].nunique()
        message_repetition = 1 - (unique_messages / log_count) if log_count > 1 else 0
        msg_counts = window_df["message"].value_counts()
        top_msg_freq = msg_counts.iloc[0] / log_count if log_count > 0 else 0
        ip_counts = window_df["source_ip"].value_counts()
        ip_concentration = ip_counts.iloc[0] / log_count if log_count > 0 else 0

        results.append({
            "hour_of_day": row["hour_of_day"],
            "minute_of_hour": row["minute_of_hour"],
            "is_business_hours": row["is_business_hours"],
            "log_count": log_count,
            "logs_per_second": log_count / (window_minutes * 60),
            "error_rate": error_rate,
            "critical_count": critical_count,
            "warn_ratio": warn_ratio,
            "severity_score": severity_score,
            "unique_services": unique_services,
            "unique_ips": unique_ips,
            "unique_messages": unique_messages,
            "message_repetition_rate": message_repetition,
            "top_message_frequency": top_msg_freq,
            "ip_concentration": ip_concentration,
            "error_rate_delta": 0,  # Simplified for per-entry
        })

    return pd.DataFrame(results)


def get_feature_matrix(features_df: pd.DataFrame) -> np.ndarray:
    """Extract the feature matrix (X) for model training/prediction."""
    return features_df[FEATURE_COLUMNS].values


def get_feature_names() -> list[str]:
    """Return ordered list of feature names."""
    return FEATURE_COLUMNS.copy()
