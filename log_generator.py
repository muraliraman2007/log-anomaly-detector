"""
Synthetic Server Log Generator
Generates realistic system/server logs with configurable anomaly injection.

Normal patterns:
- Regular log levels (INFO dominant, occasional WARN/ERROR)
- Business-hours activity peaks
- Consistent IP pools and service names

Injected anomaly patterns:
- Error bursts (sudden spike in ERROR/CRITICAL logs)
- Off-hours activity (unusual access at 2-4 AM)
- Repeated failures (same error message in rapid succession)
- IP scanning (many unique IPs in short window)
- Service degradation (gradual increase in WARN → ERROR)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import argparse
import os

# ─── Configuration ───────────────────────────────────────────────────────────

SERVICES = [
    "auth-service", "api-gateway", "user-service", "payment-service",
    "notification-service", "db-connector", "cache-manager", "file-storage",
    "scheduler", "logging-service"
]

NORMAL_IPS = [
    "10.0.1.10", "10.0.1.11", "10.0.1.12", "10.0.1.20",
    "10.0.2.30", "10.0.2.31", "10.0.3.40", "192.168.1.100",
    "192.168.1.101", "192.168.1.102"
]

NORMAL_MESSAGES = {
    "INFO": [
        "Request processed successfully",
        "User session initiated",
        "Database query completed in {ms}ms",
        "Cache hit for key: user_{id}",
        "Health check passed",
        "Configuration reloaded",
        "Scheduled task completed: cleanup",
        "Connection pool refreshed",
        "Metrics exported successfully",
        "Service heartbeat OK",
        "Batch job completed: {count} records processed",
        "TLS certificate valid for {days} days",
    ],
    "DEBUG": [
        "Entering method: processRequest",
        "Parameter validation passed",
        "Query plan optimized",
        "Cache TTL set to 300s",
    ],
    "WARN": [
        "Slow query detected: {ms}ms",
        "Connection pool at 80% capacity",
        "Retry attempt {n}/3 for external API call",
        "Disk usage at {pct}% on /var/log",
        "Memory usage approaching threshold: {pct}%",
        "Deprecated API endpoint accessed: /v1/legacy",
    ],
    "ERROR": [
        "Connection timeout to database after 30s",
        "Authentication failed for user: {user}",
        "NullPointerException in PaymentProcessor.process()",
        "HTTP 500 returned from upstream: api-gateway",
        "Disk write failed: /var/log/app.log - No space left",
        "SSL handshake failed with remote host",
    ],
    "CRITICAL": [
        "Out of memory: killing process pid={pid}",
        "Database cluster unreachable - all replicas down",
        "Security breach detected: unauthorized root access",
        "Data corruption detected in table: transactions",
    ]
}

ANOMALY_IPS = [f"45.33.{random.randint(1,254)}.{random.randint(1,254)}" for _ in range(50)]


# ─── Log Generation ──────────────────────────────────────────────────────────

def _fill_template(msg: str) -> str:
    """Fill message templates with realistic random values."""
    return (msg
            .replace("{ms}", str(random.randint(50, 5000)))
            .replace("{id}", str(random.randint(1000, 9999)))
            .replace("{count}", str(random.randint(100, 50000)))
            .replace("{days}", str(random.randint(1, 365)))
            .replace("{n}", str(random.randint(1, 3)))
            .replace("{pct}", str(random.randint(70, 98)))
            .replace("{user}", random.choice(["admin", "jdoe", "msmith", "root", "service-account"]))
            .replace("{pid}", str(random.randint(1000, 65000))))


def _normal_log_level() -> str:
    """Weighted random log level for normal operation."""
    return np.random.choice(
        ["DEBUG", "INFO", "INFO", "INFO", "INFO", "WARN", "ERROR"],
        p=[0.05, 0.30, 0.30, 0.20, 0.10, 0.04, 0.01]
    )


def _hour_activity_weight(hour: int) -> float:
    """Activity multiplier by hour — peaks during business hours."""
    if 8 <= hour <= 18:
        return 1.0
    elif 6 <= hour <= 7 or 19 <= hour <= 22:
        return 0.5
    else:
        return 0.15


def generate_normal_logs(start_time: datetime, duration_hours: int = 72,
                         base_rate: int = 50) -> list[dict]:
    """Generate normal server log entries."""
    logs = []
    current = start_time

    while current < start_time + timedelta(hours=duration_hours):
        hour = current.hour
        weight = _hour_activity_weight(hour)
        entries_this_minute = max(1, int(base_rate * weight * random.uniform(0.7, 1.3) / 60))

        for _ in range(entries_this_minute):
            level = _normal_log_level()
            msg_pool = NORMAL_MESSAGES.get(level, NORMAL_MESSAGES["INFO"])
            message = _fill_template(random.choice(msg_pool))

            logs.append({
                "timestamp": current + timedelta(seconds=random.randint(0, 59)),
                "log_level": level,
                "service": random.choice(SERVICES),
                "source_ip": random.choice(NORMAL_IPS),
                "message": message,
                "is_anomaly": 0
            })

        current += timedelta(minutes=1)

    return logs


def inject_error_burst(logs: list[dict], burst_time: datetime,
                       duration_min: int = 5, intensity: int = 30) -> list[dict]:
    """Inject a burst of ERROR/CRITICAL logs (simulates service outage)."""
    anomalies = []
    service = random.choice(SERVICES[:4])  # Target a specific service

    for i in range(intensity):
        ts = burst_time + timedelta(seconds=random.randint(0, duration_min * 60))
        level = random.choice(["ERROR", "ERROR", "ERROR", "CRITICAL"])
        msg_pool = NORMAL_MESSAGES[level]

        anomalies.append({
            "timestamp": ts,
            "log_level": level,
            "service": service,
            "source_ip": random.choice(NORMAL_IPS),
            "message": _fill_template(random.choice(msg_pool)),
            "is_anomaly": 1
        })

    return logs + anomalies


def inject_off_hours_activity(logs: list[dict], night_time: datetime,
                              count: int = 20) -> list[dict]:
    """Inject suspicious activity during off-hours (2-4 AM)."""
    anomalies = []
    for _ in range(count):
        ts = night_time + timedelta(minutes=random.randint(0, 120))
        anomalies.append({
            "timestamp": ts,
            "log_level": random.choice(["INFO", "WARN", "ERROR"]),
            "service": random.choice(["auth-service", "db-connector", "file-storage"]),
            "source_ip": random.choice(ANOMALY_IPS),
            "message": _fill_template(random.choice([
                "Authentication failed for user: {user}",
                "Unusual query pattern detected",
                "Large data export initiated: {count} records",
                "SSH connection from unknown host",
                "Privilege escalation attempt detected",
            ])),
            "is_anomaly": 1
        })

    return logs + anomalies


def inject_repeated_failures(logs: list[dict], start_time: datetime,
                             count: int = 25) -> list[dict]:
    """Inject repeated identical failures (e.g., brute force / stuck process)."""
    anomalies = []
    failure_msg = random.choice([
        "Authentication failed for user: admin",
        "Connection timeout to database after 30s",
        "HTTP 500 returned from upstream: api-gateway",
    ])
    service = random.choice(SERVICES[:3])

    for i in range(count):
        ts = start_time + timedelta(seconds=i * random.randint(2, 8))
        anomalies.append({
            "timestamp": ts,
            "log_level": "ERROR",
            "service": service,
            "source_ip": random.choice(ANOMALY_IPS[:3]),
            "message": failure_msg,
            "is_anomaly": 1
        })

    return logs + anomalies


def inject_ip_scan(logs: list[dict], scan_time: datetime,
                   count: int = 30) -> list[dict]:
    """Inject many unique IPs hitting the same endpoint (port scan / DDoS)."""
    anomalies = []
    for i in range(count):
        ts = scan_time + timedelta(seconds=random.randint(0, 60))
        anomalies.append({
            "timestamp": ts,
            "log_level": random.choice(["INFO", "WARN"]),
            "service": "api-gateway",
            "source_ip": f"45.33.{random.randint(1,254)}.{random.randint(1,254)}",
            "message": "Request processed successfully",
            "is_anomaly": 1
        })

    return logs + anomalies


def generate_dataset(start_date: str = "2025-01-06", duration_hours: int = 72,
                     base_rate: int = 50, seed: int = 42) -> pd.DataFrame:
    """Generate a complete dataset with normal logs and injected anomalies."""
    np.random.seed(seed)
    random.seed(seed)

    start = datetime.strptime(start_date, "%Y-%m-%d")

    # Generate normal baseline
    logs = generate_normal_logs(start, duration_hours, base_rate)

    # Inject anomalies at various points
    # Day 1, 14:30 — error burst
    logs = inject_error_burst(logs, start + timedelta(hours=14, minutes=30))

    # Day 1, 02:15 — off-hours intrusion attempt
    logs = inject_off_hours_activity(logs, start + timedelta(hours=2, minutes=15))

    # Day 2, 10:00 — repeated failures (brute force)
    logs = inject_repeated_failures(logs, start + timedelta(hours=34))

    # Day 2, 03:00 — another off-hours session
    logs = inject_off_hours_activity(logs, start + timedelta(hours=27), count=15)

    # Day 2, 16:45 — IP scan
    logs = inject_ip_scan(logs, start + timedelta(hours=40, minutes=45))

    # Day 3, 09:30 — morning error burst
    logs = inject_error_burst(logs, start + timedelta(hours=57, minutes=30), intensity=20)

    # Day 3, 02:00 — off-hours activity
    logs = inject_off_hours_activity(logs, start + timedelta(hours=50), count=10)

    # Convert to DataFrame and sort
    df = pd.DataFrame(logs)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Format timestamp as string for log-like appearance
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df


# ─── CLI Entry Point ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic server logs")
    parser.add_argument("--output", "-o", default="data/server_logs.csv",
                        help="Output CSV path (default: data/server_logs.csv)")
    parser.add_argument("--hours", type=int, default=72,
                        help="Duration in hours (default: 72)")
    parser.add_argument("--rate", type=int, default=50,
                        help="Base log entries per minute (default: 50)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    print(f"🔧 Generating synthetic logs ({args.hours}h, ~{args.rate}/min)...")
    df = generate_dataset(duration_hours=args.hours, base_rate=args.rate, seed=args.seed)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)

    total = len(df)
    anomalies = df["is_anomaly"].sum()
    print(f"✅ Generated {total:,} log entries ({anomalies} anomalies, {anomalies/total*100:.1f}%)")
    print(f"📁 Saved to: {args.output}")


if __name__ == "__main__":
    main()
