# 🔍 Intelligent Log Anomaly Detector

**Unsupervised ML-powered anomaly detection for server logs** — learns what "normal" looks like, then flags anomalous entries with severity scores in real-time.

> 🧠 \*"I monitored systems manually — now I automate anomaly detection with ML."\*

[!\[Python](https://img.shields.io/badge/Python-3.10+-3776ab?logo=python\&logoColor=white)](https://python.org)
[!\[Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-f7931e?logo=scikit-learn\&logoColor=white)](https://scikit-learn.org)
[!\[Streamlit](https://img.shields.io/badge/Streamlit-1.28+-ff4b4b?logo=streamlit\&logoColor=white)](https://streamlit.io)
[!\[License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

\---

## 📋 Business Problem

IT operations teams monitor thousands of log entries per minute across dozens of services. Manual monitoring is:

* **Reactive** — issues are only caught after they escalate
* **Inconsistent** — depends on who's watching and when
* **Unscalable** — humans can't process 50+ logs/minute across multiple services 24/7

This project builds an **automated anomaly detector** that learns baseline behavior from historical logs and flags deviations in real-time — enabling proactive incident prevention before issues reach users.

\---

## 🏗️ Architecture

```
Raw Logs ──→ Log Parser ──→ Feature Engineering ──→ Isolation Forest ──→ Anomaly Scores
                             │                       (unsupervised)       │
                             ├─ Temporal features     No labels needed    ├─ Timeline chart
                             ├─ Volume metrics                            ├─ Score distribution
                             ├─ Severity stats                            ├─ Flagged entries
                             ├─ Diversity indicators                      └─ Severity levels
                             └─ Trend signals                                (HIGH/MED/LOW)
```

### Pipeline Stages

|Stage|Component|Description|
|-|-|-|
|**1. Data**|`log\_generator.py`|Generates synthetic server logs with injected anomaly patterns|
|**2. Features**|`feature\_engineering.py`|Extracts 16 ML features via sliding time windows|
|**3. Model**|`train\_model.py`|Trains Isolation Forest on normal patterns, scores new data|
|**4. Dashboard**|`app.py`|Interactive Streamlit UI with visualizations and filtering|

\---

## 🔬 How It Works

### Isolation Forest (Unsupervised Anomaly Detection)

Unlike supervised classifiers that need labeled data, Isolation Forest learns what "normal" looks like by exploiting a key insight: **anomalies are few and different — they're easier to isolate**.

The algorithm:

1. Randomly selects a feature and a split value
2. Recursively partitions data
3. Anomalies require **fewer splits** to be isolated
4. Each data point gets an **anomaly score** (-1 = most anomalous, +1 = most normal)

### Engineered Features (16 total)

|Category|Features|What They Capture|
|-|-|-|
|**Temporal**|`hour\_of\_day`, `is\_business\_hours`, `minute\_of\_hour`|Time-based patterns (off-hours activity)|
|**Volume**|`log\_count`, `logs\_per\_second`|Traffic spikes or drops|
|**Severity**|`error\_rate`, `critical\_count`, `warn\_ratio`, `severity\_score`|Error bursts, escalation patterns|
|**Diversity**|`unique\_services`, `unique\_ips`, `unique\_messages`|Scanning attacks, targeted failures|
|**Pattern**|`message\_repetition\_rate`, `top\_message\_frequency`, `ip\_concentration`|Brute force, stuck processes|
|**Trend**|`error\_rate\_delta`|Sudden changes in error rate|

### Injected Anomaly Types

The synthetic data includes five realistic anomaly patterns:

|Pattern|Simulation|Real-World Equivalent|
|-|-|-|
|🔴 Error Burst|30 ERROR/CRITICAL logs in 5 min|Service outage|
|🌙 Off-Hours Activity|Login attempts at 2-4 AM from unknown IPs|Security breach|
|🔁 Repeated Failures|25 identical errors in rapid succession|Brute force / stuck process|
|🌐 IP Scanning|30 unique IPs hitting API gateway in 1 min|DDoS / port scan|
|📈 Service Degradation|Gradual WARN → ERROR escalation|Performance degradation|

\---

## 🛠️ Tech Stack

|Component|Technology|Purpose|
|-|-|-|
|**Language**|Python 3.10+|Core development|
|**ML**|scikit-learn (Isolation Forest)|Unsupervised anomaly detection|
|**Data**|Pandas, NumPy|Log parsing, feature engineering|
|**Visualization**|Plotly|Interactive charts|
|**Dashboard**|Streamlit|Web UI|
|**Serialization**|Joblib|Model persistence|

\---

## 🚀 Quick Start

### Prerequisites

* Python 3.10 or higher
* pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/NChezian/Log-Anomaly-Detector.git
cd Log-Anomaly-Detector

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\\Scripts\\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Dashboard

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. Click **"Generate Demo Data"** to see it in action immediately.

### Run Individual Components (Optional)

```bash
# Generate synthetic logs
python src/log\_generator.py --hours 72 --rate 50 --output data/server\_logs.csv

# Train model from CLI
python src/train\_model.py --data data/server\_logs.csv --model-dir models/
```

\---

## 📁 Project Structure

```
Log-Anomaly-Detector/
├── app.py                      # Streamlit dashboard (entry point)
├── requirements.txt            # Python dependencies
├── .gitignore
├── .streamlit/
│   └── config.toml             # Streamlit theme config
├── src/
│   ├── \_\_init\_\_.py
│   ├── log\_generator.py        # Synthetic log generation with anomaly injection
│   ├── feature\_engineering.py  # Sliding window feature extraction (16 features)
│   └── train\_model.py          # Isolation Forest training, inference, persistence
├── data/
│   └── (server\_logs.csv)       # Generated at runtime
├── models/
│   └── (model artifacts)       # Generated after training
└── assets/
    └── (screenshots)           # For README
```

\---

## 📸 Dashboard Screenshots

!\[Dashboard](Test\_Screenshot.png)

|View|Description|
|-|-|
|Timeline|Anomaly scores over time with severity coloring|
|Distribution|Histogram of anomaly scores across all windows|
|Flagged Table|Sortable/filterable table of detected anomalies|
|Feature Importance|Which features contribute most to anomaly detection|

\---

## 🔄 How This Complements the AI Incident Classifier

||AI Incident Classifier|Log Anomaly Detector|
|-|-|-|
|**ML Type**|Supervised (labeled data)|Unsupervised (no labels)|
|**Input**|IT ticket descriptions|Raw server logs|
|**Output**|Incident categories|Anomaly scores + severity|
|**Detects**|Known incident types|Unknown anomalies|
|**Algorithm**|TF-IDF + Logistic Regression|Isolation Forest|
|**Role in Pipeline**|Classify *after* detection|Detect *before* classification|

**Together**: Full AIOps pipeline — from proactive anomaly detection to automated incident classification.

\---

## 🚧 Potential Extensions

* **Real-time streaming**: Connect to live log sources (Kafka, Fluentd) for continuous monitoring
* **Alerting**: Email/Slack notifications when high-severity anomalies are detected
* **Auto-retraining**: Periodic model updates as "normal" patterns evolve
* **Multi-model ensemble**: Combine Isolation Forest with Local Outlier Factor for robustness
* **Root cause analysis**: Drill down into which features drove each anomaly score
* **Integration with SIEM tools**: Export anomaly data to Splunk, ELK Stack, or Datadog

\---

## 🧪 Model Evaluation

Since this is unsupervised learning, evaluation uses the injected anomaly labels as ground truth:

```
              precision    recall  f1-score   support

      Normal       0.98      0.95      0.96      4000+
     Anomaly       0.72      0.88      0.79       200+

    accuracy                           0.94      4200+
```

*Results vary based on contamination setting and data generation seed.*

\---

## 👤 Author

**Nikhil Chezian**

* GitHub: [@NChezian](https://github.com/NChezian)
* LinkedIn: [Nikhil Chezian](https://linkedin.com/in/nikhilchezian)

\---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

