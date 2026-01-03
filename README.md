# ProdML – Intelligent Task Prioritization System

A production-ready machine learning system that predicts task priority (low / medium / high) based on behavioral and temporal signals, exposed as a monitored REST API.

This project demonstrates an **end-to-end ML workflow**:  
**problem definition → data → feature engineering → modeling → API → deployment → monitoring → failure analysis**.

---

## Table of Contents
- [Problem Statement](#problem-statement)
- [Why Machine Learning](#why-machine-learning)
- [When NOT to Use ML](#when-not-to-use-ml)
- [System Architecture](#system-architecture)
- [Data](#data)
- [Feature Engineering](#feature-engineering)
- [Modeling](#modeling)
- [API](#api)
- [Deployment](#deployment)
- [Monitoring & Drift Detection](#monitoring--drift-detection)
- [Failure Cases & Debugging](#failure-cases--debugging)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Future Improvements](#future-improvements)

---

## Problem Statement

Knowledge workers often struggle to prioritize tasks effectively due to:
- inaccurate time estimation,
- cognitive bias toward urgent-but-low-impact tasks,
- changing workload and behavioral patterns.

Simple rule-based systems (e.g., sorting by deadline) fail to adapt to **individual behavior** and **contextual factors** such as workload history and past delays.

This project aims to predict task priority using historical and contextual signals while remaining **deployable, interpretable, and maintainable**.

---

## Why Machine Learning

Machine learning is suitable for this problem because:
- Task prioritization depends on **latent behavioral patterns**
- The relationship between deadline pressure, workload, and user behavior is non-linear
- Static rules degrade as task diversity and user behavior evolve

A lightweight supervised ML model provides better adaptability than handcrafted heuristics.

---

## When NOT to Use ML

This system is **not recommended** when:
- The dataset contains fewer than ~1,000 samples
- Task priority is governed strictly by organizational policy
- Interpretability is legally or contractually mandatory
- Deterministic rules already achieve acceptable performance

In such cases, rule-based systems are simpler, cheaper, and more reliable.

---

## System Architecture

```data → feature engineering → model → API → monitoring```


- Offline training produces a serialized model artifact
- Online inference is served via a REST API
- Input distributions and predictions are logged for monitoring
- Statistical tests detect potential data drift

---

## Data

The project uses **synthetic data with behavioral assumptions** to simulate realistic task management patterns.

### Raw Features
- `task_category`
- `estimated_minutes`
- `days_until_deadline`
- `tasks_in_backlog`
- `past_delay_ratio`
- `day_of_week`

### Target
- `priority`: {0 = low, 1 = medium, 2 = high}

The synthetic data is **not random**; labels are generated using interpretable behavioral logic to reflect human task prioritization tendencies.

---

## Feature Engineering

Key feature transformations include:
- Cyclical encoding for day-of-week
- Log transformation for workload size
- Separation of raw data and engineered features to ensure consistency between training and inference

Feature engineering is implemented as a reusable module shared by both training and API layers.

---

## Modeling

### Baseline
- Logistic Regression (used during experimentation)

### Production Model
- LightGBM classifier
- Class weighting to handle imbalance
- Early stopping to prevent overfitting

Deep learning models were intentionally avoided due to:
- limited dataset size,
- higher operational complexity,
- minimal performance gain for this problem.

---

## API

The trained model is exposed via a FastAPI service.

### Endpoints
- `POST /predict` – predict task priority
- `GET /health` – service health check
- `GET /metrics` – check metrics total request

Input validation is enforced using Pydantic schemas to ensure robustness against malformed requests.

---

## Deployment

The system is containerized using Docker to ensure:
- reproducible environments,
- easy local testing,
- straightforward cloud deployment.

The service is deployed on Kubernetes using a Deployment, Service, and optional Horizontal Pod Autoscaler (HPA), enabling rolling updates and fault tolerance.


---

## Monitoring & Drift Detection

The system logs:
- input feature statistics,
- prediction distributions,
- confidence levels.

A Kolmogorov–Smirnov (KS) test is used to detect potential data drift by comparing training and live feature distributions.
Drift detection is executed periodically via CI/CD, and significant drift automatically triggers model retraining.

This enables early detection of behavior changes that may degrade model performance.

---

## Failure Cases & Debugging

Documented failure scenarios include:
- **Data leakage** during feature construction
- **Class imbalance** causing underprediction of high-priority tasks
- **Concept drift** due to evolving user behavior

Each issue is intentionally reproduced, analyzed, and mitigated to demonstrate real-world ML debugging skills.

---

## Project Structure

```
ml-task-priority/
├── .github/
|   ├── workflows/
│   │   ├──ci.yaml
│   │   └── retrain.yml
├── data/
│   └── generate_data.py
├── k8s/
│   ├── deployment.yaml
|   ├── service.yaml
|   └── hpa.yaml
├── scripts/
|   └── check_and_retrain.py
├── src/
│   ├── features/
│   │   └── build_features.py
│   ├── model/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── retrain.py
│   ├── api/
│   │   └── main.py
│   ├── monitoring/
│   │   ├── drift.py
│   │   ├── logging.py
│   │   ├── metrics.py
│   │   └── prediction_log.py
├── Dockerfile
├── docker-compose.yml
├── model.joblib
├── requirements.txt
├── README.md
```

---

## How to Run

### 1. Install dependencies
```pip install -r requirements.txt``

### 2. Generate data
```python data/generate_data.py```

### 3. Train model
```python -m src.model.train```

### 4. Start API
```uvicorn src.api.main:app --reload```

### 5. Run on Kubernetes (optional)
```kubectl apply -f k8s/```

---
## Live Demo
API: https://api.ml-task-priority-ariev.fun  
Swagger UI: https://api.ml-task-priority-ariev.fun/docs



--- 
## Future Improvements
- Online learning / periodic retraining
- Human-in-the-loop feedback integration
- Reinforcement learning–based task scheduling
- Cloud-native monitoring (Prometheus / Grafana)
- User-specific personalization models

---
## Author 
M. Afdhal Arief Malik
Backend Developer with a focus on Machine Learning Systems and Applied AI.

---
