# USD/PEN Intraday Forecasting — End-to-End MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.19-0194E2?logo=mlflow&logoColor=white)
![Evidently](https://img.shields.io/badge/Evidently-0.5.1-ED4C5C)
![Prometheus](https://img.shields.io/badge/Prometheus-2.55-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-11.3-F46800?logo=grafana&logoColor=white)
![CI](https://img.shields.io/badge/GitHub_Actions-CI_Passing-2088FF?logo=githubactions&logoColor=white)

Pipeline de producción de ciclo cerrado (*closed-loop MLOps*) para el pronóstico intradía a horizonte $t + 5\text{ min}$ del tipo de cambio **USD/PEN** (`PEN=X`) utilizando futuros del cobre (**`HG=F`**) como covariable exógena macrofinanciera. El sistema integra ingeniería de características estrictamente causal, gobernanza y registro de modelos en **MLflow**, inferencia idempotente de baja latencia con **FastAPI**, auditoría estadística de *Data Drift* con **Evidently**, telemetría operativa en tiempo real con **Prometheus + Grafana** y validación automatizada mediante **Pytest**, **Ruff** y **GitHub Actions**.

---

## Arquitectura del Sistema

El diseño desacopla la ingesta resiliente, el entrenamiento con puertas de calidad econométrica, el servicio de inferencia en vivo y la remediación automática ante degradación o desplazamiento de covariables (*Covariate Shift*):

```mermaid
flowchart LR
    subgraph S1["1. Ingesta y Feature Store Causal"]
        YF["Yahoo Finance API<br/>(PEN=X, HG=F 1m)"] -->|OHLCV 1m| FEAT["src/features.py<br/>Caché TTL 45s + Fallback<br/>20 Features Causales"]
        FEAT -->|Persiste| REF[("reference_data.parquet<br/>market_cache.parquet")]
    end

    subgraph S2["2. Entrenamiento y Gobernanza"]
        TRAIN["src/train.py<br/>TimeSeriesSplit (gap=5)<br/>Quality Gate vs Naive"] -->|Registra| MLF["MLflow Registry (:5000)<br/>Alias @champion / @challenger"]
        CI["GitHub Actions CI<br/>Ruff + Pytest + Docker Build"]
    end

    subgraph S3["3. Inferencia y Bucle de Drift"]
        API["FastAPI (:8000)<br/>/predict | /reload-model | /metrics"] -->|is_new_candle=true| LOG[("predictions_log.jsonl")]
        LOG --> MON["src/monitor.py & replay.py<br/>merge_asof MAE + Evidently Drift"]
    end

    subgraph S4["4. Observabilidad (Docker)"]
        PROM["Prometheus (:9090)<br/>Scrape 5s"] -->|PromQL| GRAF["Grafana (:3000)<br/>p95, req/min, USD/PEN"]
    end

    FEAT -->|"Matriz (X, y)"| TRAIN
    FEAT -->|"Vector X_t"| API
    MLF -->|"@champion"| API
    REF -->|"P_ref(X)"| MON
    MON -.->|"Auto-Retrain"| TRAIN
    MON -->|"POST /reload-model"| API
    API -->|"GET /metrics"| PROM
