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
```

> El archivo fuente editable de la arquitectura se encuentra disponible en [`docs/architecture.drawio`](docs/architecture.drawio) (compatible con `diagrams.net` y la extensión Draw.io de VS Code).

---

## Estructura del Repositorio

```text
├── .github/
│   └── workflows/
│       └── ci.yml                                # Pipeline CI: Ruff linter, Pytest causal y Docker build
├── docs/
│   └── architecture.drawio                       # Diagrama de arquitectura editable en Draw.io
├── monitoring/
│   ├── prometheus.yml                            # Configuración de scraping cada 5 segundos
│   └── grafana/
│       └── provisioning/
│           ├── datasources/
│           │   └── datasource.yml                # Data Source Prometheus (uid: prometheus)
│           └── dashboards/
│               ├── dashboards.yml                # Proveedor automático de dashboards
│               └── usd_pen_mlops_dashboard.json  # Dashboard de 8 paneles en tiempo real
├── src/
│   ├── features.py                               # Ingesta con caché TTL, fallback HTTP y 20 features causales
│   ├── train.py                                  # Validación cruzada temporal y promoción condicional a @champion
│   ├── serve.py                                  # API REST idempotente, instrumentación Prometheus y hot-reload
│   ├── monitor.py                                # Reconciliación merge_asof, Evidently Drift y auto-retrain
│   └── replay.py                                 # Simulador histórico (Shadow Replay) para auditoría offline
├── tests/
│   └── test_features.py                          # Suite Pytest: perturbación futura, paridad y contrato API
├── Dockerfile                                    # Imagen de producción basada en python:3.11-slim
├── docker-compose.yml                            # Orquestación de MLflow, Inference API, Prometheus y Grafana
└── requirements.txt                              # Dependencias fijadas para reproducibilidad
```

---

## Fundamento Econométrico y Decisiones de Ingeniería

### 1. Ingeniería de Características Estrictamente Causal (`src/features.py`)
* **Prevención de *Look-Ahead Bias*:** Todas las variables explicativas emplean exclusivamente información observada hasta $t$ ($\mathcal{F}_t$). Las series de `PEN=X` y `HG=F` se alinean en huso horario `America/Lima` propagando hacia adelante (`ffill`) únicamente los cierres conocidos del cobre, sin interpolaciones centradas.
* **Espacio de 20 Variables:**
  * **Dinámica de retornos:** Retornos logarítmicos contemporáneos ($r_t = \ln(P_t / P_{t-1})$) y rezagos causales en `[1, 2, 3, 5, 10, 15]` minutos tanto para USD/PEN como para el cobre.
  * **Microestructura y volatilidad:** Desviación estándar móvil de 15m y 30m (`pen_vol_15m`, `pen_vol_30m`, `hg_vol_15m`) y amplitud intravela normalizada (`(High - Low) / Close`).
  * **Estacionalidad intradía:** Codificación trigonométrica cíclica (`time_sin`, `time_cos`) sobre el minuto del día para capturar la liquidez de la sesión interbancaria peruana (09:00–13:30 PET).
* **Resiliencia y Caché TTL:** Ante bloqueos o *rate limits* de `yfinance`, el módulo conmuta al endpoint directo `v8/finance/chart` y almacena ventanas en formato Parquet con `TTL = 45s`, reduciendo la latencia de inferencia en consultas repetidas de ~2.3 s a ~23–101 ms.

### 2. Validación Temporal y *Quality Gate* (`src/train.py`)
* **Bloqueo de fuga por solapamiento:** Se utiliza `TimeSeriesSplit(n_splits=5, gap=5)`, imponiendo una brecha de 5 velas entre cada partición de entrenamiento y validación para evitar que la ventana objetivo ($y_{t+5}$) contamine la evaluación.
* **Contraste frente a Martingala (*Naive*):** En frecuencia de 1 minuto, el tipo de cambio exhibe alta proporción de retornos nulos fuera del horario interbancario. `src/train.py` evalúa modelos regularizados (`LGBMRegressor` con pérdida $L_1$ y `Ridge` con `RobustScaler`) y exige igualar o superar el MAE fuera de muestra del predictor de persistencia ($\hat{P}_{t+5} = P_t$) antes de promover la versión al alias **`@champion`** en MLflow Registry.

### 3. Reconciliación Causal, *Drift* y Bucle Cerrado (`src/monitor.py`)
* **Cruce asíncrono sin anticipación:** Debido a intervalos sin transacciones fuera de rueda cambiaria, los pronósticos emitidos en $t$ se cruzan con los precios realizados en $t+5$ mediante `pd.merge_asof(..., direction="backward", tolerance="30min")`.
* **Auditoría de *Covariate Shift* y Remediación:** **Evidently** (`DataDriftPreset`) evalúa la estabilidad estadística entre la distribución de referencia $P_{\text{ref}}(X)$ y las velas observadas en producción $P_{\text{prod}}(X)$. Si se detecta *Data Drift* o degradación del MAE frente a *Naive*, el monitor ejecuta automáticamente `train_and_register()` y dispara `POST /reload-model` para actualizar los pesos en memoria sin reiniciar el contenedor (*zero-downtime*).

---

## Endpoints de la API de Inferencia (`src/serve.py`)

| Método | Endpoint | Descripción |
| :--- | :--- | :--- |
| `POST` | `/predict` | Ejecuta inferencia causal sobre la última vela disponible, registra el evento de forma idempotente en `artifacts/predictions_log.jsonl` (`logged_new_candle`) y actualiza las métricas de Prometheus. |
| `POST` | `/reload-model` | Descarga en caliente la versión activa `models:/usd_pen_intraday_model@champion` desde MLflow Registry sin interrumpir el servicio. |
| `GET` | `/health` | Verifica que el modelo `@champion` esté cargado en memoria (`HTTP 200` / `503`). |
| `GET` | `/metrics` | Expone histogramas de latencia HTTP, *throughput* y métricas ML (`ml_forecast_usd_pen_5m`, `ml_expected_return_bps`, `ml_candle_predictions_total`). |

---

## Guía de Despliegue y Operación

### 1. Levantar la pila completa con Docker Compose
```bash
docker compose up -d --build
```

Accesos locales tras el despliegue:
* **Swagger UI (FastAPI):** `http://localhost:8000/docs`
* **MLflow Model Registry:** `http://localhost:5000`
* **Prometheus Targets:** `http://localhost:9090/targets`
* **Grafana Dashboard (`admin` / `admin`):** `http://localhost:3000/d/usd-pen-mlops-live`

### 2. Ciclo de Entrenamiento, *Shadow Replay* y Monitoreo
```bash
# 1. Entrenar candidatos, evaluar Quality Gate y registrar en MLflow
python -m src.train

# 2. Recargar modelo en caliente en el contenedor activo
curl -X POST http://localhost:8000/reload-model

# 3. Simular 40 velas históricas (Shadow Replay) y auditar Data Drift
python -m src.replay
python -m src.monitor

# 4. Ejecutar predicción en tiempo real
curl -X POST http://localhost:8000/predict
```

### 3. Pruebas Unitarias de Causalidad y Linting
```bash
ruff check src/ tests/
pytest -v
```

La suite `tests/test_features.py` verifica:
1. **`test_no_look_ahead_bias_perturbation`:** Altera drásticamente los precios futuros ($t > t_{\text{cutoff}}$) y comprueba igualdad exacta en todas las variables calculadas para $t \le t_{\text{cutoff}}$.
2. **`test_training_serving_feature_parity`:** Garantiza consistencia idéntica entre `is_training=True` e `is_training=False`.
3. **`test_feature_schema_and_numerical_integrity`:** Valida ausencia de `NaN`/`Inf` y norma unitaria $\sin^2(\theta) + \cos^2(\theta) = 1$.
4. **`test_target_and_return_calculation_exactness`:** Comprueba precisión numérica de retornos logarítmicos frente a una serie determinista.
5. **`test_fetch_market_data_fallback_on_yfinance_failure`:** Valida la conmutación automática al endpoint directo ante fallos de red.
6. **`test_predict_endpoint_contract_and_idempotency`:** Verifica el esquema JSON de `/predict` y el bloqueo de escritura duplicada sobre una misma vela.

---

## Resultados de Validación y Telemetría Observada

* **Auditoría *Shadow Replay* (40 velas intradía):**
  * **MAE Benchmark Naive ($\hat{P}_{t+5} = P_t$):** `0.00063` S/
  * **MAE Modelo Base (`LGBM`):** `0.00135` S/ (*Hit Rate* direccional: `47.50%`)
  * **Dataset Drift (Evidently KS-Test):** `False`
* **Desempeño Operativo en Vivo (Prometheus + Grafana):**
  * **Latencia mediana (`p50` con caché TTL):** `101 ms`
  * **Latencia de cola (`p95` con descarga externa):** `~1.00 s`
  * **Tasa de errores HTTP:** `0.00%`

### Próximas Iteraciones Econométricas
* **Agregación de frecuencia (15m / 60m):** Filtrar el ruido microestructural de 1 minuto para elevar la relación señal-ruido frente a choques externos.
* **Filtro de banda muerta (*Deadband Thresholding*):** Proyectar retorno nulo cuando $|\hat{r}_{t+5}| < \tau$ para reducir el error absoluto en tramos sin liquidez interbancaria.
* **Expansión de covariables macrofinancieras:** Incorporar el índice dólar (`DX-Y.NYB`) y el rendimiento de bonos del Tesoro estadounidense a 10 años (`^TNX`) junto con `HG=F`.
