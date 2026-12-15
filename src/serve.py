import json
import os
import time
from contextlib import asynccontextmanager
from datetime import timedelta

import mlflow.pyfunc
import numpy as np
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge
from prometheus_fastapi_instrumentator import Instrumentator

from src.features import FEATURE_COLS, HORIZON_MIN, build_features, fetch_market_data

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_URI = "models:/usd_pen_intraday_model@champion"
LOG_PATH = "artifacts/predictions_log.jsonl"

mlflow.set_tracking_uri(MLFLOW_URI)

# Métricas personalizadas de negocio y modelo en Prometheus
FORECAST_PRICE_GAUGE = Gauge(
    "ml_forecast_usd_pen_5m",
    "Precio pronosticado USD/PEN a horizonte t+5 minutos",
)
EXPECTED_BPS_GAUGE = Gauge(
    "ml_expected_return_bps",
    "Retorno esperado en puntos basicos (bps)",
)
CANDLE_EVENTS_COUNTER = Counter(
    "ml_candle_predictions_total",
    "Total de predicciones ejecutadas segun novedad de vela",
    ["is_new_candle"],
)

model = None


def _load_model_from_registry():
    mlflow.set_tracking_uri(MLFLOW_URI)
    return mlflow.pyfunc.load_model(MODEL_URI)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    global model
    if model is None:
        model = _load_model_from_registry()
    yield


app = FastAPI(
    title="USD/PEN Intraday Forecasting Service",
    version="1.0.0",
    lifespan=lifespan,
)

# Instrumentación HTTP automática (latencia, throughput y códigos de estado)
Instrumentator(
    should_group_status_codes=False,
    should_ignore_untemplated=True,
    excluded_handlers=["/metrics", "/health"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo @champion no disponible.")
    return {"status": "ok", "model_uri": MODEL_URI}


@app.post("/reload-model")
def reload_champion_model():
    """Recarga en caliente la versión activa bajo @champion sin reiniciar el contenedor."""
    global model
    try:
        model = _load_model_from_registry()
        return {"status": "reloaded", "model_uri": MODEL_URI}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al recargar modelo: {exc}") from exc


@app.post("/predict")
def predict_next_5m():
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo @champion no cargado.")

    start_time = time.perf_counter()
    try:
        # Ingesta de ventana reciente para cálculo causal de lags
        raw_df = fetch_market_data(period="1d", interval="1m")
        feat_df = build_features(raw_df, is_training=False)

        latest_row = feat_df.iloc[[-1]]
        ts_current = latest_row.index[0]
        ts_target = ts_current + timedelta(minutes=HORIZON_MIN)
        current_price = float(latest_row["pen_close"].iloc[0])

        pred_log_ret = float(model.predict(latest_row[FEATURE_COLS])[0])
        pred_price = round(current_price * float(np.exp(pred_log_ret)), 5)
        expected_bps = round(pred_log_ret * 10000, 2)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        record = {
            "timestamp_utc": ts_current.isoformat(),
            "target_timestamp_utc": ts_target.isoformat(),
            "current_pen": current_price,
            "predicted_log_return": pred_log_ret,
            "predicted_pen_5m": pred_price,
            "latency_ms": latency_ms,
            "features": latest_row[FEATURE_COLS].iloc[0].to_dict(),
        }

        # Control de idempotencia: evitar duplicar filas si la vela no ha cambiado
        is_new_candle = True
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
                if lines and json.loads(lines[-1]).get("timestamp_utc") == ts_current.isoformat():
                    is_new_candle = False

        if is_new_candle:
            os.makedirs("artifacts", exist_ok=True)
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        # Actualizar series de métricas en Prometheus
        FORECAST_PRICE_GAUGE.set(pred_price)
        EXPECTED_BPS_GAUGE.set(expected_bps)
        CANDLE_EVENTS_COUNTER.labels(is_new_candle=str(is_new_candle).lower()).inc()

        return {
            "timestamp_lima": str(ts_current),
            "target_lima": str(ts_target),
            "current_usd_pen": current_price,
            "forecast_usd_pen_5m": pred_price,
            "expected_return_bps": expected_bps,
            "latency_ms": latency_ms,
            "logged_new_candle": is_new_candle,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc