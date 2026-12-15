import json
import os
import time
from datetime import timedelta

import mlflow.pyfunc
import numpy as np

from src.features import FEATURE_COLS, HORIZON_MIN, build_features, fetch_market_data

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_URI = "models:/usd_pen_intraday_model@champion"
LOG_PATH = "artifacts/predictions_log.jsonl"

def run_replay(n_candles: int = 40):
    mlflow.set_tracking_uri(MLFLOW_URI)
    model = mlflow.pyfunc.load_model(MODEL_URI)

    raw_df = fetch_market_data(period="5d", interval="1m")
    feat_df = build_features(raw_df, is_training=False)

    # Tomar n_candles dejando al menos HORIZON_MIN velas posteriores para reconciliación
    sample_df = feat_df.iloc[-(n_candles + HORIZON_MIN):-HORIZON_MIN]

    records = []
    for i in range(len(sample_df)):
        row = sample_df.iloc[[i]]
        t0 = time.perf_counter()
        pred_log_ret = float(model.predict(row[FEATURE_COLS])[0])
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        ts_current = row.index[0]
        ts_target = ts_current + timedelta(minutes=HORIZON_MIN)
        current_price = float(row["pen_close"].iloc[0])
        pred_price = round(current_price * float(np.exp(pred_log_ret)), 5)

        records.append({
            "timestamp_utc": ts_current.isoformat(),
            "target_timestamp_utc": ts_target.isoformat(),
            "current_pen": current_price,
            "predicted_log_return": pred_log_ret,
            "predicted_pen_5m": pred_price,
            "latency_ms": latency_ms,
            "features": row[FEATURE_COLS].iloc[0].to_dict()
        })

    os.makedirs("artifacts", exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(rec) + "\n" for rec in records)

    print(f"Replay completado: {len(records)} velas únicas registradas en {LOG_PATH}")

if __name__ == "__main__":
    run_replay(n_candles=40)