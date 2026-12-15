import os

import mlflow
import mlflow.sklearn
import numpy as np
from lightgbm import LGBMRegressor
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.features import FEATURE_COLS, build_features, fetch_market_data

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "usd_pen_intraday_model"


def train_and_register():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("usd_pen_intraday_forecasting")

    raw_df = fetch_market_data(period="5d", interval="1m")
    df = build_features(raw_df, is_training=True)

    X = df[FEATURE_COLS]
    y = df["target_ret_5m"]

    os.makedirs("artifacts", exist_ok=True)
    X.tail(1000).to_parquet("artifacts/reference_data.parquet")

    candidates = {
        "lgbm_l1_regularized": LGBMRegressor(
            objective="regression_l1",
            n_estimators=150,
            learning_rate=0.02,
            max_depth=3,
            num_leaves=7,
            min_child_samples=50,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        ),
        "ridge_baseline": Ridge(alpha=100.0, random_state=42),
    }

    tscv = TimeSeriesSplit(n_splits=5, gap=5)
    naive_maes = []
    for _, val_idx in tscv.split(X):
        y_va = y.iloc[val_idx]
        naive_maes.append(mean_absolute_error(y_va, np.zeros_like(y_va)))
    mean_naive_mae = float(np.mean(naive_maes))

    best_name, best_estimator, best_mae = None, None, float("inf")

    for name, estimator in candidates.items():
        fold_maes = []
        for train_idx, val_idx in tscv.split(X):
            pipe = Pipeline([("scaler", RobustScaler()), ("model", estimator)])
            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = pipe.predict(X.iloc[val_idx])
            fold_maes.append(mean_absolute_error(y.iloc[val_idx], preds))

        cv_mae = float(np.mean(fold_maes))
        with mlflow.start_run(run_name=name):
            mlflow.log_metric("cv_mae_log_ret", cv_mae)
            mlflow.log_metric("naive_mae_log_ret", mean_naive_mae)
            mlflow.log_metric("skill_score_vs_naive", 1.0 - (cv_mae / mean_naive_mae))

        if cv_mae < best_mae:
            best_name, best_estimator, best_mae = name, estimator, cv_mae

    with mlflow.start_run(run_name=f"champion_candidate_{best_name}"):
        mlflow.log_param("selected_family", best_name)
        mlflow.log_metric("cv_mae_log_ret", best_mae)
        mlflow.log_metric("naive_mae_log_ret", mean_naive_mae)

        final_pipe = Pipeline([("scaler", RobustScaler()), ("model", best_estimator)])
        final_pipe.fit(X, y)

        signature = infer_signature(X, final_pipe.predict(X))
        mlflow.sklearn.log_model(
            sk_model=final_pipe,
            artifact_path="model",
            signature=signature,
            input_example=X.iloc[:3],
            registered_model_name=MODEL_NAME,
        )

        client = MlflowClient()
        latest_version = client.search_model_versions(f"name='{MODEL_NAME}'")[0].version
        alias = "champion" if best_mae <= mean_naive_mae else "challenger"
        client.set_registered_model_alias(name=MODEL_NAME, alias=alias, version=latest_version)
        print(
            f"Modelo ({best_name}) v{latest_version} -> @{alias} | "
            f"CV MAE: {best_mae:.6f} vs Naive: {mean_naive_mae:.6f}"
        )


if __name__ == "__main__":
    train_and_register()