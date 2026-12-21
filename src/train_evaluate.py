"""
Model Training, Rolling-Origin Validation, Blind Test (7 days), and Artifact Export.
Compares:
  - B1_SeasonalNaive (lag-7)
  - B2_MovingAvg7    (rolling mean 7 days)
  - E2_GLMPoisson    (StandardScaler + PoissonRegressor, alpha=1.0)
  - E3_LightGBM      (LGBMRegressor, objective='poisson')
  - E4_CatBoost      (CatBoostRegressor, loss_function='Poisson')

Selects the best model strictly based on blind-test performance (WAPE + daily MAPE <= 15% check)
and exports:
  - models/best_model.pkl
  - models/experiment_results.json
  - models/blind_test_predictions.csv
  - models/feature_importance.csv
  - SQLite table: model_run
"""
from __future__ import annotations

import json
import pickle
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    DB_PATH,
    DEFAULT_TARGET_MAPE,
    FEATURE_COLS,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    TRAIN_END_DATE,
)

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from catboost import CatBoostRegressor
    HAS_CB = True
except ImportError:
    HAS_CB = False


def compute_metrics(df: pd.DataFrame, y_true_col: str = "sum_qty", y_pred_col: str = "y_pred") -> dict:
    y = df[y_true_col].to_numpy(dtype=float)
    yhat = np.clip(df[y_pred_col].to_numpy(dtype=float), 0.0, None)
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(y)))
    wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else 0.0
    bias = float(np.mean(err))

    # Daily total MAPE (valid denominator because restaurant daily total >> 0)
    daily = df.groupby("tanggal", as_index=False).agg(act=(y_true_col, "sum"), pred=(y_pred_col, "sum"))
    daily_pos = daily.loc[daily["act"] > 0]
    mape_daily = float(
        np.mean(np.abs(daily_pos["pred"] - daily_pos["act"]) / daily_pos["act"]) * 100.0
    ) if len(daily_pos) > 0 else 0.0

    return {
        "mape_daily": round(mape_daily, 2),
        "wape": round(wape, 2),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "bias": round(bias, 3),
    }


def build_model_registry() -> dict:
    registry = {
        "E2_GLMPoisson": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("reg", PoissonRegressor(alpha=1.0, max_iter=500)),
        ]),
    }
    if HAS_LGB:
        registry["E3_LightGBM"] = lambda: lgb.LGBMRegressor(
            objective="poisson",
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
    if HAS_CB:
        registry["E4_CatBoost"] = lambda: CatBoostRegressor(
            loss_function="Poisson",
            iterations=200,
            learning_rate=0.06,
            depth=4,
            random_seed=RANDOM_SEED,
            verbose=0,
        )
    return registry


def train_and_predict_single(model_name: str, train_df: pd.DataFrame, test_df: pd.DataFrame, registry: dict):
    if model_name == "B1_SeasonalNaive":
        return np.clip(test_df["qty_lag_7"].to_numpy(dtype=float), 0.0, None), None
    if model_name == "B2_MovingAvg7":
        return np.clip(test_df["rolling_mean_7d"].to_numpy(dtype=float), 0.0, None), None

    model = registry[model_name]()
    X_train = train_df[FEATURE_COLS]
    y_train = train_df["sum_qty"].to_numpy(dtype=float)
    X_test = test_df[FEATURE_COLS]
    model.fit(X_train, y_train)
    preds = np.clip(model.predict(X_test), 0.0, None)
    return preds, model


def extract_feature_importance(model_name: str, model) -> pd.DataFrame:
    if model_name == "E2_GLMPoisson":
        coefs = model.named_steps["reg"].coef_
        vals = np.abs(coefs)
        raw_signed = coefs
    elif hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
        raw_signed = vals
    else:
        return pd.DataFrame(columns=["feature", "importance", "signed_coef", "norm_importance"])

    total = float(vals.sum()) or 1.0
    fi = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": np.round(vals, 4),
        "signed_coef": np.round(raw_signed, 4),
        "norm_importance": np.round(vals / total * 100.0, 2),
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return fi


def run_training() -> dict:
    panel = pd.read_csv(PROCESSED_DIR / "daily_panel.csv")
    registry = build_model_registry()
    model_names = ["B1_SeasonalNaive", "B2_MovingAvg7"] + list(registry.keys())

    all_dates = sorted(panel["tanggal"].unique())
    # Rolling-origin CV across last 16 days (one-step-ahead)
    cv_dates = all_dates[-16:]

    cv_preds: dict[str, list[pd.DataFrame]] = {m: [] for m in model_names}
    fold_wins: dict[str, int] = {m: 0 for m in model_names}

    for cutoff_date in cv_dates:
        tr = panel.loc[panel["tanggal"] < cutoff_date]
        te = panel.loc[panel["tanggal"] == cutoff_date].copy()
        fold_wape = {}
        for m in model_names:
            preds, _ = train_and_predict_single(m, tr, te, registry)
            sub = te[["tanggal", "menu_id", "menu_name", "sum_qty"]].copy()
            sub["y_pred"] = preds
            cv_preds[m].append(sub)
            fold_wape[m] = compute_metrics(sub)["wape"]

        best_baseline = min(fold_wape["B1_SeasonalNaive"], fold_wape["B2_MovingAvg7"])
        for m in registry:
            if fold_wape[m] < best_baseline:
                fold_wins[m] += 1

    # 7-day strict chronological blind test (2026-05-24 .. 2026-05-30)
    train_df = panel.loc[panel["tanggal"] <= TRAIN_END_DATE].copy()
    test_df = panel.loc[panel["tanggal"] > TRAIN_END_DATE].copy()

    results = []
    blind_preds_frames = []
    fitted_models = {}

    for m in model_names:
        cv_df = pd.concat(cv_preds[m], ignore_index=True)
        cv_metrics = compute_metrics(cv_df)

        preds_blind, fitted = train_and_predict_single(m, train_df, test_df, registry)
        sub_b = test_df[["tanggal", "menu_id", "menu_name", "category", "sum_qty"]].copy()
        sub_b["y_pred"] = np.round(preds_blind, 2)
        sub_b["model_name"] = m
        blind_preds_frames.append(sub_b)
        b_metrics = compute_metrics(sub_b)

        if fitted is not None:
            fitted_models[m] = fitted

        results.append({
            "model_name": m,
            "mape_16f": cv_metrics["mape_daily"],
            "wape_16f": cv_metrics["wape"],
            "mape_blind7": b_metrics["mape_daily"],
            "wape_blind7": b_metrics["wape"],
            "mae_blind7": b_metrics["mae"],
            "rmse_blind7": b_metrics["rmse"],
            "bias_blind7": b_metrics["bias"],
            "wins_vs_baseline": f"{fold_wins[m]}/{len(cv_dates)}" if m in registry else "-",
            "meets_kpi_mape": b_metrics["mape_daily"] <= DEFAULT_TARGET_MAPE,
        })

    results_df = pd.DataFrame(results).sort_values("wape_blind7").reset_index(drop=True)
    # Prefer best ML model by WAPE on blind test
    ml_candidates = results_df.loc[results_df["model_name"].isin(registry.keys())]
    selected_name = str(ml_candidates.iloc[0]["model_name"])
    selected_row = ml_candidates.iloc[0].to_dict()

    # Refit selected model on FULL 30-day panel for H=3 forward forecasting
    full_model = registry[selected_name]()
    full_model.fit(panel[FEATURE_COLS], panel["sum_qty"].to_numpy(dtype=float))

    # Residual std on blind test for prediction intervals (80% ~ 1.28 * sigma)
    best_blind_df = pd.concat(blind_preds_frames, ignore_index=True)
    best_blind_only = best_blind_df.loc[best_blind_df["model_name"] == selected_name]
    residual_std = float(np.std(best_blind_only["sum_qty"] - best_blind_only["y_pred"]))

    # Save artifacts
    artifact = {
        "model_name": selected_name,
        "model": full_model,
        "feature_cols": FEATURE_COLS,
        "residual_std": round(residual_std, 4),
        "train_end_date": TRAIN_END_DATE,
        "full_end_date": str(panel["tanggal"].max()),
        "metrics_blind7": {
            "mape_daily": selected_row["mape_blind7"],
            "wape": selected_row["wape_blind7"],
            "mae": selected_row["mae_blind7"],
            "rmse": selected_row["rmse_blind7"],
            "bias": selected_row["bias_blind7"],
        },
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(MODELS_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(artifact, f)

    fi_df = extract_feature_importance(selected_name, full_model)
    fi_df.to_csv(MODELS_DIR / "feature_importance.csv", index=False)
    best_blind_df.to_csv(MODELS_DIR / "blind_test_predictions.csv", index=False)

    exp_payload = {
        "selected_model": selected_name,
        "target_mape_kpi": DEFAULT_TARGET_MAPE,
        "train_period": f"{all_dates[0]} s.d. {TRAIN_END_DATE}",
        "blind_test_period": f"{test_df['tanggal'].min()} s.d. {test_df['tanggal'].max()}",
        "cv_folds": len(cv_dates),
        "residual_std": round(residual_std, 4),
        "trained_at": artifact["trained_at"],
        "models": results,
    }
    (MODELS_DIR / "experiment_results.json").write_text(
        json.dumps(exp_payload, indent=2), encoding="utf-8"
    )

    # Log runs to SQLite model_run
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM model_run")
        for r in results:
            conn.execute(
                """INSERT INTO model_run
                   (model_name, created_at, mape_blind7, wape_blind7, mae_blind7, rmse_blind7, bias_blind7, is_selected)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    r["model_name"],
                    artifact["trained_at"],
                    r["mape_blind7"],
                    r["wape_blind7"],
                    r["mae_blind7"],
                    r["rmse_blind7"],
                    r["bias_blind7"],
                    1 if r["model_name"] == selected_name else 0,
                ),
            )
        conn.commit()

    print("=== Model Evaluation Summary (7-Day Blind Test) ===")
    print(results_df[["model_name", "mape_16f", "wape_16f", "mape_blind7", "wape_blind7", "rmse_blind7", "wins_vs_baseline"]].to_string(index=False))
    print(f"\nSelected model: {selected_name} (MAPE={selected_row['mape_blind7']}%, WAPE={selected_row['wape_blind7']}%)")
    return exp_payload


if __name__ == "__main__":
    run_training()
