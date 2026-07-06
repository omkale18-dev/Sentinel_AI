"""
Train XGBoost Flood Prediction Models.

Trains regression (downstream discharge) and classification (flood yes/no)
models with persistence baseline comparison and real flood event validation.

Usage:
    python train_xgboost.py                # Full training + validation
    python train_xgboost.py --validate-only  # Just run validation
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    TRAINING_DIR, MODEL_DIR,
    XGBOOST_PARAMS, XGBOOST_CLASSIFIER_PARAMS,
    ALERT_THRESHOLDS,
)

logger = logging.getLogger(__name__)

# Features the model uses (must match build_training_pairs.py)
FEATURE_COLUMNS = [
    "upstream_discharge",
    "upstream_discharge_change_1d",
    "upstream_discharge_change_3d",
    "upstream_discharge_change_7d",
    "upstream_discharge_rolling_mean_7d",
    "upstream_discharge_rolling_max_7d",
    "catchment_rainfall_1d",
    "catchment_rainfall_3d",
    "catchment_rainfall_7d",
    "soil_moisture",
    "temperature",
    "day_of_year_sin",
    "day_of_year_cos",
    "downstream_discharge_current",
]

TARGET_COLUMN = "target_downstream_discharge"
LABEL_COLUMN = "flood_label"


def load_training_data() -> tuple:
    """Load and split training data from parquet file."""
    parquet_file = TRAINING_DIR / "training_pairs.parquet"
    if not parquet_file.exists():
        raise FileNotFoundError(
            f"Training data not found at {parquet_file}.\n"
            "Run 'python run.py --download-data' first."
        )

    df = pd.read_parquet(parquet_file)
    logger.info(f"Loaded {len(df):,} training pairs from {parquet_file.name}")

    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    logger.info(f"Train: {len(train_df):,} | Test: {len(test_df):,}")
    logger.info(f"Train flood rate: {train_df[LABEL_COLUMN].mean():.4f}")
    logger.info(f"Test flood rate:  {test_df[LABEL_COLUMN].mean():.4f}")

    return train_df, test_df


def train_regression_model(X_train, y_train, X_test, y_test, scaler):
    """Train XGBoost regression model for downstream discharge prediction."""
    import xgboost as xgb

    logger.info("\n--- Training Regression Model ---")

    model = xgb.XGBRegressor(**XGBOOST_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

                 
    y_pred = model.predict(X_test)

             
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    logger.info(f"  MAE:  {mae:.2f} m³/s")
    logger.info(f"  RMSE: {rmse:.2f} m³/s")
    logger.info(f"  R²:   {r2:.4f}")

                        
    importance = dict(zip(FEATURE_COLUMNS, model.feature_importances_.tolist()))
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    logger.info(f"\n  Top 5 features (gain):")
    for feat, imp in sorted_imp[:5]:
        logger.info(f"    {feat}: {imp:.4f}")

                
    model_path = MODEL_DIR / "xgboost_regressor.json"
    model.save_model(str(model_path))
    logger.info(f"  ✓ Saved to {model_path.name}")

    return model, {"mae": mae, "rmse": rmse, "r2": r2, "feature_importance": importance}


def train_classification_model(X_train, y_train, X_test, y_test):
    """Train XGBoost binary classifier for flood prediction."""
    import xgboost as xgb

    logger.info("\n--- Training Classification Model ---")

    model = xgb.XGBClassifier(**XGBOOST_CLASSIFIER_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

                 
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

             
    auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.0
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    logger.info(f"  AUC:       {auc:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1:        {f1:.4f}")

          
    model_path = MODEL_DIR / "xgboost_classifier.json"
    model.save_model(str(model_path))
    logger.info(f"  ✓ Saved to {model_path.name}")

    return model, {"auc": auc, "precision": precision, "recall": recall, "f1": f1}


def train_quantile_models(X_train, y_train, X_test, y_test):
    """Train quantile regression models for confidence intervals and compute coverage."""
    import xgboost as xgb

    logger.info("\n--- Training Quantile Models (10th/90th percentile) ---")
    results = {}
    preds = {}

    for alpha, name, filename in [
        (0.1, "10th percentile (lower bound)", "xgboost_quantile_low.json"),
        (0.9, "90th percentile (upper bound)", "xgboost_quantile_high.json"),
    ]:
        params = XGBOOST_PARAMS.copy()
        params["objective"] = "reg:quantileerror"
        params["quantile_alpha"] = alpha
        params["max_depth"] = 6
        params["n_estimators"] = 300
        params["min_child_weight"] = 10
        del params["eval_metric"]                         

        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_pred = model.predict(X_test)
        preds[alpha] = y_pred
        mae = mean_absolute_error(y_test, y_pred)
        logger.info(f"  {name}: MAE = {mae:.2f} m³/s")

        model_path = MODEL_DIR / filename
        model.save_model(str(model_path))
        results[f"quantile_{alpha}"] = {"mae": float(mae)}

                                                     
    if 0.1 in preds and 0.9 in preds:
        y_low = preds[0.1]
        y_high = preds[0.9]
                                                                             
        in_interval = (y_test >= y_low) & (y_test <= y_high)
        coverage = float(np.mean(in_interval))
        logger.info(f"  Confidence Interval Coverage (Expected 80.0%): {coverage * 100:.1f}%")
        results["coverage"] = coverage
        results["average_width"] = float(np.mean(y_high - y_low))
    
    return results


def compute_persistence_baseline(test_df: pd.DataFrame) -> dict:
    """
    Compute the persistence baseline: "discharge tomorrow = discharge today."

    This is a surprisingly strong baseline for slow-moving rivers and MUST
    be reported against. If the model can't beat persistence, it's useless.
    """
    logger.info("\n--- Persistence Baseline ---")
    logger.info("  (Prediction: downstream discharge tomorrow = downstream discharge today)")

    y_true = test_df[TARGET_COLUMN].values
    y_persist = test_df["downstream_discharge_current"].values

                         
    valid = ~(np.isnan(y_true) | np.isnan(y_persist))
    y_true = y_true[valid]
    y_persist = y_persist[valid]

    mae = mean_absolute_error(y_true, y_persist)
    rmse = np.sqrt(mean_squared_error(y_true, y_persist))

    logger.info(f"  Persistence MAE:  {mae:.2f} m³/s")
    logger.info(f"  Persistence RMSE: {rmse:.2f} m³/s")

    return {"mae": float(mae), "rmse": float(rmse)}


def validate_flood_events(model, scaler, test_df: pd.DataFrame) -> dict:
    """Validate model predictions against known historical flood events."""
    events_file = TRAINING_DIR / "flood_events.json"
    if not events_file.exists():
        logger.warning("  No flood_events.json found, skipping event validation")
        return {"total_events": 0, "hit_rate": 0, "avg_lead_hours": 0}

    with open(events_file) as f:
        flood_data = json.load(f)

    events = flood_data.get("events", [])
    test_events = [
        e for e in events
        if pd.Timestamp(e["start_date"]).year >= 2020
    ]

    logger.info(f"\n--- Flood Event Validation ---")
    logger.info(f"  Total events in test period: {len(test_events)}")

    if not test_events:
        return {"total_events": 0, "hit_rate": 0, "avg_lead_hours": 0,
                "optimal_threshold": 0.30, "per_threshold": {}}

                                         
    eval_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    threshold_metrics = {t: {"hits": 0, "total": 0, "lead_times": []} for t in eval_thresholds}
    pre_event_window_days = 14                                                         

    for event in test_events:
        event_start = pd.Timestamp(event["start_date"])
        river = event.get("river", "")

                                          
        pre_event = test_df[
            (pd.to_datetime(test_df["date"]) >= event_start - pd.Timedelta(days=pre_event_window_days))
            & (pd.to_datetime(test_df["date"]) < event_start)
            & (test_df["river_name"] == river)
        ]

        if pre_event.empty:
            continue

        X_pre = pre_event[FEATURE_COLUMNS].values
        X_pre_scaled = scaler.transform(X_pre)
        proba = model.predict_proba(X_pre_scaled)[:, 1]

        for t in eval_thresholds:
            threshold_metrics[t]["total"] += 1
            if (proba >= t).any():
                threshold_metrics[t]["hits"] += 1
                first_idx = int(np.argmax(proba >= t))
                warning_date = pd.to_datetime(pre_event.iloc[first_idx]["date"])
                lead_h = (event_start - warning_date).total_seconds() / 3600.0
                threshold_metrics[t]["lead_times"].append(lead_h)

    # Find optimal threshold (best hit rate with reasonable threshold)
    best_threshold = 0.30
    best_hit_rate = 0.0
    for t in eval_thresholds:
        m = threshold_metrics[t]
        rate = m["hits"] / m["total"] if m["total"] > 0 else 0
                                                                   
        if t >= 0.10 and rate > best_hit_rate:
            best_hit_rate = rate
            best_threshold = t

    # Report at optimal threshold
    opt_m = threshold_metrics[best_threshold]
    opt_hits = opt_m["hits"]
    opt_total = opt_m["total"]
    opt_avg_lead = np.mean(opt_m["lead_times"]) if opt_m["lead_times"] else 0

    logger.info(f"  Optimal threshold: {best_threshold:.2f}")
    logger.info(f"  Hit rate at optimal: {best_hit_rate:.1%} ({opt_hits}/{opt_total})")
    logger.info(f"  Average lead time: {opt_avg_lead:.1f} hours")

                                     
    for t in [0.10, 0.20, 0.30, 0.50]:
        m = threshold_metrics[t]
        rate = m["hits"] / m["total"] if m["total"] > 0 else 0
        avg_lead = np.mean(m["lead_times"]) if m["lead_times"] else 0
        logger.info(f"  Threshold {t:.2f}: {rate:.1%} ({m['hits']}/{m['total']}), lead={avg_lead:.1f}h")

    per_threshold = {}
    for t in eval_thresholds:
        m = threshold_metrics[t]
        total = m["total"]
        per_threshold[str(t)] = {
            "hits": m["hits"],
            "total": total,
            "hit_rate": round(m["hits"] / total, 4) if total > 0 else 0,
            "avg_lead_hours": round(np.mean(m["lead_times"]), 1) if m["lead_times"] else 0,
        }

    return {
        "total_events": opt_total,
        "hits": opt_hits,
        "hit_rate": float(best_hit_rate),
        "avg_lead_hours": float(opt_avg_lead),
        "optimal_threshold": best_threshold,
        "pre_event_window_days": pre_event_window_days,
        "per_threshold": per_threshold,
    }


def per_river_metrics(model, scaler, test_df: pd.DataFrame) -> dict:
    """Compute metrics broken down by river."""
    logger.info("\n--- Per-River Performance ---")
    river_metrics = {}

    for river_name in test_df["river_name"].unique():
        river_data = test_df[test_df["river_name"] == river_name]
        X = scaler.transform(river_data[FEATURE_COLUMNS].values)
        y_true = river_data[TARGET_COLUMN].values

        y_pred = model.predict(X)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        logger.info(f"  {river_name}: MAE={mae:.1f}, RMSE={rmse:.1f} ({len(river_data)} samples)")
        river_metrics[river_name] = {"mae": float(mae), "rmse": float(rmse), "n_samples": len(river_data)}

    return river_metrics


def main():
    parser = argparse.ArgumentParser(description="Train XGBoost flood prediction models")
    parser.add_argument("--validate-only", action="store_true", help="Only run validation")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.validate_only:
                                                 
        report_file = MODEL_DIR / "training_report.json"
        if report_file.exists():
            with open(report_file) as f:
                report = json.load(f)
            logger.info(json.dumps(report, indent=2))
        else:
            logger.error("No training report found. Run training first.")
        return

               
    train_df, test_df = load_training_data()

                      
    X_train = train_df[FEATURE_COLUMNS].values
    X_test = test_df[FEATURE_COLUMNS].values
    y_train_reg = train_df[TARGET_COLUMN].values
    y_test_reg = test_df[TARGET_COLUMN].values
    y_train_clf = train_df[LABEL_COLUMN].values
    y_test_clf = test_df[LABEL_COLUMN].values

                    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

                 
    scaler_path = MODEL_DIR / "feature_scaler.joblib"
    joblib.dump(scaler, str(scaler_path))
    logger.info(f"✓ Saved feature scaler to {scaler_path.name}")

    # Persistence baseline
    persistence = compute_persistence_baseline(test_df)

                            
    reg_model, reg_metrics = train_regression_model(
        X_train_scaled, y_train_reg, X_test_scaled, y_test_reg, scaler
    )

    # Compare with persistence
    logger.info(f"\n--- XGBoost vs Persistence ---")
    logger.info(f"  XGBoost MAE:     {reg_metrics['mae']:.2f}")
    logger.info(f"  Persistence MAE: {persistence['mae']:.2f}")
    skill = 1 - reg_metrics['mae'] / persistence['mae'] if persistence['mae'] > 0 else 0
    logger.info(f"  Skill score:     {skill:.4f} ({'BEATS' if skill > 0 else 'LOSES TO'} persistence)")


    clf_model, clf_metrics = train_classification_model(
        X_train_scaled, y_train_clf, X_test_scaled, y_test_clf
    )

                           
    quantile_metrics = train_quantile_models(
        X_train_scaled, y_train_reg, X_test_scaled, y_test_reg
    )

                         
    river_metrics = per_river_metrics(reg_model, scaler, test_df)

                                   
    event_validation = validate_flood_events(clf_model, scaler, test_df)

                             
    report = {
        "trained_at": datetime.now().isoformat(),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "features": FEATURE_COLUMNS,
        "model_type": "xgboost",
        "regression": reg_metrics,
        "classification": clf_metrics,
        "persistence_baseline": persistence,
        "skill_score": float(skill),
        "quantile_models": quantile_metrics,
        "per_river": river_metrics,
        "flood_event_validation": event_validation,
        "feature_importance": reg_metrics.get("feature_importance", {}),
    }

    report_file = MODEL_DIR / "training_report.json"
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"\n✓ Training report saved to {report_file.name}")

    logger.info(f"\n{'=' * 60}")
    logger.info("TRAINING COMPLETE")
    logger.info(f"{'=' * 60}")
    logger.info(f"  Regression MAE:   {reg_metrics['mae']:.2f} m³/s")
    logger.info(f"  Classification AUC: {clf_metrics['auc']:.4f}")
    logger.info(f"  Beats persistence: {'✓ YES' if skill > 0 else '✗ NO'} (skill={skill:.4f})")
    logger.info(f"  Flood event hits:  {event_validation.get('hit_rate', 0):.1%}")


if __name__ == "__main__":
    main()