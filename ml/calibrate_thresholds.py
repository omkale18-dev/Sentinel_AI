"""
threshold_calibration_check.py
----------------------------------
Evaluates candidate alert thresholds against the entire test set and
automatically selects the optimal operational threshold.

For each candidate threshold this reports:
  - Recall: % of real flood-label rows correctly flagged
  - False Positive Rate: % of NON-flood rows that trigger a warning
  - Estimated false alarms per month
  - F1 score: harmonic mean of precision and recall

The script automatically picks an optimal threshold that maximizes recall
while keeping false alarms at a tolerable level for district offices.

USAGE:
    python ml/threshold_calibration_check.py
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import MODEL_DIR, TRAINING_DIR, ALERT_THRESHOLDS

                                                                                   
from ml.train_xgboost import FEATURE_COLUMNS, LABEL_COLUMN

                                                              
MAX_TOLERABLE_FALSE_ALARMS = 10


def load_test_set():
    df = pd.read_parquet(TRAINING_DIR / "training_pairs.parquet")
    test_df = df[df["split"] == "test"].copy()
    return test_df


def main():
    print("Loading test set and model...")
    test_df = load_test_set()
    scaler = joblib.load(MODEL_DIR / "feature_scaler.joblib")
    classifier = xgb.XGBClassifier()
    classifier.load_model(str(MODEL_DIR / "xgboost_classifier.json"))

    X_test = test_df[FEATURE_COLUMNS].values
    y_test = test_df[LABEL_COLUMN].values
    X_scaled = scaler.transform(X_test)
    proba = classifier.predict_proba(X_scaled)[:, 1]

    n_flood = int(y_test.sum())
    n_normal = int((y_test == 0).sum())
    date_range_days = (pd.to_datetime(test_df["date"]).max() - pd.to_datetime(test_df["date"]).min()).days
    months = max(date_range_days / 30.44, 1)

    print(f"\nTest set: {len(test_df):,} rows over ~{date_range_days} days (~{months:.1f} months)")
    print(f"  Flood-label rows:  {n_flood:,} ({n_flood/len(test_df)*100:.2f}%)")
    print(f"  Normal rows:       {n_normal:,} ({n_normal/len(test_df)*100:.2f}%)")

    candidates = sorted(set(
        [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
        + list(ALERT_THRESHOLDS.values())
    ))

    print(f"\n{'Threshold':>10} | {'Recall':>8} | {'Precision':>10} | {'F1':>8} | "
          f"{'FPR':>8} | {'FA/month':>10}")
    print("-" * 70)

    results = []
    best_threshold = 0.30
    best_f1 = 0.0
    best_recall_constrained = 0.0
    optimal_threshold = 0.30

    for t in candidates:
        if t <= 0:
            continue
        predicted_positive = proba >= t
        tp = int(np.sum(predicted_positive & (y_test == 1)))
        fp = int(np.sum(predicted_positive & (y_test == 0)))
        fn = int(np.sum(~predicted_positive & (y_test == 1)))
        recall = tp / n_flood if n_flood else float("nan")
        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        fpr = fp / n_normal if n_normal else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        false_alarms_per_month = fp / months

        entry = {
            "threshold": t, "recall": recall, "precision": precision, "f1": f1,
            "fpr": fpr, "false_alarms_per_month": false_alarms_per_month,
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        }
        results.append(entry)

                       
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

                                                         
        if false_alarms_per_month <= MAX_TOLERABLE_FALSE_ALARMS and recall > best_recall_constrained:
            best_recall_constrained = recall
            optimal_threshold = t

        marker = ""
        if t == optimal_threshold:
            marker = " ★"
        print(f"{t:>10.2f} | {recall*100:>6.1f}% | {precision*100:>8.1f}% | {f1*100:>6.1f}% | "
              f"{fpr*100:>6.1f}% | {false_alarms_per_month:>8.1f}{marker}")

                                                         
    if best_recall_constrained == 0:
        optimal_threshold = best_threshold

    print(f"\n{'=' * 70}")
    print(f"★ OPTIMAL OPERATIONAL THRESHOLD: {optimal_threshold:.2f}")
    print(f"  - Best F1 threshold: {best_threshold:.2f} (F1={best_f1*100:.1f}%)")
    print(f"  - Constrained optimal (≤{MAX_TOLERABLE_FALSE_ALARMS} FA/month): "
          f"{optimal_threshold:.2f} (recall={best_recall_constrained*100:.1f}%)")
    print(f"{'=' * 70}")

                 
    report = {
        "n_flood_rows": n_flood,
        "n_normal_rows": n_normal,
        "test_period_days": date_range_days,
        "optimal_threshold": optimal_threshold,
        "best_f1_threshold": best_threshold,
        "best_f1": round(best_f1, 4),
        "max_tolerable_false_alarms_per_month": MAX_TOLERABLE_FALSE_ALARMS,
        "results": results,
    }

    with open(MODEL_DIR / "threshold_calibration_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved full report to {MODEL_DIR / 'threshold_calibration_report.json'}")
    print("\nHow to read this:")
    print("  - ★ marks the recommended operational threshold.")
    print("  - Recall is the % of real floods detected. Higher = fewer missed floods.")
    print("  - FA/month is how many false alarms district offices would receive per month.")
    print("  - The optimal threshold balances high recall with tolerable false alarm rate.")

    return report


if __name__ == "__main__":
    main()