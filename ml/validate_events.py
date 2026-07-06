"""
validate_real_events.py
--------------------------
Validates model performance against documented real flood events (2019-2023)
across all 6 monitored river systems.

The validator checks whether the model produces a warning signal in the
pre-event window before each documented flood, across multiple thresholds,
and identifies the optimal operational threshold.

Key improvements over the initial version:
- 14-day pre-event window (matches longest travel time + buffer)
- All 6 rivers included (Brahmaputra, Barak, Kosi, Gandak, Bagmati, Mahananda)
- Per-river breakdown in summary
- Automatic optimal threshold selection (maximize recall at ≤ 5 false alarms/month)
- Results saved to training report for integration

USAGE:
    python ml/validate_real_events.py
    python ml/validate_real_events.py --save   # Also update training_report.json
"""

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import MODEL_DIR, TRAINING_DIR

# Feature columns — must match train_xgboost.py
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

# Pre-event window: how many days before the event start to check for warnings
PRE_EVENT_WINDOW_DAYS = 14

                                                              
# Sourced from CWC flood bulletins, ASDMA/BSDMA reports, and media documentation
REAL_EVENTS = [
                                     
                
    {"river": "Brahmaputra", "station": "Guwahati", "start_date": "2019-07-12",
     "end_date": "2019-07-20", "description": "July 2019 flood wave"},
    {"river": "Brahmaputra", "station": "Dhubri", "start_date": "2019-07-12",
     "end_date": "2019-07-20", "description": "July 2019 flood wave (downstream)"},

                
    {"river": "Brahmaputra", "station": "Guwahati", "start_date": "2020-06-25",
     "end_date": "2020-07-20", "description": "Summer 2020 severe wave"},
    {"river": "Brahmaputra", "station": "Dhubri", "start_date": "2020-06-25",
     "end_date": "2020-07-20", "description": "Summer 2020 severe wave (downstream)"},

                
    {"river": "Brahmaputra", "station": "Guwahati", "start_date": "2021-08-28",
     "end_date": "2021-09-08", "description": "Late Aug 2021 flood wave"},
    {"river": "Brahmaputra", "station": "Dhubri", "start_date": "2021-08-28",
     "end_date": "2021-09-08", "description": "Late Aug 2021 flood wave (downstream)"},

                         
    {"river": "Brahmaputra", "station": "Guwahati", "start_date": "2022-05-14",
     "end_date": "2022-05-18", "description": "May 2022 Wave 1 (ASDMA)"},
    {"river": "Brahmaputra", "station": "Dhubri", "start_date": "2022-05-14",
     "end_date": "2022-05-18", "description": "May 2022 Wave 1 (downstream)"},

                               
    {"river": "Brahmaputra", "station": "Guwahati", "start_date": "2022-06-14",
     "end_date": "2022-06-20", "description": "June 2022 Wave 2 (most severe)"},
    {"river": "Brahmaputra", "station": "Dhubri", "start_date": "2022-06-14",
     "end_date": "2022-06-20", "description": "June 2022 Wave 2 (downstream)"},

               
    {"river": "Brahmaputra", "station": "Guwahati", "start_date": "2023-06-14",
     "end_date": "2023-06-22", "description": "June 2023 monsoon wave"},
    {"river": "Brahmaputra", "station": "Dhubri", "start_date": "2023-06-14",
     "end_date": "2023-06-22", "description": "June 2023 monsoon wave (downstream)"},

                               
    {"river": "Barak", "station": "Silchar", "start_date": "2022-06-18",
     "end_date": "2022-06-25", "description": "June 2022 Silchar breach"},
    {"river": "Barak", "station": "Badarpurghat", "start_date": "2022-06-18",
     "end_date": "2022-06-25", "description": "June 2022 Barak flood wave"},
    {"river": "Barak", "station": "Silchar", "start_date": "2020-07-15",
     "end_date": "2020-07-22", "description": "July 2020 Barak flood"},
    {"river": "Barak", "station": "Badarpurghat", "start_date": "2020-07-15",
     "end_date": "2020-07-22", "description": "July 2020 Barak flood (downstream)"},

                              
    {"river": "Kosi", "station": "Kursela", "start_date": "2019-07-15",
     "end_date": "2019-08-10", "description": "2019 Kosi monsoon flood"},
    {"river": "Kosi", "station": "Kursela", "start_date": "2020-07-20",
     "end_date": "2020-08-15", "description": "2020 Kosi monsoon flood"},
    {"river": "Kosi", "station": "Kursela", "start_date": "2021-08-01",
     "end_date": "2021-08-20", "description": "2021 Kosi August flood"},
    {"river": "Kosi", "station": "Kursela", "start_date": "2022-07-10",
     "end_date": "2022-07-25", "description": "2022 Kosi July flood"},
    {"river": "Kosi", "station": "Kursela", "start_date": "2023-07-05",
     "end_date": "2023-07-20", "description": "2023 Kosi monsoon flood"},

                                
    {"river": "Gandak", "station": "Hajipur", "start_date": "2020-07-25",
     "end_date": "2020-08-10", "description": "2020 Gandak monsoon flood"},
    {"river": "Gandak", "station": "Hajipur", "start_date": "2021-08-10",
     "end_date": "2021-08-22", "description": "2021 Gandak August flood"},
    {"river": "Gandak", "station": "Hajipur", "start_date": "2022-08-05",
     "end_date": "2022-08-18", "description": "2022 Gandak flood"},

                                 
    {"river": "Bagmati", "station": "Hayaghat", "start_date": "2020-07-20",
     "end_date": "2020-08-05", "description": "2020 Bagmati monsoon flood"},
    {"river": "Bagmati", "station": "Hayaghat", "start_date": "2021-08-15",
     "end_date": "2021-08-28", "description": "2021 Bagmati flood"},
    {"river": "Bagmati", "station": "Hayaghat", "start_date": "2022-07-20",
     "end_date": "2022-08-02", "description": "2022 Bagmati flood"},

                                   
    {"river": "Mahananda", "station": "Mirganj", "start_date": "2020-07-18",
     "end_date": "2020-08-02", "description": "2020 Mahananda monsoon flood"},
    {"river": "Mahananda", "station": "Mirganj", "start_date": "2021-08-05",
     "end_date": "2021-08-18", "description": "2021 Mahananda flood"},
    {"river": "Mahananda", "station": "Mirganj", "start_date": "2022-07-15",
     "end_date": "2022-07-28", "description": "2022 Mahananda flood"},
]


def load_validation_data():
    """Load training pairs and model for validation."""
    parquet_path = TRAINING_DIR / "training_pairs.parquet"
    if not parquet_path.exists():
        print(f"ERROR: Training pairs not found at {parquet_path}")
        print("Run 'python data/build_training_pairs.py' first.")
        sys.exit(1)

    df = pd.read_parquet(parquet_path)

    scaler_path = MODEL_DIR / "feature_scaler.joblib"
    clf_path = MODEL_DIR / "xgboost_classifier.json"

    if not scaler_path.exists() or not clf_path.exists():
        print("ERROR: Model files not found. Run 'python ml/train_xgboost.py' first.")
        sys.exit(1)

    scaler = joblib.load(scaler_path)
    clf = xgb.XGBClassifier()
    clf.load_model(str(clf_path))

    return df, scaler, clf


def validate_event(event, df, scaler, clf, thresholds):
    """Validate a single flood event. Returns per-threshold results."""
    event_start = pd.Timestamp(event["start_date"])
    river = event["river"]
    station = event["station"]

                                                 
    pre_event = df[
        (pd.to_datetime(df["date"]) >= event_start - pd.Timedelta(days=PRE_EVENT_WINDOW_DAYS))
        & (pd.to_datetime(df["date"]) < event_start)
        & (df["river_name"] == river)
        & (df["downstream_station"] == station)
    ].sort_values("date")

    if pre_event.empty:
        return None                                    

    X_pre = pre_event[FEATURE_COLUMNS].values
    X_pre_scaled = scaler.transform(X_pre)
    probs = clf.predict_proba(X_pre_scaled)[:, 1]

    results = {
        "peak_probability": float(np.max(probs)),
        "n_pre_event_days": len(pre_event),
        "split": pre_event.iloc[0].get("split", "unknown"),
        "thresholds": {},
    }

    for t in thresholds:
        if (probs >= t).any():
            first_warn_idx = int(np.argmax(probs >= t))
            warning_date = pd.to_datetime(pre_event.iloc[first_warn_idx]["date"])
            lead_time_hours = (event_start - warning_date).total_seconds() / 3600.0
            results["thresholds"][str(t)] = {
                "hit": True,
                "lead_time_hours": round(lead_time_hours, 1),
                "trigger_probability": float(probs[first_warn_idx]),
            }
        else:
            results["thresholds"][str(t)] = {"hit": False}

    return results


def find_optimal_threshold(threshold_metrics, thresholds, max_false_alarms_per_month=5):
    """
    Find the optimal operational threshold.

    Strategy: Among thresholds with ≤ max_false_alarms_per_month,
    pick the one with the highest hit rate. If none meet the false alarm
    constraint, pick the one with the best F1-like balance.
    """
                                                   
    calibration_file = MODEL_DIR / "threshold_calibration_report.json"
    false_alarm_rates = {}

    if calibration_file.exists():
        with open(calibration_file) as f:
            cal_data = json.load(f)
        for entry in cal_data.get("results", []):
            false_alarm_rates[entry["threshold"]] = entry.get("false_alarms_per_month", float("inf"))

    best_threshold = 0.30                
    best_hit_rate = 0.0

    for t in thresholds:
        metrics = threshold_metrics.get(t, {})
        total = metrics.get("total", 0)
        hits = metrics.get("hits", 0)
        if total == 0:
            continue

        hit_rate = hits / total
        fa_rate = false_alarm_rates.get(t, float("inf"))

        if fa_rate <= max_false_alarms_per_month and hit_rate > best_hit_rate:
            best_hit_rate = hit_rate
            best_threshold = t

                                                                                  
    if best_hit_rate == 0:
        for t in thresholds:
            metrics = threshold_metrics.get(t, {})
            total = metrics.get("total", 0)
            hits = metrics.get("hits", 0)
            if total == 0:
                continue
            hit_rate = hits / total
            fa_rate = false_alarm_rates.get(t, float("inf"))
            if fa_rate <= 15 and hit_rate > best_hit_rate:
                best_hit_rate = hit_rate
                best_threshold = t

    return best_threshold, best_hit_rate


def main():
    parser = argparse.ArgumentParser(description="Validate model against real flood events")
    parser.add_argument("--save", action="store_true",
                        help="Save results to training_report.json")
    args = parser.parse_args()

    print("Loading data and model...")
    df, scaler, clf = load_validation_data()

    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    threshold_metrics = {t: {"hits": 0, "total": 0, "lead_times": []} for t in thresholds}
    river_metrics = {}

    print("=" * 70)
    print("REAL HISTORICAL FLOOD VALIDATION (ALL RIVERS)")
    print(f"Pre-event window: {PRE_EVENT_WINDOW_DAYS} days")
    print("=" * 70)
    print()

    evaluated_count = 0
    skipped_count = 0

    for idx, event in enumerate(REAL_EVENTS):
        result = validate_event(event, df, scaler, clf, thresholds)

        if result is None:
            skipped_count += 1
            continue

        evaluated_count += 1
        river = event["river"]
        if river not in river_metrics:
            river_metrics[river] = {t: {"hits": 0, "total": 0, "lead_times": []} for t in thresholds}

        print(f"Event {idx + 1}: {event['description']}")
        print(f"  Location: {event['river']} at {event['station']} | "
              f"Start: {event['start_date']} ({result['split'].upper()})")
        print(f"  Pre-event days found: {result['n_pre_event_days']} | "
              f"Peak warning probability: {result['peak_probability'] * 100:.1f}%")

        for t in thresholds:
            t_str = str(t)
            t_result = result["thresholds"][t_str]
            threshold_metrics[t]["total"] += 1
            river_metrics[river][t]["total"] += 1

            if t_result["hit"]:
                threshold_metrics[t]["hits"] += 1
                threshold_metrics[t]["lead_times"].append(t_result["lead_time_hours"])
                river_metrics[river][t]["hits"] += 1
                river_metrics[river][t]["lead_times"].append(t_result["lead_time_hours"])

                if t in [0.10, 0.20, 0.30, 0.50]:
                    print(f"    [+] Threshold {t:.2f}: WARNING {t_result['lead_time_hours']:.0f}h early "
                          f"(prob: {t_result['trigger_probability'] * 100:.1f}%)")
            else:
                if t in [0.10, 0.20, 0.30, 0.50]:
                    print(f"    [x] Threshold {t:.2f}: MISSED")
        print()

                       
    print("=" * 70)
    print("OVERALL SUMMARY")
    print("=" * 70)
    print(f"Events evaluated: {evaluated_count} | Skipped (no data): {skipped_count}")
    print()

    print(f"{'Threshold':>10} | {'Hit Rate':>10} | {'Hits/Total':>12} | {'Avg Lead (h)':>13}")
    print("-" * 55)

    for t in thresholds:
        m = threshold_metrics[t]
        hits = m["hits"]
        total = m["total"]
        hit_rate = hits / total if total > 0 else 0
        avg_lead = np.mean(m["lead_times"]) if m["lead_times"] else 0
        marker = " < " if t in [0.15, 0.20] else ""
        print(f"{t:>10.2f} | {hit_rate * 100:>8.1f}%  | {hits:>4}/{total:<5}  | {avg_lead:>11.1f}h{marker}")

    # Optimal threshold
    optimal_t, optimal_hr = find_optimal_threshold(threshold_metrics, thresholds)
    print(f"\n* Optimal operational threshold: {optimal_t:.2f} "
          f"(hit rate: {optimal_hr * 100:.1f}%)")

                         
    print()
    print("=" * 70)
    print("PER-RIVER BREAKDOWN (at optimal threshold {:.2f})".format(optimal_t))
    print("=" * 70)

    for river_name in sorted(river_metrics.keys()):
        rm = river_metrics[river_name].get(optimal_t, {})
        hits = rm.get("hits", 0)
        total = rm.get("total", 0)
        rate = hits / total if total > 0 else 0
        avg_lead = np.mean(rm.get("lead_times", [])) if rm.get("lead_times") else 0
        print(f"  {river_name:<15} | Hit rate: {rate * 100:.1f}% ({hits}/{total}) | "
              f"Avg lead: {avg_lead:.1f}h")

                        
    validation_results = {
        "total_events": evaluated_count,
        "skipped_events": skipped_count,
        "pre_event_window_days": PRE_EVENT_WINDOW_DAYS,
        "optimal_threshold": optimal_t,
        "optimal_hit_rate": round(optimal_hr, 4),
        "per_threshold": {},
        "per_river": {},
    }

    for t in thresholds:
        m = threshold_metrics[t]
        total = m["total"]
        hits = m["hits"]
        validation_results["per_threshold"][str(t)] = {
            "hits": hits,
            "total": total,
            "hit_rate": round(hits / total, 4) if total > 0 else 0,
            "avg_lead_hours": round(np.mean(m["lead_times"]), 1) if m["lead_times"] else 0,
        }

    for river_name, river_m in river_metrics.items():
        rm = river_m.get(optimal_t, {})
        hits = rm.get("hits", 0)
        total = rm.get("total", 0)
        validation_results["per_river"][river_name] = {
            "hits": hits,
            "total": total,
            "hit_rate": round(hits / total, 4) if total > 0 else 0,
            "avg_lead_hours": round(np.mean(rm.get("lead_times", [])), 1) if rm.get("lead_times") else 0,
        }

                  
    results_file = MODEL_DIR / "flood_event_validation.json"
    with open(results_file, "w") as f:
        json.dump(validation_results, f, indent=2)
    print(f"\n[OK] Validation results saved to {results_file}")

                                       
    if args.save:
        report_file = MODEL_DIR / "training_report.json"
        if report_file.exists():
            with open(report_file) as f:
                report = json.load(f)
            report["flood_event_validation"] = validation_results
            with open(report_file, "w") as f:
                json.dump(report, f, indent=2)
            print(f"[OK] Updated {report_file} with validation results")

    return validation_results


if __name__ == "__main__":
    main()