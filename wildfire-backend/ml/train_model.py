import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, mean_absolute_error, r2_score, roc_auc_score
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "wildfire_data.csv"
MODEL_DIR = BASE_DIR / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "ndvi", "ndvi_14d_trend",
    "current_temp_c", "temp_anomaly_c", "humidity_pct",
    "wind_speed_kmh", "wind_gust_kmh",
    "slope_deg", "south_facing_slope", "elevation_m",
    "ffmc", "dmc", "dc", "isi",
    "days_since_rain",
    "human_activity_idx", "historical_fire_freq"
]


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y_class = df["wildfire_risk_level"]
    y_reg = df["wildfire_risk_score"]
    y_bin = df["fire_occurred"]

    le = LabelEncoder()
    y_class_enc = le.fit_transform(y_class)
    n_classes = len(le.classes_)
    print(f"Classes: {le.classes_} ({n_classes} total)")

    X_train, X_test, yc_train, yc_test, yr_train, yr_test, yb_train, yb_test = train_test_split(
        X, y_class_enc, y_reg, y_bin, test_size=0.2, random_state=42, stratify=y_class_enc
    )

    # Risk level classifier
    if n_classes == 2:
        clf_objective = "binary:logistic"
        clf_params = {"eval_metric": "logloss"}
    else:
        clf_objective = "multi:softprob"
        clf_params = {"num_class": n_classes, "eval_metric": "mlogloss"}

    clf = xgb.XGBClassifier(
        n_estimators=250, max_depth=6, learning_rate=0.07,
        subsample=0.9, colsample_bytree=0.85,
        objective=clf_objective, random_state=42,
        **clf_params
    )
    clf.fit(X_train, yc_train)
    yc_pred = clf.predict(X_test)
    print("\n=== Risk Level Classifier ===")
    present_labels = sorted(set(yc_test.tolist()) | set(yc_pred.tolist()))
    print(classification_report(
        yc_test, yc_pred,
        labels=present_labels,
        target_names=[le.classes_[i] for i in present_labels]
    ))

    # Risk score regressor
    reg = xgb.XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.06,
        subsample=0.9, colsample_bytree=0.85, random_state=42
    )
    reg.fit(X_train, yr_train)
    yr_pred = reg.predict(X_test)
    mae = mean_absolute_error(yr_test, yr_pred)
    r2 = r2_score(yr_test, yr_pred)
    print(f"\n=== Risk Score Regressor ===\nMAE: {mae:.4f}  |  R2: {r2:.4f}")

    # Fire occurrence binary classifier
    pos_weight = (yb_train == 0).sum() / max((yb_train == 1).sum(), 1)
    bin_clf = xgb.XGBClassifier(
        n_estimators=250, max_depth=6, learning_rate=0.07,
        subsample=0.9, colsample_bytree=0.85,
        scale_pos_weight=pos_weight,
        objective="binary:logistic", eval_metric="auc", random_state=42
    )
    bin_clf.fit(X_train, yb_train)
    yb_proba = bin_clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(yb_test, yb_proba)
    print(f"\n=== Fire Occurrence Classifier ===\nROC-AUC: {auc:.4f}")

    # Feature importances
    importance = dict(zip(FEATURES, clf.feature_importances_.round(4).tolist()))
    importance = dict(sorted(importance.items(), key=lambda x: -x[1]))
    print("\nFeature importances:")
    for k, v in importance.items():
        print(f"  {k}: {v}")

    joblib.dump(clf, MODEL_DIR / "wildfire_classifier.joblib")
    joblib.dump(reg, MODEL_DIR / "wildfire_regressor.joblib")
    joblib.dump(bin_clf, MODEL_DIR / "wildfire_binary_classifier.joblib")
    joblib.dump(le, MODEL_DIR / "wildfire_label_encoder.joblib")
    joblib.dump(FEATURES, MODEL_DIR / "wildfire_features.joblib")
    joblib.dump(importance, MODEL_DIR / "wildfire_feature_importance.joblib")
    print(f"\nModels saved to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
