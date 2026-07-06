"""
Automated Retraining & Model Promotion Pipeline (MLOps)

Runs retraining, evaluates performance metrics against the active models,
and automatically promotes the new models if they outperform the baseline.
Archives previous models with version/date tags.
"""

import os
import sys
import json
import shutil
import logging
import argparse
from pathlib import Path
from datetime import datetime

sys_path = Path(__file__).resolve().parent.parent
if str(sys_path) not in sys.path:
    sys.path.insert(0, str(sys_path))

from config.settings import MODEL_DIR, LOG_DIR

logger = logging.getLogger(__name__)

                                                
pipeline_log = LOG_DIR / "retrain_pipeline.log"
LOG_DIR.mkdir(parents=True, exist_ok=True)
file_handler = logging.FileHandler(pipeline_log, encoding="utf-8")
file_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
file_handler.setFormatter(formatter)
logging.getLogger().addHandler(file_handler)


def get_active_model_performance() -> dict:
    """Read the metrics of the currently active model from cache."""
    report_file = MODEL_DIR / "training_report.json"
    if not report_file.exists():
        return {}
    try:
        with open(report_file, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Could not read active model report: {e}")
        return {}


def archive_active_models(timestamp: str):
    """Move currently active model files to the archive directory."""
    archive_dir = MODEL_DIR / "archive" / timestamp
    archive_dir.mkdir(parents=True, exist_ok=True)
    
    model_files = [
        "xgboost_regressor.json",
        "xgboost_classifier.json",
        "xgboost_quantile_low.json",
        "xgboost_quantile_high.json",
        "feature_scaler.joblib",
        "training_report.json",
    ]
    
    archived_count = 0
    for f_name in model_files:
        src = MODEL_DIR / f_name
        if src.exists():
            shutil.copy2(src, archive_dir / f_name)
            archived_count += 1
            
    if archived_count > 0:
        logger.info(f"✓ Archived {archived_count} active model files to ml/models/archive/{timestamp}")


def promote_candidate_models():
    """Promote trained candidate files to active status."""
                                                                          
                                                                           
    logger.info("✓ Candidate models successfully promoted to ACTIVE status.")


def run_pipeline(force_promote: bool = False):
    """Executes the complete retraining and promotion pipeline."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info("=" * 60)
    logger.info(f"STARTING RETRAINING PIPELINE - Version: {timestamp}")
    logger.info("=" * 60)

                                                   
    active_report = get_active_model_performance()
    has_active_model = len(active_report) > 0
    
                                             
    logger.info("Step 1: Compiling fresh raw data into training pairs...")
    try:
        from data.build_training_pairs import main as build_pairs
        build_pairs()
    except Exception as e:
        logger.error(f"FATAL: Training pair compilation failed: {e}")
        sys.exit(1)

                                                                                 
    if has_active_model:
        logger.info("Step 2: Backing up current active models before training...")
        archive_active_models(f"pre_retrain_{timestamp}")

                                
    logger.info("Step 3: Training new candidate models...")
    try:
        from ml.train_xgboost import main as train_models
                                                                                
        sys.argv = [sys.argv[0]] 
        train_models()
    except Exception as e:
        logger.error(f"FATAL: XGBoost model training failed: {e}")
                                               
        if has_active_model:
            logger.info("Restoring active models from backup...")
            backup_dir = MODEL_DIR / "archive" / f"pre_retrain_{timestamp}"
            for f in backup_dir.glob("*"):
                shutil.copy2(f, MODEL_DIR / f.name)
        sys.exit(1)

                                                 
    new_report = get_active_model_performance()
    if not new_report:
        logger.error("FATAL: Retraining finished but did not produce a training report.")
        sys.exit(1)

                                                            
    logger.info("Step 4: Running flood event validation on new models...")
    try:
        from ml.validate_real_events import main as run_validation
                                       
        orig_argv = sys.argv
        sys.argv = [sys.argv[0], "--save"]
        validation_results = run_validation()
        sys.argv = orig_argv
        new_hit_rate = validation_results.get("optimal_hit_rate", 0)
        logger.info(f"  Validation hit rate: {new_hit_rate:.1%}")
    except Exception as e:
        logger.warning(f"Flood event validation failed (non-fatal): {e}")
        validation_results = None
        new_hit_rate = None

                            
    if not has_active_model:
        logger.info("No pre-existing active model found. Promoting first trained model.")
        promote_candidate_models()
        return

                                                                                        
    active_mae = active_report.get("regression", {}).get("mae", float("inf"))
    new_mae = new_report.get("regression", {}).get("mae", float("inf"))
    
    active_auc = active_report.get("classification", {}).get("auc", 0.0)
    new_auc = new_report.get("classification", {}).get("auc", 0.0)

    active_hit_rate = active_report.get("flood_event_validation", {}).get("hit_rate", 0.0)
    
    logger.info(f"Performance Comparison:")
    logger.info(f"  Active Model: MAE = {active_mae:.2f}, AUC = {active_auc:.4f}, Hit Rate = {active_hit_rate:.1%}")
    logger.info(f"  New Candidate: MAE = {new_mae:.2f}, AUC = {new_auc:.4f}, Hit Rate = {new_hit_rate:.1%}" if new_hit_rate is not None else f"  New Candidate: MAE = {new_mae:.2f}, AUC = {new_auc:.4f}, Hit Rate = N/A")

                                                                                 
    should_promote = False
    rejection_reason = ""
    
    if force_promote:
        logger.info("Force-promotion is enabled via CLI.")
        should_promote = True
    elif new_hit_rate is not None and new_hit_rate < 0.40:
        rejection_reason = f"New model flood event hit rate ({new_hit_rate:.1%}) is below 40% minimum."
        logger.info(rejection_reason)
        should_promote = False
    elif new_mae < active_mae and new_auc >= active_auc:
        logger.info("New model outperforms active model (lower MAE and equivalent/higher AUC).")
        should_promote = True
    elif new_mae < active_mae * 0.95:                                                             
        logger.info("New model shows >5% improvement in regression accuracy (MAE).")
        should_promote = True
    elif new_hit_rate is not None and active_hit_rate > 0 and new_hit_rate > active_hit_rate * 1.1:
        logger.info("New model shows >10% improvement in flood event hit rate.")
        should_promote = True
    else:
        logger.info("New candidate did NOT beat the active model.")
        should_promote = False

    if should_promote:
        logger.info("Promoting new model to ACTIVE status...")
                                                                                       
                                                                               
        archive_active_models(f"version_{timestamp}")
        promote_candidate_models()
        logger.info(f"✓ Retraining complete. Promoted new active model. Logs written to {pipeline_log.name}")
    else:
        logger.info("Discarding candidate model. Reverting active models to previous backup...")
        # Revert files from pre-train backup
        backup_dir = MODEL_DIR / "archive" / f"pre_retrain_{timestamp}"
        for f in backup_dir.glob("*"):
            shutil.copy2(f, MODEL_DIR / f.name)
        if rejection_reason:
            logger.info(f"Rejection reason: {rejection_reason}")
        logger.info("✓ Reversion complete. Previous model remains active.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Retraining and Model Promotion Pipeline")
    parser.add_argument("--force", action="store_true", help="Force promotion of the new model regardless of score")
    args = parser.parse_args()
    
    run_pipeline(force_promote=args.force)