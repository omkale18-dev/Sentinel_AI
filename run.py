"""
Flood Early Warning System — Single Entry Point

Usage:
    python run.py                    # Start API server + ingestion scheduler
    python run.py --download-data    # One-time historical data download
    python run.py --train            # Train/retrain models on downloaded data
    python run.py --validate         # Validate model against known flood events
    python run.py --api-only         # Start API server without ingestion scheduler
    python run.py --status           # Print system status and exit
"""

import sys
import os
import argparse
import logging
import json
import threading
import time
from pathlib import Path
from datetime import datetime

                                
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings


def setup_logging(log_level: str = None) -> logging.Logger:
    """Configure logging for the application."""
    level = getattr(logging, (log_level or settings.LOG_LEVEL).upper(), logging.INFO)
    
                     
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_fmt)
    
                  
    file_handler = logging.FileHandler(settings.API_LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
    )
    file_handler.setFormatter(file_fmt)
    
                 
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    
    return logging.getLogger("flood_system")


def check_prerequisites(logger: logging.Logger) -> dict:
    """Check system prerequisites and return status report."""
    status = {
        "config_ok": True,
        "models_exist": False,
        "raw_data_exists": False,
        "training_data_exists": False,
        "village_cache_exists": False,
        "road_cache_exists": False,
        "issues": [],
    }
    
                              
    model_files = ["xgboost_regressor.json", "xgboost_classifier.json"]
    models_found = [f for f in model_files if (settings.MODEL_DIR / f).exists()]
    status["models_exist"] = len(models_found) == len(model_files)
    if not status["models_exist"]:
        missing = [f for f in model_files if f not in [Path(m).name for m in models_found]]
        status["issues"].append(
            f"Model files missing: {missing}. Run 'python run.py --train' after downloading data."
        )
    
                        
    glofas_dir = settings.RAW_DATA_DIR / "glofas"
    era5_dir = settings.RAW_DATA_DIR / "era5"
    status["raw_data_exists"] = glofas_dir.exists() and era5_dir.exists()
    if not status["raw_data_exists"]:
        status["issues"].append(
            "Raw data not downloaded. Run 'python run.py --download-data' first."
        )
    
                              
    training_file = settings.TRAINING_DIR / "training_pairs.parquet"
    status["training_data_exists"] = training_file.exists()
    
                  
    village_files = list(settings.VILLAGE_CACHE_DIR.glob("*.json"))
    road_files = list(settings.ROAD_CACHE_DIR.glob("*.json"))
    status["village_cache_exists"] = len(village_files) > 0
    status["road_cache_exists"] = len(road_files) > 0
    if not status["village_cache_exists"]:
        status["issues"].append(
            "Village cache empty. Run 'python consequence/village_loader.py --build-cache'"
        )
    if not status["road_cache_exists"]:
        status["issues"].append(
            "Road cache empty. Run 'python consequence/road_fetcher.py --build-cache'"
        )
    
    return status


def cmd_download_data(logger: logging.Logger, start_year: int = None, end_year: int = None):
    """Download GloFAS + ERA5 historical data."""
    logger.info("=" * 60)
    logger.info("STEP 1: Downloading GloFAS historical discharge data")
    logger.info("=" * 60)
    
                           
    cdsapirc = Path.home() / ".cdsapirc"
    if not settings.CDS_API_KEY and not cdsapirc.exists():
        logger.error(
            "Copernicus CDS API key not found!\n"
            "  1. Register at https://cds.climate.copernicus.eu\n"
            "  2. Go to your profile page to get your API key\n"
            "  3. Either:\n"
            "     a. Create ~/.cdsapirc with:\n"
            "        url: https://cds.climate.copernicus.eu/api\n"
            "        key: YOUR-API-KEY\n"
            "     b. Set environment variable: CDS_API_KEY=YOUR-API-KEY\n"
        )
        sys.exit(1)
    
                               
    args_list = []
    if start_year:
        args_list.extend(["--start-year", str(start_year)])
    if end_year:
        args_list.extend(["--end-year", str(end_year)])

    try:
        from data.download_glofas import main as download_glofas
        download_glofas(args_list)
    except Exception as e:
        logger.error(f"GloFAS download failed: {e}")
        logger.info("You can retry with: python data/download_glofas.py")
                                                                 
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: Downloading ERA5 rainfall/soil moisture/temperature")
    logger.info("=" * 60)
    
    try:
        from data.download_era5_rainfall import main as download_era5
        download_era5(args_list)
    except Exception as e:
        logger.error(f"ERA5 download failed: {e}")
        logger.info("You can retry with: python data/download_era5_rainfall.py")
        sys.exit(1)
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 3: Building upstream→downstream training pairs")
    logger.info("=" * 60)
    
    try:
        from data.build_training_pairs import main as build_pairs
        build_pairs()
    except Exception as e:
        logger.error(f"Training pair construction failed: {e}")
        sys.exit(1)
    
    logger.info("")
    logger.info("✓ Data pipeline complete. Run 'python run.py --train' to train models.")


def cmd_train(logger: logging.Logger):
    """Train XGBoost models on downloaded data."""
                         
    training_file = settings.TRAINING_DIR / "training_pairs.parquet"
    if not training_file.exists():
        logger.error(
            "Training data not found. Run 'python run.py --download-data' first."
        )
        sys.exit(1)
    
    logger.info("=" * 60)
    logger.info("Training XGBoost flood prediction models")
    logger.info("=" * 60)
    
    try:
        from ml.train_xgboost import main as train_models
        train_models()
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    logger.info("")
    logger.info("✓ Training complete. Run 'python run.py' to start the system.")


def cmd_validate(logger: logging.Logger):
    """Validate model against known flood events."""
    report_file = settings.MODEL_DIR / "training_report.json"
    if not report_file.exists():
        logger.error("No training report found. Run 'python run.py --train' first.")
        sys.exit(1)
    
    with open(report_file, "r") as f:
        report = json.load(f)
    
    logger.info("=" * 60)
    logger.info("Model Validation Report")
    logger.info("=" * 60)
    
                        
    if "regression" in report:
        reg = report["regression"]
        logger.info(f"\n--- Regression (downstream discharge prediction) ---")
        logger.info(f"  MAE:  {reg.get('mae', 'N/A'):.2f} m³/s")
        logger.info(f"  RMSE: {reg.get('rmse', 'N/A'):.2f} m³/s")
        logger.info(f"  R²:   {reg.get('r2', 'N/A'):.4f}")
    
    # Persistence baseline comparison
    if "persistence_baseline" in report:
        pb = report["persistence_baseline"]
        logger.info(f"\n--- Persistence Baseline (discharge tomorrow = today) ---")
        logger.info(f"  MAE:  {pb.get('mae', 'N/A'):.2f} m³/s")
        logger.info(f"  RMSE: {pb.get('rmse', 'N/A'):.2f} m³/s")
        logger.info(f"  → XGBoost {'BEATS' if reg.get('mae', 999) < pb.get('mae', 0) else 'LOSES TO'} persistence baseline")
    
                            
    if "classification" in report:
        clf = report["classification"]
        logger.info(f"\n--- Classification (flood yes/no) ---")
        logger.info(f"  AUC:       {clf.get('auc', 'N/A'):.4f}")
        logger.info(f"  Precision: {clf.get('precision', 'N/A'):.4f}")
        logger.info(f"  Recall:    {clf.get('recall', 'N/A'):.4f}")
        logger.info(f"  F1:        {clf.get('f1', 'N/A'):.4f}")
    
                        
    if "feature_importance" in report:
        logger.info(f"\n--- Top 5 Feature Importance (gain) ---")
        fi = sorted(report["feature_importance"].items(), key=lambda x: x[1], reverse=True)
        for feat, imp in fi[:5]:
            logger.info(f"  {feat}: {imp:.4f}")
    
                            
    if "flood_event_validation" in report:
        fev = report["flood_event_validation"]
        logger.info(f"\n--- Flood Event Validation ---")
        logger.info(f"  Events tested: {fev.get('total_events', 0)}")
        logger.info(f"  Hit rate:      {fev.get('hit_rate', 0):.1%}")
        logger.info(f"  Avg lead time: {fev.get('avg_lead_hours', 0):.1f} hours")


def cmd_status(logger: logging.Logger):
    """Print system status and exit."""
    status = check_prerequisites(logger)
    
    logger.info("=" * 60)
    logger.info("Flood Early Warning System — Status")
    logger.info("=" * 60)
    logger.info(f"  Models loaded:    {'✓' if status['models_exist'] else '✗'}")
    logger.info(f"  Raw data:         {'✓' if status['raw_data_exists'] else '✗'}")
    logger.info(f"  Training data:    {'✓' if status['training_data_exists'] else '✗'}")
    logger.info(f"  Village cache:    {'✓' if status['village_cache_exists'] else '✗'}")
    logger.info(f"  Road cache:       {'✓' if status['road_cache_exists'] else '✗'}")
    
    if status["issues"]:
        logger.info("")
        logger.info("Issues:")
        for issue in status["issues"]:
            logger.info(f"  ⚠ {issue}")
    else:
        logger.info("")
        logger.info("✓ All systems ready.")
    
                                
    from config.river_systems import RIVER_SYSTEMS
    logger.info("")
    logger.info(f"Rivers monitored: {len(RIVER_SYSTEMS)}")
    for name, river in RIVER_SYSTEMS.items():
        n_up = len(river.upstream_stations)
        n_down = len(river.downstream_stations)
        logger.info(
            f"  {name}: {n_up} upstream + {n_down} downstream stations, "
            f"{river.primary_travel_hours}h travel time"
        )


def start_ingestion_scheduler(logger: logging.Logger):
    """Start background ingestion scheduler."""
    def _run_scheduler():
        try:
            from ingestion.flood_open_meteo_client import FloodOpenMeteoClient
            from ingestion.ingestion_monitor import IngestionMonitor
            
            client = FloodOpenMeteoClient()
            monitor = IngestionMonitor()
            
            logger.info("Ingestion scheduler started (background thread)")
            
            while True:
                try:
                                                     
                    data = client.fetch_all_stations()
                    
                                                   
                    for station_name, station_data in data.items():
                        if station_data.get("status") == "ok":
                            discharge = station_data.get("discharge_m3s")
                            monitor.record_success("open_meteo", station_name, value=discharge)
                        else:
                            monitor.record_failure(
                                "open_meteo", station_name,
                                station_data.get("error", "unknown")
                            )
                    
                    # 2. Fetch CWC data and record
                    try:
                        from ingestion.cwc_scraper import CWCScraper
                        from config.river_systems import get_station_by_name, convert_level_to_discharge, get_all_stations
                        
                        cwc_scraper = CWCScraper()
                        cwc_data = cwc_scraper.fetch_bulletin()
                        if cwc_data:
                            matched = cwc_scraper.get_matched_stations()
                            for _, info in matched.items():
                                config_name = info.get("matched_to_config")
                                if config_name:
                                    station = get_station_by_name(config_name)
                                    if station:
                                        cwc_level = info.get("current_level_m")
                                        if cwc_level is not None:
                                            cwc_discharge = convert_level_to_discharge(station, cwc_level)
                                            monitor.record_success("cwc", config_name, value=cwc_discharge)
                                        else:
                                            monitor.record_failure("cwc", config_name, "CWC level is None")
                            logger.info(f"CWC scraper successfully processed {len(matched)} matched stations.")
                        else:
                            for station in get_all_stations():
                                monitor.record_failure("cwc", station.name, "Failed to fetch CWC bulletin")
                    except Exception as e:
                        logger.error(f"CWC scraping/monitoring failed: {e}")

                                     
                    health = monitor.get_health_status()
                    degraded = [
                        s for s, h in health.items()
                        if any(src.get("status") != "ok" for src in h.values())
                    ]
                    if degraded:
                        logger.warning(f"Degraded stations: {degraded}")
                    
                except Exception as e:
                    logger.error(f"Ingestion cycle failed: {e}")
                
                                                
                from ingestion.ingestion_monitor import is_monsoon_season
                interval_hours = (
                    settings.CWC_SCRAPE_INTERVAL_MONSOON_HOURS
                    if is_monsoon_season()
                    else settings.CWC_SCRAPE_INTERVAL_OFFSEASON_HOURS
                )
                time.sleep(interval_hours * 3600)
        except Exception as e:
            logger.error(f"Fatal error in background scheduler: {e}")
    
    thread = threading.Thread(target=_run_scheduler, daemon=True, name="ingestion")
    thread.start()
    return thread


def cmd_serve(logger: logging.Logger, api_only: bool = False):
    """Start the API server with optional ingestion scheduler."""
    status = check_prerequisites(logger)
    
                                               
    if status["issues"]:
        logger.warning("System starting with issues:")
        for issue in status["issues"]:
            logger.warning(f"  [!] {issue}")
        logger.warning("The API will start but some features may be unavailable.")
    
                                                 
    if not api_only:
        try:
            start_ingestion_scheduler(logger)
        except Exception as e:
            logger.warning(f"Ingestion scheduler failed to start: {e}")
            logger.warning("API will run without background data refresh.")
    
                      
    logger.info(f"Starting Flood Early Warning API on {settings.API_HOST}:{settings.API_PORT}")
    
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD,
        log_level=settings.LOG_LEVEL.lower(),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Flood Early Warning System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                    Start API + ingestion scheduler
  python run.py --download-data    Download GloFAS + ERA5 historical data
  python run.py --train            Train XGBoost models
  python run.py --validate         Show model validation results
  python run.py --status           Check system status
  python run.py --api-only         Start API without ingestion scheduler
        """,
    )
    
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--download-data", action="store_true", help="Download historical data")
    group.add_argument("--train", action="store_true", help="Train models on downloaded data")
    group.add_argument("--validate", action="store_true", help="Show model validation results")
    group.add_argument("--status", action="store_true", help="Print system status")
    group.add_argument("--api-only", action="store_true", help="Start API without ingestion")
    
    parser.add_argument("--log-level", default=None, help="Override log level")
    parser.add_argument("--start-year", type=int, default=None, help="Start year for data download")
    parser.add_argument("--end-year", type=int, default=None, help="End year for data download")
    
    args = parser.parse_args()
    
                                                                             
    sys.argv = [sys.argv[0]]
    
    logger = setup_logging(args.log_level)
    
    logger.info("Flood Early Warning System v2.0")
    logger.info(f"Project root: {PROJECT_ROOT}")
    logger.info(f"Time: {datetime.now().isoformat()}")
    
    if args.download_data:
        cmd_download_data(logger, args.start_year, args.end_year)
    elif args.train:
        cmd_train(logger)
    elif args.validate:
        cmd_validate(logger)
    elif args.status:
        cmd_status(logger)
    else:
        cmd_serve(logger, api_only=args.api_only)


if __name__ == "__main__":
    main()