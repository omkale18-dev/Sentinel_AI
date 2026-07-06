"""
Central Settings — Paths, Thresholds, Scheduling
Loads from environment variables with sensible defaults.
"""

import os
from pathlib import Path

          
PROJECT_NAME = "Flood Early Warning System"
PROJECT_VERSION = "2.0.0"

       
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
TRAINING_DIR = DATA_DIR / "training"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"
BOUNDARY_DIR = DATA_DIR / "boundaries"
VILLAGE_CACHE_DIR = DATA_DIR / "village_cache"
ROAD_CACHE_DIR = DATA_DIR / "road_cache"
LOG_DIR = PROJECT_ROOT / "logs"

for d in [RAW_DATA_DIR, TRAINING_DIR, MODEL_DIR, BOUNDARY_DIR,
          VILLAGE_CACHE_DIR, ROAD_CACHE_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

                     
GLOFAS_START_YEAR = int(os.getenv("GLOFAS_START_YEAR", "2000"))
GLOFAS_END_YEAR = int(os.getenv("GLOFAS_END_YEAR", "2023"))
ERA5_START_DATE = f"{GLOFAS_START_YEAR}-01-01"
ERA5_END_DATE = f"{GLOFAS_END_YEAR}-12-31"

CDS_API_URL = os.getenv("CDS_API_URL", "https://ewds.climate.copernicus.eu/api")
CDS_API_KEY = os.getenv("CDS_API_KEY", "")

                
SEQUENCE_LENGTH = 30
TRAIN_TEST_SPLIT = 0.85
VALIDATION_SPLIT = 0.15

                         
XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "random_state": 42,
}

XGBOOST_CLASSIFIER_PARAMS = {
    **XGBOOST_PARAMS,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "scale_pos_weight": 5,
}

LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 512
LSTM_LEARNING_RATE = 0.001

# Alert Thresholds
ALERT_THRESHOLDS = {
    "GREEN": 0.0,
    "YELLOW": 0.30,
    "ORANGE": 0.60,
    "RED": 0.80,
}

MIN_CONFIDENCE_FOR_ALERT = 0.5
DEGRADED_CONFIDENCE_THRESHOLD = 0.3

                    
OPEN_METEO_FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
OPEN_METEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

CWC_BULLETIN_URL = "https://ffs.india.gov.in"
CWC_SCRAPE_INTERVAL_MONSOON_HOURS = 3
CWC_SCRAPE_INTERVAL_OFFSEASON_HOURS = 12

MAX_DATA_AGE_HOURS = 6
DISCREPANCY_THRESHOLD_PCT = 20

HTTP_TIMEOUT_SECONDS = 30
HTTP_MAX_RETRIES = 3
HTTP_RETRY_BACKOFF = 2.0

              
API_HOST = os.getenv("FLOOD_API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("FLOOD_API_PORT", "8001"))
API_RELOAD = os.getenv("FLOOD_API_RELOAD", "true").lower() == "true"
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")

                         
GEONAMES_COUNTRY_URL = "https://download.geonames.org/export/dump/IN.zip"
GEONAMES_FILE = DATA_DIR / "IN.txt"
OVERPASS_API_URL = "https://overpass-api.de/api/interpreter"

INUNDATION_KM_PER_DISCHARGE_RATIO = 2.0
MAX_INUNDATION_RADIUS_KM = 25.0
MIN_INUNDATION_RADIUS_KM = 1.0

         
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
INGESTION_LOG_FILE = LOG_DIR / "ingestion.log"
API_LOG_FILE = LOG_DIR / "api.log"
TRAINING_LOG_FILE = LOG_DIR / "training.log"