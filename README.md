# Wildfire Early Warning System

An ML-powered wildfire risk prediction system for India. Uses real satellite data (Sentinel-2 NDVI from Google Earth Engine), real weather data (ERA5 reanalysis + Open-Meteo live), and NASA FIRMS fire hotspot detection to predict wildfire risk across 275 Indian districts.

---

## How It Works

1. **Satellites watch forests daily** — Sentinel-2 measures vegetation dryness (NDVI), NASA FIRMS detects active fire hotspots
2. **Weather data flows in** — temperature, humidity, wind speed, rainfall from Open-Meteo (ERA5 reanalysis for training, live forecasts for predictions)
3. **XGBoost model predicts risk** — trained on 1800 real data points across 30 fire-prone districts, outputs a 0–100% risk score
4. **Warning system triggers alerts** — Green (safe), Yellow (watch), Orange (high danger), Red (fire confirmed)

---

## Project Structure

```
wildfire-system/
├── api/
│   └── main.py                  # FastAPI backend — all endpoints
├── ingestion/
│   ├── gee_ndvi.py              # Google Earth Engine NDVI client
│   ├── nasa_firms.py            # NASA FIRMS fire hotspot client
│   └── weather.py               # Open-Meteo weather client
├── ml/
│   ├── build_training_data.py   # Builds training dataset from ERA5 + GEE NDVI
│   ├── fetch_ndvi.py            # Fetches NDVI cache from GEE
│   ├── train_model.py           # Trains 3 XGBoost models
│   └── models/                  # Saved .joblib model files
├── geospatial/
│   ├── district_boundaries.py   # District polygon boundaries
│   ├── dem_processor.py         # Slope/elevation per grid cell
│   ├── grid_generator.py        # H3 hexagonal grid tessellation
│   ├── grid_sensor_assignment.py # Sensor values per grid cell
│   ├── grid_risk_calculator.py  # Batch risk prediction across grid
│   ├── national_district_loader.py # 275-district national loader
│   ├── forest_cover_data.py     # State-level forest cover data
│   └── state_climate_fallback.py # Fallback climate values by state
├── consequence/
│   ├── consequence_report.py    # Full threat assessment report
│   ├── threat_zone_calculator.py # Wind-driven threat cone projection
│   ├── village_loader.py        # Settlement data per district
│   └── road_fetcher.py          # Road network data
├── data/
│   ├── wildfire_data.csv        # Training dataset (1800 rows)
│   ├── ndvi_cache.json          # Cached GEE NDVI values (312 entries)
│   ├── wildfire_regions.json    # District metadata
│   ├── era5_cache/              # Downloaded ERA5 weather files
│   └── boundaries/              # District boundary data
├── requirements.txt
└── README.md
```

---

## Model Performance

Trained on 1800 real data points (30 districts × 2 seasons × 30 samples each).

| Model | Metric | Score |
|---|---|---|
| Risk Level Classifier | Accuracy | **91%** |
| Risk Score Regressor | R² | **0.90** |
| Risk Score Regressor | MAE | **0.026** |
| Fire Occurrence Classifier | ROC-AUC | **0.9998** |

### Top Feature Importances

| Rank | Feature | Weight |
|---|---|---|
| 1 | Humidity | 27.4% |
| 2 | Fine Fuel Moisture (FFMC) | 14.7% |
| 3 | NDVI (vegetation dryness) | 10.6% |
| 4 | Initial Spread Index | 7.6% |
| 5 | Temperature | 7.3% |
| 6 | NDVI 14-day trend | 5.0% |

---

## Setup & Run

### Prerequisites

- Python 3.10+
- Google Earth Engine access (for NDVI)
- NASA FIRMS API key (for fire hotspots)

### Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # Linux/Mac

pip install -r requirements.txt
```

### Running the API

```bash
python -m uvicorn api.main:app --port 8000
```

Visit `http://localhost:8000/docs` for Swagger API docs.

### Retraining the Model (optional)

Models are already trained and saved in `ml/models/`. To retrain:

```bash
# 1. Fetch NDVI data from Google Earth Engine
python ml/fetch_ndvi.py

# 2. Build training data from ERA5 weather + NDVI
python ml/build_training_data.py

# 3. Train the models
python ml/train_model.py
```

### Environment Variables

| Variable | Required For | How To Get |
|---|---|---|
| `FIRMS_MAP_KEY` | NASA FIRMS hotspots | Free at https://firms.modaps.eosdis.nasa.gov/api/area/ |
| GEE credentials | NDVI satellite data | Run `python ingestion/gee_ndvi.py --auth` once |

---

## API Endpoints

### Predictions

| Endpoint | Method | Description |
|---|---|---|
| `/predict/district/{name}` | GET | Live risk prediction for a district |
| `/predict/wildfire` | POST | Predict risk from raw sensor inputs |
| `/predict/active-fire` | POST | Fire spread estimate for a hotspot |

### Grid & Maps

| Endpoint | Method | Description |
|---|---|---|
| `/districts` | GET | All 6 pilot districts with metadata |
| `/districts/{name}/grid` | GET | H3 hexagon risk grid for a district |
| `/national/districts` | GET | All 275 monitored districts (`?state=` filter) |
| `/national/districts/{name}/grid` | GET | H3 grid for any national district |

### Live Data Status

| Endpoint | Method | Description |
|---|---|---|
| `/ingestion/firms-status` | GET | NASA FIRMS connection status |
| `/ingestion/gee-status` | GET | Google Earth Engine status |
| `/ingestion/openmeteo-status` | GET | Open-Meteo weather status |
| `/ingestion/firms/all` | GET | Fetch live hotspots (all districts) |

### Consequence Reports

| Endpoint | Method | Description |
|---|---|---|
| `/consequence/report` | POST | Threat assessment — villages, roads, resources |
| `/consequence/district-summary/{name}` | GET | Auto-generated worst-case report |

### Analytics

| Endpoint | Method | Description |
|---|---|---|
| `/analytics/feature-importance` | GET | What's driving the risk predictions |
| `/analytics/model-info` | GET | Model metadata and training details |

---

## Data Sources

| Data | Source | Type |
|---|---|---|
| NDVI (vegetation) | Google Earth Engine — Sentinel-2 | Real satellite imagery |
| Weather (training) | Copernicus ERA5 reanalysis | Real historical weather |
| Weather (live) | Open-Meteo API | Real-time forecasts |
| Fire hotspots | NASA FIRMS — VIIRS | Real-time detections |
| District boundaries | Census 2011 | Official boundaries |
| Terrain | SRTM-derived elevation bands | Per-district |

---

## Coverage

- **30 fire-prone districts** used for model training
- **275 districts** monitored nationally (forest-cover filtered from 641 total)
- **19 states** covered across India
- **H3 resolution 7** grid (~5 km hexagons)

---

## Tech Stack

- **ML**: XGBoost, scikit-learn, pandas, numpy
- **API**: FastAPI, uvicorn
- **Satellite**: Google Earth Engine (earthengine-api)
- **Weather**: Open-Meteo, ERA5 via CDS API
- **Geospatial**: H3, xarray, netCDF4
