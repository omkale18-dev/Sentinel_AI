# 🌊 Flood Early Warning System

**ML-powered upstream→downstream flood prediction for Indian district administrations**

Real-time flood forecasting for Assam and Bihar using GloFAS satellite discharge data, ERA5 weather, and XGBoost models that predict downstream flooding from upstream river conditions — providing 24-48 hours of actionable warning time.

---

## What This System Actually Does

Rivers flood downstream. Water that falls as rain in Arunachal Pradesh takes ~48 hours to travel through the Brahmaputra and reach central Assam. Water entering the Kosi from Nepal takes ~24 hours to reach Bihar.

This system watches **upstream gauge stations** and predicts what will happen **downstream** — before it happens:

1. **Reads upstream discharge** from satellite-calibrated river models (GloFAS/ECMWF via Open-Meteo)
2. **Combines with weather data** — rainfall, soil moisture, temperature — to predict how much water is entering the river system
3. **Predicts downstream discharge** using XGBoost trained on 23 years of real historical data (2000-2023)
4. **Translates predictions into consequences** — which villages flood, which roads close, who evacuates first

### What Makes This Different From CWC

CWC (Central Water Commission) monitors rivers. They know when water is high. But they don't tell you:
- Which specific villages will be underwater
- Which roads to close and when
- Who to evacuate first, in what order
- How confident the prediction is

This system provides that **consequence intelligence layer** on top of real river data.

---

## Rivers Monitored

| River | States | Upstream Station | Travel Time | Downstream Station |
|-------|--------|-----------------|-------------|-------------------|
| **Brahmaputra** | Arunachal Pradesh → Assam | Pasighat, Dibrugarh, Tezpur | 18-48 hours | Guwahati, Dhubri |
| **Barak** | Manipur → Assam | Jiribam | 24 hours | Silchar, Badarpurghat |
| **Kosi** | Nepal → Bihar | Birpur, Baltara | 12-24 hours | Kursela |
| **Gandak** | Nepal → Bihar | Valmikinagar | 36 hours | Hajipur |
| **Bagmati** | Nepal → Bihar | Runisaidpur | 18 hours | Hayaghat |
| **Mahananda** | Bihar | Jhava | 16 hours | Mirganj |

**65 districts** monitored across Assam (27) and Bihar (38).

---

## Architecture

```
GloFAS Historical ──┐                    ┌── Flood Predictor ──── Alert System
(Copernicus CDS)     ├── Training Pairs ──┤   (XGBoost)           GREEN/YELLOW/
ERA5 Archive ────────┘   with lag          └── Confidence          ORANGE/RED
(Open-Meteo)                                   Intervals

Open-Meteo Live ─────┐                    ┌── Consequence Engine
(primary feed)        ├── Live Inference ──┤   Villages / Roads
CWC Scraper ──────────┘   every 3 hours    └── Evacuation Priority
(secondary feed)
```

### Model Formulation

**Correct:** `upstream_discharge(t) + weather(t-7..t) → downstream_discharge(t + travel_lag)`

The model predicts what the river will do downstream based on what's happening upstream right now. The travel time lag (18-48 hours depending on river) is the warning window.

**Training data:** 23 years of real GloFAS reanalysis discharge (2000-2023) + ERA5 rainfall/soil moisture. Not synthetic data.

**Model:** XGBoost gradient boosting — physically interpretable, easy to explain to officials, validated against a persistence baseline ("tomorrow = today") and real flood events (2020 Assam, 2021 Bihar).

---

## Quick Start

### Prerequisites

- Python 3.10+
- Free Copernicus CDS account ([register here](https://cds.climate.copernicus.eu))

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Copernicus API Key

After registering at Copernicus CDS, create `~/.cdsapirc`:

```
url: https://cds.climate.copernicus.eu/api
key: YOUR-API-KEY-HERE
```

### 3. Download Historical Data

```bash
python run.py --download-data
```

This downloads:
- GloFAS discharge data for all gauge stations (2000-2023)
- ERA5 rainfall, soil moisture, temperature for matching locations
- Builds upstream→downstream training pairs with correct time lags

**Time estimate:** 2-4 hours (depending on CDS queue and network speed)

### 4. Train Models

```bash
python run.py --train
```

Trains XGBoost regressor + classifier, validates against persistence baseline and real flood events. Takes ~5-10 minutes.

### 5. Build Village & Road Caches

```bash
python consequence/village_loader.py --build-cache
python consequence/road_fetcher.py --build-cache
```

### 6. Start the System

```bash
python run.py
```

Opens API at `http://localhost:8001/docs` with:
- Live flood predictions for all 6 rivers
- Alert generation (GREEN/YELLOW/ORANGE/RED)
- Village/road consequence reports
- Data source health monitoring

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | System info |
| GET | `/health` | Health check with data freshness |
| GET | `/rivers` | All 6 river systems |
| GET | `/rivers/{name}` | River detail with stations |
| POST | `/predict/river/{name}` | Predict from posted upstream data |
| GET | `/predict/district/{name}` | Live prediction for a district |
| GET | `/predict/live` | All rivers, live data |
| GET | `/alerts/active` | Current non-GREEN alerts |
| GET | `/alerts/generate` | Force fresh predictions |
| GET | `/districts` | All 65 districts |
| GET | `/consequence/{district}` | Village/road impact report |
| GET | `/ingestion/health` | Data source quality |
| GET | `/model/info` | Model performance metrics |
| GET | `/model/validation` | Flood event validation results |

---

## Alert Stages

| Stage | Probability | Action |
|-------|------------|--------|
| 🟢 **GREEN** | < 30% | Routine monitoring |
| 🟡 **YELLOW** | 30-60% | Monitor every 6 hours, confirm NDRF availability |
| 🟠 **ORANGE** | 60-80% | Pre-position boats, voluntary evacuation, open shelters |
| 🔴 **RED** | > 80% | Mandatory evacuation, deploy all NDRF/SDRF |

All alerts include a **confidence level** — officials see when the model is confident vs uncertain.

---

## Data Sources

| Source | Type | Auth Required | Used For |
|--------|------|--------------|----------|
| GloFAS (Copernicus) | Historical discharge | Free account | Training (2000-2023) |
| ERA5 (Open-Meteo) | Historical weather | None | Training features |
| Open-Meteo Flood API | Live discharge | None | Real-time inference |
| Open-Meteo Weather | Live weather | None | Real-time features |
| CWC Bulletin | Live gauge readings | None (public) | Cross-validation |

---

## Project Structure

```
flood-system/
├── config/
│   ├── river_systems.py      # 6 rivers, 15 gauge stations, danger levels
│   └── settings.py           # All configurable parameters
├── data/
│   ├── download_glofas.py    # GloFAS historical download
│   ├── download_era5_rainfall.py  # ERA5 weather download
│   ├── build_training_pairs.py    # Upstream→downstream pair construction
│   ├── raw/                  # Downloaded data files
│   ├── training/             # Processed training pairs
│   └── boundaries/           # Census 2011 district shapefiles
├── ml/
│   ├── train_xgboost.py      # XGBoost training + validation
│   ├── flood_predictor.py    # Inference engine
│   └── models/               # Trained model files
├── ingestion/
│   ├── flood_open_meteo_client.py  # Primary live data source
│   ├── cwc_scraper.py        # Secondary CWC data source
│   └── ingestion_monitor.py  # Data quality monitoring
├── consequence/
│   ├── consequence_engine.py  # Village/road impact intelligence
│   ├── village_loader.py     # GeoNames village cache
│   └── road_fetcher.py       # OSM road cache
├── api/
│   └── main.py               # FastAPI server (16 endpoints)
├── run.py                    # Single entry point
├── requirements.txt
└── README.md
```

---

## Validation

The system is validated against real flood events:

- **2020 Assam Floods** (May-July): Brahmaputra crossed danger level at Guwahati multiple times
- **2021 Bihar Floods** (Aug-Sep): Kosi and Gandak rivers flooded multiple districts

For each event, we verify the model would have flagged elevated risk with the correct lead time (24-48 hours before the actual flood).

Run `python run.py --validate` to see detailed validation results.

---

## Honest Limitations

1. **GloFAS is a model, not a physical sensor.** Discharge values come from satellite-calibrated hydrological models, not actual gauges in the river. They are accurate enough for flood forecasting but not perfect.

2. **Inundation radius is approximate.** Real inundation mapping requires high-resolution digital elevation models (DEM). Our consequence engine uses a distance-based heuristic.

3. **The system does not replace CWC.** It complements CWC by adding consequence intelligence that CWC doesn't provide. For official river level readings, CWC remains the authority.

4. **Model needs periodic retraining.** River morphology, dams, and land use change over time. Plan for annual retraining with new data.

---

## License

This project is for educational and disaster management purposes.
