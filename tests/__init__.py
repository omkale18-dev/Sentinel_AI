"""
Test suite for the Flood Early Warning System.

Tests cover:
- Data pipeline integrity (download, reshape, training pair construction)
- Model prediction correctness (XGBoost inference, alert classification)
- API endpoint responses
- Ingestion client connectivity
- Consequence engine calculations

Run all tests:
    python -m pytest tests/ -v

Run specific test file:
    python -m pytest tests/test_data_pipeline.py -v
    python -m pytest tests/test_api.py -v
"""