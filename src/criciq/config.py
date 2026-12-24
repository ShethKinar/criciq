"""Paths and the season split used everywhere, so no module can quietly peek at test data."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "criciq.duckdb"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
KNOWLEDGE_DIR = ROOT / "knowledge"
EVAL_DIR = ROOT / "eval"

DATA_URL = "https://cricsheet.org/downloads/ipl_json.zip"

# Time-based split. Choices are made on validation; test seasons are only scored at the end.
TRAIN_UNTIL = 2022
VALID_SEASONS = (2023, 2024)
TEST_SEASONS = (2025, 2026)

SEED = 7
