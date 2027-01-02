from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODERN_POINTS_TABLE = dict(enumerate([25, 18, 15, 12, 10, 8, 6, 4, 2, 1], start=1))
