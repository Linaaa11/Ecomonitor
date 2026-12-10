from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "ecomonitor_demo.sqlite"
RESOURCES = {
    "Электроэнергия": ("electricity", "кВт·ч"),
    "Вода": ("water", "м³"),
}

SEASONAL_PERIOD_H = 24
SIGMA_WINDOW_H = 48
MIN_WARMUP_H = SEASONAL_PERIOD_H + SIGMA_WINDOW_H
TEST_FRACTION = 0.7
MIN_ROWS = 240
DEFAULT_SENSITIVITY = 3.0