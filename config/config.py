from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"

IMG_SIZE = (150, 150)
BATCH_SIZE = 16
EPOCHS = 12
VALIDATION_SPLIT = 0.2
SEED = 42

MODEL_PATH = MODEL_DIR / "tumor_detection_model.h5"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
HISTORY_PATH = REPORTS_DIR / "prediction_history.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
