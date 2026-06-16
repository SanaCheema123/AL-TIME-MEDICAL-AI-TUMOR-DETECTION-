from pathlib import Path
from datetime import datetime
import pandas as pd
from config.config import HISTORY_PATH

def save_prediction(patient_id, file_name, prediction_label, confidence, risk_level, recommendation):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Patient_ID": patient_id,
        "Image_File": file_name,
        "Prediction": prediction_label,
        "Confidence": round(float(confidence), 2),
        "Risk_Level": risk_level,
        "Recommendation": recommendation
    }

    if HISTORY_PATH.exists():
        old = pd.read_csv(HISTORY_PATH)
        df = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(HISTORY_PATH, index=False)
    return HISTORY_PATH
