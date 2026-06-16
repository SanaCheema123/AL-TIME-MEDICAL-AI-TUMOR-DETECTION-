import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from config.config import MODEL_PATH, CLASS_NAMES_PATH, IMG_SIZE
from src.clinical_info import get_clinical_interpretation, display_label

def predict_tumor(image_input):
    model = load_model(MODEL_PATH)

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input).convert("RGB")
    else:
        img = Image.open(image_input).convert("RGB")

    img = img.resize(IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prob = float(model.predict(img_array)[0][0])

    # class index 1 is probability of class_names[1]
    pred_idx = 1 if prob >= 0.5 else 0
    raw_class = class_names[pred_idx]
    confidence = prob * 100 if pred_idx == 1 else (1 - prob) * 100

    label = display_label(raw_class)
    clinical = get_clinical_interpretation(raw_class, confidence)

    return {
        "raw_class": raw_class,
        "prediction": label,
        "confidence": confidence,
        "risk_level": clinical["risk_level"],
        "message": clinical["message"],
        "recommendation": clinical["recommendation"]
    }

if __name__ == "__main__":
    sample_path = input("Enter MRI image path: ")
    result = predict_tumor(sample_path)
    print(result)
