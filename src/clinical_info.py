def get_clinical_interpretation(prediction, confidence):
    pred_lower = prediction.lower()

    if pred_lower == "yes":
        if confidence >= 85:
            risk = "High"
            message = "Tumor-like pattern detected with high confidence. Immediate specialist review is recommended."
            recommendation = "Consult a radiologist or neurologist for clinical confirmation."
        else:
            risk = "Medium"
            message = "Tumor-like pattern detected, but confidence is moderate. Further review is recommended."
            recommendation = "Repeat imaging review and consult a medical imaging specialist."
    else:
        if confidence >= 85:
            risk = "Low"
            message = "No tumor-like pattern detected with high confidence."
            recommendation = "Continue routine clinical monitoring if symptoms persist."
        else:
            risk = "Medium"
            message = "No tumor-like pattern detected, but confidence is moderate."
            recommendation = "Clinical review is recommended if symptoms or risk factors exist."

    return {
        "risk_level": risk,
        "message": message,
        "recommendation": recommendation
    }

def display_label(class_name):
    if class_name.lower() == "yes":
        return "Tumor Detected"
    return "No Tumor Detected"
