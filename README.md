# AI-Based Tumor Detection from Medical Images
[screen-capture (8).webm](https://github.com/user-attachments/assets/b676e330-8d1e-4bc1-858e-c511f86b410d)

## Project Overview
This educational medical AI project detects tumor and no-tumor cases from MRI images using a simple CNN model and a professional Streamlit dashboard.

## Dataset
The project uses a small Brain MRI Tumor Detection dataset with two classes:

- yes: Tumor detected
- no: No tumor detected

Dataset is stored in:

```text
data/raw/
├── yes/
└── no/
```

## Main Features
- Medical image upload
- Tumor / No Tumor prediction
- Confidence score
- Risk level
- Clinical decision-support message
- Prediction history
- CSV report download
- Clean professional clinical dashboard

## Install
```bash
pip install -r requirements.txt
```

## Train Model
```bash
python src/train_model.py
```

## Test Prediction
```bash
python src/predict.py
```

## Run Dashboard
```bash
streamlit run app/app.py
```

## Workflow
MRI Dataset → Image Preprocessing → CNN Training → Model Evaluation → Dashboard Deployment → Image Upload → Tumor Detection → Clinical Recommendation → Report Generation

## Disclaimer
This project is for educational purposes only. It is not a medical diagnostic tool.
