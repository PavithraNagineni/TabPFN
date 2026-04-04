# TabPFN AutoML System

Automatic ML for tabular tasks using TabPFN (Prior-data Fitted Networks) with SHAP interpretability and a FastAPI REST interface.

## Architecture
```
CSV Upload → TabularPreprocessor → AutoMLEngine (TabPFN / GBM fallback)
                                          ↓
                               SHAP Explainer + FastAPI
                                          ↓
                              /train  /predict  /explain
```

## Project Structure
```
tabpfn_automl/
├── automl.py         # AutoMLEngine: TabPFN + fallback + SHAP
├── preprocessing.py  # TabularPreprocessor: auto type detection + encoding
├── main.py           # FastAPI service
├── Dockerfile
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
uvicorn main:app --port 8001
```

## API Usage

### Train (upload CSV)
```bash
curl -X POST http://localhost:8001/train \
  -F "file=@your_dataset.csv" \
  -F 'config={"target_column":"Churn","task":"classification","n_ensemble_configs":32}'
```

### Predict
```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"data": [{"feature1": 0.5, "feature2": "Yes", "feature3": 12}]}'
```

### Explain (SHAP feature importance)
```bash
curl -X POST http://localhost:8001/explain \
  -H "Content-Type: application/json" \
  -d '{"data": [{"feature1": 0.5, "feature2": "Yes", "feature3": 12}]}'
```

### Response example
```json
{
  "feature_importance": {
    "tenure": 0.312,
    "MonthlyCharges": 0.241,
    "Contract": 0.187
  },
  "top_5_features": ["tenure", "MonthlyCharges", "Contract", "TechSupport", "InternetService"]
}
```

## Notes
- TabPFN works best on datasets < 3000 rows and < 100 features
- Larger datasets automatically fall back to GradientBoostingClassifier
- SHAP KernelExplainer is used for TabPFN (model-agnostic)
- SHAP TreeExplainer is used for GBM fallback (fast)
