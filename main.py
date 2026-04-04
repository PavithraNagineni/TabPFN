"""
TabPFN AutoML - FastAPI REST API
Endpoints: train, predict, explain, model status
"""

import os
import io
import json
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import logging

from automl import AutoMLEngine
from preprocessing import TabularPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="TabPFN AutoML API",
    description="Automatic tabular ML with TabPFN + SHAP interpretability",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ─── Global State ─────────────────────────────────────────────────────────────
AUTOML: Optional[AutoMLEngine] = None
PREPROCESSOR: Optional[TabularPreprocessor] = None
MODEL_META: dict = {}
MODEL_DIR = os.getenv("MODEL_DIR", "artifacts")


def load_if_exists():
    global AUTOML, PREPROCESSOR
    model_path = os.path.join(MODEL_DIR, "automl_model.pkl")
    if os.path.exists(model_path):
        AUTOML = AutoMLEngine().load(MODEL_DIR)
        logger.info("Pre-trained model loaded")


@app.on_event("startup")
async def startup():
    load_if_exists()


# ─── Schemas ──────────────────────────────────────────────────────────────────
class TrainConfig(BaseModel):
    target_column: str
    task: str = "classification"
    n_ensemble_configs: int = 32
    cv_folds: int = 5


class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]


class TrainResponse(BaseModel):
    status: str
    model_type: str
    metrics: Dict[str, Any]
    cv_results: Dict[str, Any]
    feature_summary: Dict[str, Any]


class PredictResponse(BaseModel):
    predictions: List[Any]
    probabilities: Optional[List[List[float]]] = None
    count: int


class ExplainResponse(BaseModel):
    feature_importance: Dict[str, float]
    top_5_features: List[str]


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_trained": AUTOML is not None and AUTOML.is_fitted,
        "model_type": MODEL_META.get("model_type", "none"),
    }


@app.post("/train", response_model=TrainResponse)
async def train(config: TrainConfig, file: UploadFile = File(...)):
    """
    Upload a CSV file and train the AutoML model.
    The target column is specified in the config.
    """
    global AUTOML, PREPROCESSOR, MODEL_META

    contents = await file.read()
    df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    logger.info(f"Received dataset: {df.shape}")

    if config.target_column not in df.columns:
        raise HTTPException(400, f"Column '{config.target_column}' not found in CSV")

    # Preprocess
    PREPROCESSOR = TabularPreprocessor()
    X, y = PREPROCESSOR.fit_transform(df, config.target_column)
    feature_summary = PREPROCESSOR.summary()

    # Split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y if config.task == "classification" else None, random_state=42
    )

    # Train
    AUTOML = AutoMLEngine(task=config.task, n_ensemble_configs=config.n_ensemble_configs)
    AUTOML.fit(X_train, y_train)

    # Evaluate
    metrics = AUTOML.evaluate(X_test, y_test)
    if "classification_report" in metrics:
        metrics.pop("classification_report")  # too verbose for JSON

    # Cross validate
    cv_results = AUTOML.cross_validate(X, y, cv=config.cv_folds)

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    AUTOML.save(MODEL_DIR)

    MODEL_META = {"model_type": AUTOML.model_type, "task": config.task}

    return TrainResponse(
        status="trained",
        model_type=AUTOML.model_type,
        metrics=metrics,
        cv_results=cv_results,
        feature_summary=feature_summary,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if AUTOML is None or not AUTOML.is_fitted:
        raise HTTPException(503, "No model trained yet. POST /train first.")
    try:
        df = pd.DataFrame(request.data)
        df = PREPROCESSOR.transform(df)
        preds = AUTOML.predict(df).tolist()
        probas = None
        if hasattr(AUTOML.model, "predict_proba"):
            probas = AUTOML.predict_proba(df).tolist()
        return PredictResponse(predictions=preds, probabilities=probas, count=len(preds))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/explain", response_model=ExplainResponse)
async def explain(request: PredictRequest):
    if AUTOML is None or not AUTOML.is_fitted:
        raise HTTPException(503, "No model trained yet.")
    df = pd.DataFrame(request.data)
    df = PREPROCESSOR.transform(df)
    result = AUTOML.explain(df)
    if "error" in result:
        raise HTTPException(500, result["error"])
    return ExplainResponse(**result)


@app.get("/model/info")
async def model_info():
    if AUTOML is None:
        raise HTTPException(503, "No model trained")
    return {
        "model_type": AUTOML.model_type,
        "task": AUTOML.task,
        "n_features": len(AUTOML.feature_names),
        "features": AUTOML.feature_names,
        "is_fitted": AUTOML.is_fitted,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)
