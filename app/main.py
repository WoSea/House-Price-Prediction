from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np

from .data_utils import train_test_split_processed, load_preprocessor
from .models_catboost import train_catboost, eval_catboost, predict_catboost
from .models_xgboost import train_xgboost, eval_xgboost, predict_xgboost
from .models_ft_transformer import train_ft_transformer, eval_ft_transformer, predict_ft_transformer

app = FastAPI(title="House Price Prediction API",
              description="CatBoost + XGBoost + FT-Transformer",
              version="1.0.0")


class PredictRequest(BaseModel):
    features: dict   # {column_name: value}


class TrainResponse(BaseModel):
    model: str
    mae: float


class PredictResponse(BaseModel):
    model: str
    prediction: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/train/{model_name}", response_model=TrainResponse)
def train_model(model_name: str):
    model_name = model_name.lower()
    X_train, X_test, y_train, y_test, pre = train_test_split_processed()

    # split X_train to train/val
    n = X_train.shape[0]
    val_size = max(1, int(0.2 * n))
    X_val, y_val = X_train[:val_size], y_train[:val_size]
    X_tr, y_tr = X_train[val_size:], y_train[val_size:]

    if model_name == "catboost":
        model = train_catboost(X_tr, y_tr, X_val, y_val)
        mae = eval_catboost(X_test, y_test)
    elif model_name == "xgboost":
        model = train_xgboost(X_tr, y_tr, X_val, y_val)
        mae = eval_xgboost(X_test, y_test)
    elif model_name in ["ft", "ft_transformer", "ft-transformer"]:
        model = train_ft_transformer(X_tr, y_tr, X_val, y_val)
        mae = eval_ft_transformer(X_test, y_test)
    else:
        raise HTTPException(status_code=400, detail="model_name must be catboost, xgboost or ft_transformer")

    return TrainResponse(model=model_name, mae=mae)


@app.post("/predict/{model_name}", response_model=PredictResponse)
def predict(model_name: str, payload: PredictRequest):
    model_name = model_name.lower()
    # load preprocessor & schema
    _, _, pre = load_preprocessor()
    # build single-row DataFrame from dict
    import pandas as pd
    X_df = pd.DataFrame([payload.features])
    X_proc = pre.transform(X_df)

    if model_name == "catboost":
        preds = predict_catboost(X_proc)
    elif model_name == "xgboost":
        preds = predict_xgboost(X_proc)
    elif model_name in ["ft", "ft_transformer", "ft-transformer"]:
        preds = predict_ft_transformer(X_proc)
    else:
        raise HTTPException(status_code=400, detail="model_name must be catboost, xgboost or ft_transformer")

    return PredictResponse(model=model_name, prediction=float(preds[0]))
