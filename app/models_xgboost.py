import os
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
import joblib

MODEL_PATH = "models/xgboost_model.json"


def train_xgboost(X_train, y_train, X_val, y_val):
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "max_depth": 8,
        "eta": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
    }

    evals = [(dtrain, "train"), (dval, "val")]
    model = xgb.train(params, dtrain, num_boost_round=1000, evals=evals, early_stopping_rounds=50)

    os.makedirs("models", exist_ok=True)
    model.save_model(MODEL_PATH)
    return model


def load_xgboost_model():
    if not os.path.exists(MODEL_PATH):
        return None
    model = xgb.Booster()
    model.load_model(MODEL_PATH)
    return model


def eval_xgboost(X_test, y_test):
    model = load_xgboost_model()
    if model is None:
        raise RuntimeError("Model XGBoost is not trained.")
    dtest = xgb.DMatrix(X_test)
    preds = model.predict(dtest)
    mae = mean_absolute_error(y_test, preds)
    return float(mae)


def predict_xgboost(X):
    model = load_xgboost_model()
    if model is None:
        raise RuntimeError("Model XGBoost is not trained.")
    d = xgb.DMatrix(X)
    preds = model.predict(d)
    return preds.tolist()
