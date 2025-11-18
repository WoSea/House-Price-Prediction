import os
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
import joblib

MODEL_PATH = "models/catboost_model.cbm"


def train_catboost(X_train, y_train, X_val, y_val):
    # MAE: Mean Absolute Error , MSE: Mean Squared Error
    model = CatBoostRegressor(
        iterations=1000,
        depth=8,
        learning_rate=0.05,
        loss_function="MAE",
        verbose=100,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    os.makedirs("models", exist_ok=True)
    model.save_model(MODEL_PATH)
    return model


def load_catboost_model():
    if not os.path.exists(MODEL_PATH):
        return None
    model = CatBoostRegressor()
    model.load_model(MODEL_PATH)
    return model


def eval_catboost(X_test, y_test):
    model = load_catboost_model()
    if model is None:
        raise RuntimeError("Model CatBoost is not trained.")
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    return float(mae)


def predict_catboost(X):
    model = load_catboost_model()
    if model is None:
        raise RuntimeError("Model CatBoost is not trained.")
    preds = model.predict(X)
    return preds.tolist()
