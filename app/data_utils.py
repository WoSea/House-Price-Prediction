import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

DATA_PATH = "data/house_prices.csv"
PREPROCESSOR_PATH = "models/preprocessor.joblib"


def load_raw_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"File {DATA_PATH} not found. Please place house_prices.csv in the data/ directory."
        )
    df = pd.read_csv(DATA_PATH)
    if "price" not in df.columns:
        raise ValueError("CSV must have column 'price' to be the target.")
    return df


def build_preprocessor(df):
    X = df.drop("price", axis=1)
    y = df["price"]

    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = StandardScaler()
    cat_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", cat_transformer, cat_cols),
        ]
    )

    X_proc = preprocessor.fit_transform(X)

    os.makedirs("models", exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    return X_proc, y.values, preprocessor


def load_preprocessor():
    if not os.path.exists(PREPROCESSOR_PATH):
        df = load_raw_data()
        X_proc, y, pre = build_preprocessor(df)
        return X_proc, y, pre
    else:
        df = load_raw_data()
        X = df.drop("price", axis=1)
        y = df["price"].values
        pre = joblib.load(PREPROCESSOR_PATH)
        X_proc = pre.transform(X)
        return X_proc, y, pre


def train_test_split_processed(test_size=0.2, random_state=42):
    X, y, pre = load_preprocessor()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, pre
