"""Feature engineering + preprocessing.

Everything lives INSIDE the sklearn Pipeline, so the saved model accepts RAW
booking columns. Streamlit/API code never has to repeat preprocessing.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, ENGINEERED_NUMERIC, NUMERIC_FEATURES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]
    return df


def build_preprocessor(scaler: str = "standard") -> Pipeline:
    scaler_obj = StandardScaler() if scaler == "standard" else MinMaxScaler()
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scaler_obj)])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # min_frequency groups rare countries into one bucket; unseen values never crash
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=100, sparse_output=False)),
    ])
    column_tf = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES + ENGINEERED_NUMERIC),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("columns", column_tf),
    ])
