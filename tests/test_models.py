from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

from src.data_loader import load_dataset
from src.models import train_logistic_regression, train_random_forest
from src.preprocessor import (
    encode_categorical,
    handle_missing_values,
    split_and_scale,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_dataset("data/dataset.csv")


@pytest.fixture(scope="module")
def prepared_data(
    raw_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, object]:
    df_clean = handle_missing_values(raw_df)
    df_encoded = encode_categorical(df_clean)
    return split_and_scale(df_encoded)


def test_data_dimensions(prepared_data) -> None:
    X_train, X_test, y_train, y_test, _ = prepared_data
    assert X_train.shape[1] == 30
    assert X_test.shape[1] == 30
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert int(X_train.isna().sum().sum()) == 0
    assert int(X_test.isna().sum().sum()) == 0


def test_models_training(prepared_data) -> None:
    X_train, X_test, y_train, _, _ = prepared_data
    rf_model = train_random_forest(X_train, y_train, n_estimators=50)
    lr_model = train_logistic_regression(X_train, y_train, C=0.1)
    assert hasattr(rf_model, "classes_")
    assert hasattr(lr_model, "classes_")
    assert len(rf_model.predict(X_test)) == len(X_test)
    assert len(lr_model.predict(X_test)) == len(X_test)


def test_accuracy_threshold(prepared_data) -> None:
    X_train, X_test, y_train, y_test, _ = prepared_data
    rf_model = train_random_forest(X_train, y_train, n_estimators=100)
    lr_model = train_logistic_regression(X_train, y_train, C=0.1)
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
    lr_acc = accuracy_score(y_test, lr_model.predict(X_test))
    assert rf_acc > 0.5
    assert lr_acc > 0.5


def test_imputation_handles_missing() -> None:
    sample_df = pd.DataFrame(
        {
            "num": [1.0, np.nan, 3.0, 10.0],
            "cat": ["a", None, "a", "b"],
            "target": [0, 1, 0, 1],
        }
    )
    cleaned = handle_missing_values(sample_df, numeric_strategy="median")
    assert int(cleaned["num"].isna().sum()) == 0
    assert int(cleaned["cat"].isna().sum()) == 0
    assert cleaned["num"].iloc[1] == 3.0
    assert cleaned["cat"].iloc[1] == "a"


def test_model_reproducibility(prepared_data) -> None:
    X_train, X_test, y_train, _, _ = prepared_data
    rf_1 = train_random_forest(
        X_train, y_train, n_estimators=100, random_state=42
    )
    rf_2 = train_random_forest(
        X_train, y_train, n_estimators=100, random_state=42
    )
    lr_1 = train_logistic_regression(
        X_train, y_train, C=0.1, random_state=42
    )
    lr_2 = train_logistic_regression(
        X_train, y_train, C=0.1, random_state=42
    )
    assert np.array_equal(rf_1.predict(X_test), rf_2.predict(X_test))
    assert np.array_equal(lr_1.predict(X_test), lr_2.predict(X_test))


def test_saved_model_loads_and_predicts(raw_df: pd.DataFrame) -> None:
    model_path = Path("models/model.pkl")
    assert model_path.exists()
    assert model_path.stat().st_size > 0
    pipeline = joblib.load(model_path)
    sample = raw_df.drop(columns=["target"]).iloc[[0]]
    prediction = pipeline.predict(sample)
    assert prediction.shape == (1,)
    assert int(prediction[0]) in {0, 1}
