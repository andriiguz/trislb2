from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def handle_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    target_col: str = "target",
) -> pd.DataFrame:
    if numeric_strategy not in {"median", "mean"}:
        raise ValueError("numeric_strategy must be 'median' or 'mean'.")

    result = df.copy()
    numeric_cols = [
        col
        for col in result.select_dtypes(include=[np.number]).columns
        if col != target_col
    ]
    categorical_cols = [
        col
        for col in result.select_dtypes(
            include=["object", "category", "string"]
        ).columns
        if col != target_col
    ]

    for col in numeric_cols:
        if result[col].isna().any():
            fill_value = (
                result[col].median()
                if numeric_strategy == "median"
                else result[col].mean()
            )
            result[col] = result[col].fillna(fill_value)

    for col in categorical_cols:
        if result[col].isna().any():
            mode_values = result[col].mode()
            if not mode_values.empty:
                result[col] = result[col].fillna(mode_values.iloc[0])

    return result


def encode_categorical(
    df: pd.DataFrame,
    target_col: str = "target",
) -> pd.DataFrame:
    categorical_cols = [
        col
        for col in df.select_dtypes(
            include=["object", "category", "string"]
        ).columns
        if col != target_col
    ]
    if not categorical_cols:
        return df.copy()

    return pd.get_dummies(
        df,
        columns=categorical_cols,
        drop_first=True,
        dtype=int,
    )


def split_and_scale(
    df: pd.DataFrame,
    target_col: str = "target",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
