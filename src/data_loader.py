from pathlib import Path
from typing import Union

import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_dataset(
    csv_path: Union[str, Path] = "data/dataset.csv",
) -> pd.DataFrame:
    path = Path(csv_path)
    if path.exists() and path.stat().st_size > 0:
        return pd.read_csv(path)

    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
