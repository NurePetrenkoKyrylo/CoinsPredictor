from dataclasses import dataclass
from typing import Any, Dict, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


@dataclass
class TrainConfig:
    test_size: float = 0.2
    shuffle: bool = True
    random_state: int = 42


def get_feature_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    y = df["target_close"]
    X = df.drop(columns=["target_close"])
    return X, y


def train_random_forest(
    df: pd.DataFrame,
    model_params: Dict[str, Any],
    train_cfg: TrainConfig,
):
    X, y = get_feature_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=train_cfg.test_size,
        shuffle=train_cfg.shuffle,
        random_state=train_cfg.random_state,
    )

    model = RandomForestRegressor(**model_params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    import numpy as np
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    metrics = {
        "rmse": rmse,
        "r2": r2_score(y_test, y_pred),
    }

    return model, metrics, (X_test, y_test, y_pred)
