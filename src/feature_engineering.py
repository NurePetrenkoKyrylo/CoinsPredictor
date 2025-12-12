import os
import pandas as pd
import numpy as np
import yaml

CONFIG_PATH = "config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_processed_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    print(f"[feature_engineering] Завантажено {len(df)} оброблених рядків.")
    return df


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    gain_rolling = pd.Series(gain, index=series.index).rolling(window=period).mean()
    loss_rolling = pd.Series(loss, index=series.index).rolling(window=period).mean()

    rs = gain_rolling / (loss_rolling + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def add_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    cfg_feat = config["features"]

    # Ціль: ціна через N днів
    horizon = cfg_feat["target_horizon_days"]
    df["target_close"] = df["close"].shift(-horizon)

    # MA
    for w in cfg_feat["ma_windows"]:
        df[f"ma_{w}"] = df["close"].rolling(window=w).mean()

    # Волатильність
    vol_win = cfg_feat["volatility_window"]
    df["volatility"] = df["close"].pct_change().rolling(window=vol_win).std()

    # RSI
    rsi_period = cfg_feat["rsi_period"]
    df["rsi"] = compute_rsi(df["close"], period=rsi_period)

    # Видаляємо рядки з NaN (через зсуви та rolling)
    df_features = df.dropna().copy()

    print(f"[feature_engineering] Після додавання ознак {len(df_features)} рядків.")
    return df_features


def save_features(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path)
    print(f"[feature_engineering] Ознаки збережено в {path}")


def main():
    config = load_config()
    processed_path = config["paths"]["processed_data"]
    features_path = config["paths"]["features_data"]

    df_processed = load_processed_data(processed_path)
    df_features = add_features(df_processed, config)
    save_features(df_features, features_path)


if __name__ == "__main__":
    main()
