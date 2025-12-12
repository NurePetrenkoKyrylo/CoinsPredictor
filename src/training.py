import os
import yaml
import joblib
import pandas as pd

from .models import TrainConfig, train_random_forest

CONFIG_PATH = "config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    print(f"[training] Завантажено {len(df)} рядків з ознаками.")
    return df


def save_model(model, model_path: str) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"[training] Модель збережено в {model_path}")


def main():
    config = load_config()
    features_path = config["paths"]["features_data"]
    model_path = config["paths"]["model_file"]

    model_type = config["model"]["type"]
    model_params = config["model"]["params"]
    train_cfg = TrainConfig(**config["training"])

    df_features = load_features(features_path)

    if model_type == "random_forest":
        model, metrics, _ = train_random_forest(df_features, model_params, train_cfg)
    else:
        raise ValueError(f"Невідомий тип моделі: {model_type}")

    print("[training] Метрики моделі:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    save_model(model, model_path)


if __name__ == "__main__":
    main()
