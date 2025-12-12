import yaml
import joblib
import pandas as pd

CONFIG_PATH = "config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    return df


def load_model(model_path: str):
    return joblib.load(model_path)


def make_prediction(df_features: pd.DataFrame, model):
    """Беремо останній доступний рядок з ознаками і прогнозуємо target_close."""
    last_row = df_features.iloc[[-1]].copy()

    if "target_close" in last_row.columns:
        last_row = last_row.drop(columns=["target_close"])

    pred = model.predict(last_row)[0]
    return pred


def main():
    config = load_config()
    features_path = config["paths"]["features_data"]
    model_path = config["paths"]["model_file"]

    df_features = load_features(features_path)
    model = load_model(model_path)

    prediction_value = make_prediction(df_features, model)

    last_date = df_features.index[-1]
    print(f"[prediction] Прогноз ціни на {last_date.date()}+1 день: {prediction_value:.2f} "
          f"{config['data']['vs_currency'].upper()}")


if __name__ == "__main__":
    main()
