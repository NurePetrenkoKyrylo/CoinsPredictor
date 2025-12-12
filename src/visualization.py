import yaml
import pandas as pd
import matplotlib.pyplot as plt
import joblib

CONFIG_PATH = "config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    return df


def load_model(model_path: str):
    return joblib.load(model_path)


def plot_actual_vs_pred(df_features: pd.DataFrame, model):
    """Візуалізація на тестовому відрізку (умовно: останні N днів)."""
    df_plot = df_features.copy()
    if "target_close" not in df_plot.columns:
        raise ValueError("Очікується стовпець 'target_close' у features")

    # Для простоти спрогнозуємо на всій вибірці
    X = df_plot.drop(columns=["target_close"])
    y_true = df_plot["target_close"]
    y_pred = model.predict(X)

    plt.figure(figsize=(10, 5))
    plt.plot(df_plot.index, y_true, label="Фактична ціна (target_close)")
    plt.plot(df_plot.index, y_pred, label="Прогноз моделі", linestyle="--")
    plt.title("Фактична vs Прогнозована ціна (демо)")
    plt.xlabel("Дата")
    plt.ylabel("Ціна")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    config = load_config()
    features_path = config["paths"]["features_data"]
    model_path = config["paths"]["model_file"]

    df_features = load_features(features_path)
    model = load_model(model_path)

    plot_actual_vs_pred(df_features, model)


if __name__ == "__main__":
    main()
