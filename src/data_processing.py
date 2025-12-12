import os
import pandas as pd
import yaml

CONFIG_PATH = "config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_raw_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    print(f"[data_processing] Завантажено {len(df)} сирих рядків.")
    return df


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """Базова обробка: ресемплінг до денних цін, заповнення пропусків."""
    # Ресемплінг до денних close цін
    df_daily = df.resample("1D").last()

    # Заповнюємо пропуски методом forward fill
    df_daily["close"] = df_daily["close"].ffill()

    # Додаємо нормалізовану ціну (мін-макс)
    min_price = df_daily["close"].min()
    max_price = df_daily["close"].max()
    df_daily["close_norm"] = (df_daily["close"] - min_price) / (max_price - min_price)

    print(f"[data_processing] Після обробки {len(df_daily)} денних рядків.")
    return df_daily


def save_processed_data(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path)
    print(f"[data_processing] Оброблені дані збережено в {path}")


def main():
    config = load_config()
    raw_path = config["paths"]["raw_data"]
    processed_path = config["paths"]["processed_data"]

    df_raw = load_raw_data(raw_path)
    df_processed = process_data(df_raw)
    save_processed_data(df_processed, processed_path)


if __name__ == "__main__":
    main()
