import os
import requests
import pandas as pd
import yaml

CONFIG_PATH = "config.yaml"


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def fetch_historical_data(config: dict) -> pd.DataFrame:
    """Завантаження історичних даних з CoinGecko."""
    base_url = config["data"]["api_base_url"]
    coin_id = config["data"]["coin_id"]
    vs_currency = config["data"]["vs_currency"]
    days = config["data"]["days"]

    url = f"{base_url}/coins/{coin_id}/market_chart"
    params = {
        "vs_currency": vs_currency,
        "days": days,
        "interval": config["data"]["interval"],
    }

    print(f"[data_collection] Запит до API: {url} з params={params}")
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    # CoinGecko повертає список [timestamp, price]
    prices = data.get("prices", [])

    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df.rename(columns={"price": "close"}, inplace=True)

    print(f"[data_collection] Отримано {len(df)} рядків.")
    return df


def save_raw_data(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path)
    print(f"[data_collection] Сирі дані збережено в {path}")


def main():
    config = load_config()
    df = fetch_historical_data(config)
    raw_path = config["paths"]["raw_data"]
    save_raw_data(df, raw_path)


if __name__ == "__main__":
    main()
