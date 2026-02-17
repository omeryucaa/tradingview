from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def _infer_ticker(path: Path) -> str:
    name = path.name
    if "_" in name:
        return name.split("_", 1)[0]
    return name.replace(".csv", "")


def load_ticker_csv(path: str | Path, ticker: str | None = None) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_csv(p)
    if "Date" not in df.columns:
        raise ValueError(f"Date column not found in {p}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in OHLCV_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")

    present_cols = [c for c in OHLCV_COLUMNS if c in df.columns]
    if present_cols:
        df = df.loc[~df[present_cols].isna().all(axis=1)].copy()

    df["Ticker"] = ticker or _infer_ticker(p)
    return df.reset_index(drop=True)


def load_data_dir(data_dir: str | Path) -> Dict[str, pd.DataFrame]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data dir not found: {root}")

    data: Dict[str, pd.DataFrame] = {}
    for path in sorted(root.glob("*_daily_20y.csv")):
        if path.name.startswith("MAG7_"):
            continue
        ticker = _infer_ticker(path)
        data[ticker] = load_ticker_csv(path, ticker=ticker)

    if not data:
        raise RuntimeError(f"No ticker csv found in {root}")
    return data
