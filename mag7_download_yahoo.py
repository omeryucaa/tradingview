# mag7_download_yahoo.py
# pip install yfinance pandas

from __future__ import annotations
import os
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

MAG7 = ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA"]

def download_mag7_daily(
    tickers: list[str],
    years: int = 20,
    out_dir: str = "./data_mag7",
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    end = datetime.utcnow().date()
    start = end - timedelta(days=365 * years + 10)  # küçük buffer

    # yfinance: günlük veri (OHLCV + Adj Close)
    df = yf.download(
        tickers=tickers,
        start=str(start),
        end=str(end),
        interval="1d",
        auto_adjust=False,   # Adj Close ayrı kalsın
        group_by="ticker",
        threads=True,
        progress=True,
    )

    if df.empty:
        raise RuntimeError("Veri gelmedi. Ticker'lar veya bağlantı sorunu olabilir.")

    # 1) Her ticker ayrı CSV
    for t in tickers:
        if t not in df.columns.get_level_values(0):
            print(f"[WARN] {t} kolonlarda yok (veri gelmemiş olabilir).")
            continue

        dft = df[t].copy()
        dft.index.name = "Date"
        dft = dft.reset_index()

        # Standart kolon isimleri
        # Date, Open, High, Low, Close, Adj Close, Volume
        csv_path = os.path.join(out_dir, f"{t}_daily_{years}y.csv")
        dft.to_csv(csv_path, index=False)
        print(f"[OK] Saved: {csv_path}  rows={len(dft)}")

    # 2) Hepsini tek dosyada birleştir (long format)
    # MultiIndex kolonları -> long dataframe
    # df: columns like (AAPL, Open), (AAPL, Close) ...
    long_frames = []
    for t in tickers:
        if t not in df.columns.get_level_values(0):
            continue
        dft = df[t].copy()
        dft.index.name = "Date"
        dft = dft.reset_index()
        dft.insert(0, "Ticker", t)
        long_frames.append(dft)

    if long_frames:
        long_df = pd.concat(long_frames, ignore_index=True)
        long_csv = os.path.join(out_dir, f"MAG7_daily_{years}y_LONG.csv")
        long_df.to_csv(long_csv, index=False)
        print(f"[OK] Saved combined: {long_csv}  rows={len(long_df)}")

if __name__ == "__main__":
    download_mag7_daily(MAG7, years=20, out_dir="./data_mag7")
