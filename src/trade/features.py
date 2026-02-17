from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def wavetrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    n1: int = 10,
    n2: int = 21,
    signal: int = 4,
) -> tuple[pd.Series, pd.Series]:
    ap = (high + low + close) / 3.0
    esa = ema(ap, n1)
    d = ema((ap - esa).abs(), n1)
    ci = (ap - esa) / (0.015 * d.replace(0, np.nan))
    wt1 = ema(ci, n2).fillna(0.0)
    wt2 = wt1.rolling(signal, min_periods=1).mean()
    return wt1, wt2


def cross_above(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a.shift(1) <= b.shift(1)) & (a > b)


def cross_below(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a.shift(1) >= b.shift(1)) & (a < b)


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ema50"] = ema(out["Close"], 50)
    out["ema200"] = ema(out["Close"], 200)
    out["close_above_ema200"] = (out["Close"] > out["ema200"]).astype(int)
    out["ema50_above_ema200"] = (out["ema50"] > out["ema200"]).astype(int)

    out["rsi14"] = rsi(out["Close"], period=14)
    out["prev_rsi14"] = out["rsi14"].shift(1)
    out["rsi_cross_below_35"] = (
        (out["prev_rsi14"] >= 35.0) & (out["rsi14"] < 35.0)
    ).astype(int)
    out["rsi_cross_above_70"] = (
        (out["prev_rsi14"] <= 70.0) & (out["rsi14"] > 70.0)
    ).astype(int)

    out["wt1"], out["wt2"] = wavetrend(out["High"], out["Low"], out["Close"])
    out["wt_cross_above"] = cross_above(out["wt1"], out["wt2"]).astype(int)
    out["wt_cross_below"] = cross_below(out["wt1"], out["wt2"]).astype(int)
    out["wt_spread"] = out["wt1"] - out["wt2"]

    out["vol_sma20"] = out["Volume"].rolling(20, min_periods=1).mean()
    out["rvol20"] = out["Volume"] / out["vol_sma20"].replace(0, np.nan)
    out["rvol20"] = out["rvol20"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["rvol20_ge_1"] = (out["rvol20"] >= 1.0).astype(int)

    out["tr"] = true_range(out["High"], out["Low"], out["Close"])
    out["atr14"] = atr(out["High"], out["Low"], out["Close"], period=14)
    out["atr_pct"] = out["atr14"] / out["Close"].replace(0, np.nan)
    out["atr_pct"] = out["atr_pct"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    out["rolling_low_20_prev"] = out["Low"].rolling(20, min_periods=20).min().shift(1)
    out["breakout_down"] = (out["Close"] < out["rolling_low_20_prev"]).fillna(False).astype(int)

    return out
