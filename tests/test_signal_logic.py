from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trade.signals import apply_signal_logic


BASE_COLS = {
    "Date": pd.Timestamp("2025-01-01"),
    "Ticker": "AAPL",
    "Open": 100.0,
    "rsi_cross_below_35": 0,
    "close_above_ema200": 0,
    "ema50_above_ema200": 0,
    "wt_cross_above": 0,
    "rvol20_ge_1": 0,
    "rsi_cross_above_70": 0,
    "wt_cross_below": 0,
    "breakout_down": 0,
}


def row(**kwargs):
    out = dict(BASE_COLS)
    out.update(kwargs)
    return out


def test_buy_when_bullish_count_is_two_and_no_position():
    df = pd.DataFrame(
        [
            row(
                rsi_cross_below_35=1,
                wt_cross_above=1,
            )
        ]
    )
    out = apply_signal_logic(df)
    assert out.iloc[0]["bullish_true_count"] == 2
    assert out.iloc[0]["decision"] == "AL"


def test_no_buy_when_bullish_count_is_one():
    df = pd.DataFrame([row(rsi_cross_below_35=1)])
    out = apply_signal_logic(df)
    assert out.iloc[0]["bullish_true_count"] == 1
    assert out.iloc[0]["decision"] == "BEKLE"


def test_sell_when_bearish_count_is_two_and_position_open():
    df = pd.DataFrame(
        [
            row(Date=pd.Timestamp("2025-01-01"), rsi_cross_below_35=1, wt_cross_above=1),
            row(Date=pd.Timestamp("2025-01-02"), rsi_cross_above_70=1, wt_cross_below=1),
        ]
    )
    out = apply_signal_logic(df)
    assert out.iloc[0]["decision"] == "AL"
    assert out.iloc[1]["bearish_true_count"] == 2
    assert out.iloc[1]["decision"] == "SAT"


def test_no_sell_when_bearish_count_is_one():
    df = pd.DataFrame(
        [
            row(Date=pd.Timestamp("2025-01-01"), rsi_cross_below_35=1, wt_cross_above=1),
            row(Date=pd.Timestamp("2025-01-02"), rsi_cross_above_70=1),
        ]
    )
    out = apply_signal_logic(df)
    assert out.iloc[0]["decision"] == "AL"
    assert out.iloc[1]["bearish_true_count"] == 1
    assert out.iloc[1]["decision"] == "BEKLE"


def test_no_buy_without_rsi_cross_even_if_other_conditions_true():
    df = pd.DataFrame(
        [
            row(
                rsi_cross_below_35=0,
                close_above_ema200=1,
                ema50_above_ema200=1,
                wt_cross_above=1,
                rvol20_ge_1=1,
            )
        ]
    )
    out = apply_signal_logic(df)
    assert out.iloc[0]["bullish_true_count"] == 4
    assert out.iloc[0]["decision"] == "BEKLE"


def test_hits_and_reason_present_for_buy_row():
    df = pd.DataFrame(
        [
            row(
                rsi_cross_below_35=1,
                close_above_ema200=1,
            )
        ]
    )
    out = apply_signal_logic(df)
    assert out.iloc[0]["decision"] == "AL"
    assert out.iloc[0]["bullish_hits"] != ""
    assert out.iloc[0]["rule_reason_tr"] != ""
