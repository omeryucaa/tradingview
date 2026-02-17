from __future__ import annotations

import pandas as pd

ENTRY_FEATURE_COLUMNS = [
    "rsi14",
    "atr_pct",
    "rvol20",
    "close_above_ema200",
    "ema50_above_ema200",
    "wt_spread",
    "breakout_down",
    "wt_cross_above",
    "rsi_cross_below_35",
    "bullish_true_count",
    "bullish_hits",
    "rule_reason_tr",
    "model_reason_tr",
    "p_loss",
]


def generate_trades(
    decisions_df: pd.DataFrame,
    cost_per_side: float = 0.001,
) -> pd.DataFrame:
    if decisions_df.empty:
        return pd.DataFrame()

    df = decisions_df.reset_index(drop=True)
    trades: list[dict] = []

    in_pos = False
    entry_signal_idx = -1
    entry_exec_idx = -1
    entry_price = 0.0

    for i in range(len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]

        decision = row.get("decision", "BEKLE")
        if not in_pos and decision == "AL":
            if pd.isna(next_row.get("Open")):
                continue
            in_pos = True
            entry_signal_idx = i
            entry_exec_idx = i + 1
            entry_price = float(next_row["Open"])
            continue

        if in_pos and decision == "SAT":
            if pd.isna(next_row.get("Open")):
                continue

            exit_exec_idx = i + 1
            exit_price = float(next_row["Open"])
            gross_ret = (exit_price / entry_price) - 1.0
            net_ret = gross_ret - (2.0 * cost_per_side)

            entry_signal = df.iloc[entry_signal_idx]
            trade = {
                "Ticker": row.get("Ticker", "UNK"),
                "entry_signal_date": df.iloc[entry_signal_idx]["Date"],
                "entry_date": df.iloc[entry_exec_idx]["Date"],
                "exit_signal_date": row["Date"],
                "exit_date": next_row["Date"],
                "entry_price": entry_price,
                "exit_price": exit_price,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "loss_label": int(net_ret < 0.0),
                "bars_held": int(exit_exec_idx - entry_exec_idx),
                "exit_reason": "RSI>70 + bearish>=2",
            }

            for col in ENTRY_FEATURE_COLUMNS:
                if col in entry_signal.index:
                    trade[f"entry_{col}"] = entry_signal[col]

            trades.append(trade)
            in_pos = False

    return pd.DataFrame(trades)
