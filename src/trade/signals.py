from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

ModelPredictor = Callable[[pd.Series], tuple[float, str]]

BULLISH_CONDITIONS = {
    "rsi_cross_below_35": "RSI<35 cross",
    "close_above_ema200": "Close>EMA200",
    "ema50_above_ema200": "EMA50>EMA200",
    "wt_cross_above": "WT yukari kesisim",
    "rvol20_ge_1": "RVOL>=1",
}

BEARISH_CONDITIONS = {
    "rsi_cross_above_70": "RSI>70 cross",
    "wt_cross_below": "WT asagi kesisim",
    "breakout_down": "Breakout down",
}


def _get_hits(row: pd.Series, cond_map: dict[str, str]) -> str:
    hits = [name for key, name in cond_map.items() if bool(row.get(key, 0))]
    return ", ".join(hits)


def apply_signal_logic(
    df: pd.DataFrame,
    model_predictor: ModelPredictor | None = None,
    loss_threshold: float = 1.0,
) -> pd.DataFrame:
    out = df.copy()

    for col in [*BULLISH_CONDITIONS.keys(), *BEARISH_CONDITIONS.keys()]:
        if col not in out.columns:
            out[col] = 0
        out[col] = out[col].fillna(0).astype(int)

    out["bullish_true_count"] = out[list(BULLISH_CONDITIONS.keys())].sum(axis=1)
    out["bearish_true_count"] = out[list(BEARISH_CONDITIONS.keys())].sum(axis=1)
    out["bullish_hits"] = out.apply(lambda r: _get_hits(r, BULLISH_CONDITIONS), axis=1)
    out["bearish_hits"] = out.apply(lambda r: _get_hits(r, BEARISH_CONDITIONS), axis=1)

    decisions: list[str] = []
    rule_reasons: list[str] = []
    model_reasons: list[str] = []
    p_losses: list[float] = []

    has_position = False

    for _, row in out.iterrows():
        decision = "BEKLE"
        rule_reason = ""
        model_reason = ""
        p_loss = np.nan

        bullish_rsi_trigger = bool(row["rsi_cross_below_35"])
        bearish_rsi_trigger = bool(row["rsi_cross_above_70"])

        if (not has_position) and bullish_rsi_trigger and int(row["bullish_true_count"]) >= 2:
            rule_reason = (
                f"AL kosulu: bullish_count={int(row['bullish_true_count'])} | {row['bullish_hits']}"
            )
            if model_predictor is not None:
                p_loss, model_reason = model_predictor(row)
                if p_loss <= loss_threshold:
                    decision = "AL"
                    has_position = True
                else:
                    decision = "BEKLE"
                    model_reason = (
                        f"Filtre: p_loss={p_loss:.2f} > esik={loss_threshold:.2f}. {model_reason}"
                    )
            else:
                decision = "AL"
                has_position = True

        elif has_position and bearish_rsi_trigger and int(row["bearish_true_count"]) >= 2:
            decision = "SAT"
            has_position = False
            rule_reason = (
                f"SAT kosulu: bearish_count={int(row['bearish_true_count'])} | {row['bearish_hits']}"
            )

        decisions.append(decision)
        rule_reasons.append(rule_reason)
        model_reasons.append(model_reason)
        p_losses.append(float(p_loss) if not pd.isna(p_loss) else np.nan)

    out["decision"] = decisions
    out["rule_reason_tr"] = rule_reasons
    out["model_reason_tr"] = model_reasons
    out["p_loss"] = p_losses
    return out
