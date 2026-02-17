from __future__ import annotations

import pandas as pd


def _loss_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    if float(row.get("entry_close_above_ema200", 0)) == 0:
        reasons.append("Uzun trend filtresi zayifti (Close<=EMA200)")
    if float(row.get("entry_ema50_above_ema200", 0)) == 0:
        reasons.append("Orta trend zayifti (EMA50<=EMA200)")
    if float(row.get("entry_rvol20", 0.0)) < 1.0:
        reasons.append("Hacim destegi dusuktu (RVOL<1)")
    if float(row.get("entry_wt_cross_above", 0)) == 0:
        reasons.append("WT bullish teyidi zayifti")
    if float(row.get("entry_rsi14", 50.0)) > 35.0:
        reasons.append("Giris aninda RSI asiri satimda degildi")

    if not reasons:
        reasons.append("Piyasa dalgasi aleyhe dondu; sinyal sonrasi devam gelmedi")
    return " | ".join(reasons)


def build_trade_explanations(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return pd.DataFrame()

    out = trades_df.copy()
    out["rule_reason_tr"] = out.get("entry_rule_reason_tr", "")
    out["model_reason_tr"] = out.get("entry_model_reason_tr", "")
    out["loss_reason_tr"] = out.apply(
        lambda r: _loss_reason(r) if int(r.get("loss_label", 0)) == 1 else "Karli trade",
        axis=1,
    )
    return out
