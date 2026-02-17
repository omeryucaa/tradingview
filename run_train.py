from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trade.backtest import generate_trades
from trade.data import load_data_dir
from trade.explain import build_trade_explanations
from trade.features import build_feature_frame
from trade.model import LossRiskModel, calibrate_thresholds
from trade.signals import apply_signal_logic


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train loss-risk model and generate daily decisions")
    p.add_argument("--data-dir", default="data_mag7")
    p.add_argument("--out-dir", default="artifacts")
    p.add_argument("--cost-per-side", type=float, default=0.001)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    signals_dir = out_dir / "signals"
    model_dir = out_dir / "model"
    explain_dir = out_dir / "explain"

    signals_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    explain_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_data_dir(args.data_dir)

    feature_cache: dict[str, pd.DataFrame] = {}
    base_trades: list[pd.DataFrame] = []

    for ticker, df in datasets.items():
        feat = build_feature_frame(df)
        sig = apply_signal_logic(feat)
        feature_cache[ticker] = feat

        trades = generate_trades(sig, cost_per_side=args.cost_per_side)
        if not trades.empty:
            base_trades.append(trades)

    if not base_trades:
        raise RuntimeError("No trades were generated for training.")

    train_trades = pd.concat(base_trades, ignore_index=True)

    model = LossRiskModel().fit(train_trades)
    model_path = model_dir / "loss_model.pkl"
    model.save(model_path)

    thresholds = calibrate_thresholds(train_trades, model=model)
    if thresholds.empty:
        thresholds = pd.DataFrame(
            [{"Ticker": t, "loss_threshold": 0.55, "expectancy": 0.0, "accepted_trades": 0} for t in datasets]
        )
    thresholds.to_csv(model_dir / "loss_thresholds.csv", index=False)
    threshold_map = dict(zip(thresholds["Ticker"], thresholds["loss_threshold"]))

    all_signals: list[pd.DataFrame] = []
    filtered_trades: list[pd.DataFrame] = []

    for ticker, feat in feature_cache.items():
        th = float(threshold_map.get(ticker, 0.55))
        sig = apply_signal_logic(feat, model_predictor=model.predict_row, loss_threshold=th)
        all_signals.append(sig)

        tdf = generate_trades(sig, cost_per_side=args.cost_per_side)
        if not tdf.empty:
            filtered_trades.append(tdf)

    signals_all = pd.concat(all_signals, ignore_index=True).sort_values(["Date", "Ticker"])
    signals_all.to_csv(signals_dir / "all_decisions.csv", index=False)

    as_of = pd.to_datetime(signals_all["Date"]).max().date().isoformat()
    daily = signals_all[pd.to_datetime(signals_all["Date"]).dt.date == pd.to_datetime(as_of).date()].copy()

    cols = [
        "Ticker",
        "Date",
        "decision",
        "p_loss",
        "bullish_true_count",
        "bearish_true_count",
        "bullish_hits",
        "bearish_hits",
        "rule_reason_tr",
        "model_reason_tr",
    ]
    for c in cols:
        if c not in daily.columns:
            daily[c] = ""
    daily = daily[cols]
    for tcol in ["bullish_hits", "bearish_hits", "rule_reason_tr", "model_reason_tr"]:
        daily[tcol] = daily[tcol].fillna("")
    daily.to_csv(signals_dir / f"daily_decisions_{as_of}.csv", index=False)

    if filtered_trades:
        trades_all = pd.concat(filtered_trades, ignore_index=True)
        scored_p = []
        scored_reason = []
        for _, r in trades_all.iterrows():
            p_loss, reason = model.predict_trade_row(r)
            scored_p.append(p_loss)
            scored_reason.append(reason)
        trades_all["entry_p_loss"] = scored_p
        trades_all["entry_model_reason_tr"] = scored_reason

        trades_all.to_csv(explain_dir / "trades_all.csv", index=False)

        explanations = build_trade_explanations(trades_all)
        explanations.to_csv(explain_dir / "trade_explanations_all.csv", index=False)

        for ticker, grp in explanations.groupby("Ticker"):
            grp.to_csv(explain_dir / f"trade_explanations_{ticker}.csv", index=False)

    print(f"[OK] Model saved: {model_path}")
    print(f"[OK] Thresholds saved: {model_dir / 'loss_thresholds.csv'}")
    print(f"[OK] Daily decisions saved: {signals_dir / f'daily_decisions_{as_of}.csv'}")


if __name__ == "__main__":
    main()
