from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trade.data import load_data_dir
from trade.features import build_feature_frame
from trade.model import LossRiskModel
from trade.signals import apply_signal_logic


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate daily AL/SAT/BEKLE decisions")
    p.add_argument("--data-dir", default="data_mag7")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--as-of", default=None, help="YYYY-MM-DD")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = Path(args.artifacts)
    model_path = artifacts / "model" / "loss_model.pkl"
    threshold_path = artifacts / "model" / "loss_thresholds.csv"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Run run_train.py first.")
    if not threshold_path.exists():
        raise FileNotFoundError(f"Threshold file not found: {threshold_path}. Run run_train.py first.")

    model = LossRiskModel.load(model_path)
    thresholds = pd.read_csv(threshold_path)
    threshold_map = dict(zip(thresholds["Ticker"], thresholds["loss_threshold"]))

    datasets = load_data_dir(args.data_dir)

    if args.as_of:
        as_of = pd.to_datetime(args.as_of).date()
    else:
        as_of = max(pd.to_datetime(df["Date"]).max().date() for df in datasets.values())

    rows: list[pd.Series] = []
    for ticker, df in datasets.items():
        feat = build_feature_frame(df)
        th = float(threshold_map.get(ticker, 0.55))
        sig = apply_signal_logic(feat, model_predictor=model.predict_row, loss_threshold=th)

        subset = sig[pd.to_datetime(sig["Date"]).dt.date <= as_of]
        if subset.empty:
            continue
        rows.append(subset.iloc[-1])

    if not rows:
        raise RuntimeError("No decision rows generated.")

    out = pd.DataFrame(rows)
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
        if c not in out.columns:
            out[c] = ""
    out = out[cols].sort_values("Ticker")
    for tcol in ["bullish_hits", "bearish_hits", "rule_reason_tr", "model_reason_tr"]:
        out[tcol] = out[tcol].fillna("")

    signals_dir = artifacts / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)
    out_path = signals_dir / f"daily_decisions_{as_of.isoformat()}.csv"
    out.to_csv(out_path, index=False)
    print(f"[OK] Saved: {out_path}")


if __name__ == "__main__":
    main()
