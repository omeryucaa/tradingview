from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

MODEL_FEATURES = [
    "rsi14",
    "atr_pct",
    "rvol20",
    "close_above_ema200",
    "ema50_above_ema200",
    "wt_spread",
    "breakout_down",
    "bullish_true_count",
]


@dataclass
class LossRiskModel:
    feature_names: list[str] = field(default_factory=lambda: MODEL_FEATURES.copy())
    medians: dict[str, float] = field(default_factory=dict)
    backend: str = "heuristic"
    prior_loss: float = 0.5
    loss_mean: dict[str, float] = field(default_factory=dict)
    win_mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)
    sklearn_scaler: object | None = None
    sklearn_model: object | None = None

    def _feature_matrix(self, df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for feat in self.feature_names:
            col = f"{prefix}{feat}" if prefix else feat
            if col in df.columns:
                cols[feat] = pd.to_numeric(df[col], errors="coerce")
            else:
                cols[feat] = pd.Series(np.nan, index=df.index)
        out = pd.DataFrame(cols)
        for feat in self.feature_names:
            fill = self.medians.get(feat, 0.0)
            out[feat] = out[feat].fillna(fill)
        return out

    def fit(self, trades_df: pd.DataFrame) -> "LossRiskModel":
        if trades_df.empty:
            return self

        if "loss_label" not in trades_df.columns:
            raise ValueError("loss_label not found in trades dataframe")

        X = self._feature_matrix(trades_df, prefix="entry_")
        y = trades_df["loss_label"].astype(int)

        self.medians = {c: float(X[c].median()) for c in X.columns}
        self.prior_loss = float(y.mean()) if len(y) else 0.5

        loss_mask = y == 1
        win_mask = y == 0
        for feat in self.feature_names:
            self.loss_mean[feat] = float(X.loc[loss_mask, feat].mean()) if loss_mask.any() else 0.0
            self.win_mean[feat] = float(X.loc[win_mask, feat].mean()) if win_mask.any() else 0.0
            std = float(X[feat].std())
            self.std[feat] = std if std > 1e-9 else 1.0

        if y.nunique() < 2 or len(X) < 30:
            self.backend = "heuristic"
            return self

        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            model = LogisticRegression(max_iter=1000, class_weight="balanced")
            model.fit(Xs, y)

            self.sklearn_scaler = scaler
            self.sklearn_model = model
            self.backend = "sklearn"
        except Exception:
            self.backend = "heuristic"

        return self

    def predict_row(self, row: pd.Series) -> tuple[float, str]:
        X = self._feature_matrix(pd.DataFrame([row]))
        x = X.iloc[0]

        if self.backend == "sklearn" and self.sklearn_model is not None and self.sklearn_scaler is not None:
            xs = self.sklearn_scaler.transform(X)
            p_loss = float(self.sklearn_model.predict_proba(xs)[0, 1])

            coef = self.sklearn_model.coef_[0]
            vals = xs[0]
            contrib = coef * vals
            top_idx = np.argsort(np.abs(contrib))[-3:][::-1]
            parts = []
            for idx in top_idx:
                feat = self.feature_names[int(idx)]
                sign = "artirdi" if contrib[idx] > 0 else "azaltti"
                parts.append(f"{feat} riski {sign}")
            reason = "; ".join(parts)
            return p_loss, reason

        z_loss = 0.0
        z_win = 0.0
        feat_scores: list[tuple[float, str, bool]] = []
        for feat in self.feature_names:
            value = float(x[feat])
            std = self.std.get(feat, 1.0)
            l = self.loss_mean.get(feat, 0.0)
            w = self.win_mean.get(feat, 0.0)
            dl = ((value - l) / std) ** 2
            dw = ((value - w) / std) ** 2
            z_loss += dl
            z_win += dw
            closer_to_loss = dl < dw
            feat_scores.append((abs(dw - dl), feat, closer_to_loss))

        s_loss = -z_loss + math.log(max(self.prior_loss, 1e-6))
        s_win = -z_win + math.log(max(1.0 - self.prior_loss, 1e-6))
        m = max(s_loss, s_win)
        p_loss = math.exp(s_loss - m) / (math.exp(s_loss - m) + math.exp(s_win - m))

        feat_scores.sort(reverse=True)
        parts = []
        for _, feat, closer in feat_scores[:3]:
            if closer:
                parts.append(f"{feat} loss profiline yakin")
            else:
                parts.append(f"{feat} win profiline yakin")
        reason = "; ".join(parts)
        return float(p_loss), reason

    def predict_trade_row(self, row: pd.Series) -> tuple[float, str]:
        mapped = {feat: row.get(f"entry_{feat}", np.nan) for feat in self.feature_names}
        return self.predict_row(pd.Series(mapped))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "LossRiskModel":
        with Path(path).open("rb") as f:
            return pickle.load(f)


def calibrate_thresholds(
    trades_df: pd.DataFrame,
    model: LossRiskModel,
    min_trades: int = 5,
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.arange(0.35, 0.91, 0.05)

    if trades_df.empty:
        return pd.DataFrame(columns=["Ticker", "loss_threshold", "expectancy", "accepted_trades"])

    scored = trades_df.copy()
    p_vals = []
    for _, row in scored.iterrows():
        p, _ = model.predict_trade_row(row)
        p_vals.append(p)
    scored["p_loss"] = p_vals

    rows: list[dict] = []
    for ticker, group in scored.groupby("Ticker"):
        best = {
            "Ticker": ticker,
            "loss_threshold": 0.55,
            "expectancy": float(group["net_ret"].mean()) if len(group) else 0.0,
            "accepted_trades": int(len(group)),
        }

        for th in thresholds:
            accepted = group[group["p_loss"] <= th]
            if len(accepted) < min_trades:
                continue
            expectancy = float(accepted["net_ret"].mean())
            if expectancy > best["expectancy"] or (
                np.isclose(expectancy, best["expectancy"]) and len(accepted) > best["accepted_trades"]
            ):
                best = {
                    "Ticker": ticker,
                    "loss_threshold": float(th),
                    "expectancy": expectancy,
                    "accepted_trades": int(len(accepted)),
                }
        rows.append(best)

    return pd.DataFrame(rows)
