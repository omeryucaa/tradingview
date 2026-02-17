from __future__ import annotations

from pathlib import Path
import warnings

import pandas as pd
import streamlit as st

warnings.filterwarnings(
    "ignore",
    message="Unable to import Axes3D.*",
    category=UserWarning,
)


ARTIFACTS = Path("artifacts")
SIGNALS_DIR = ARTIFACTS / "signals"
EXPLAIN_DIR = ARTIFACTS / "explain"


def latest_daily_file() -> Path | None:
    files = sorted(SIGNALS_DIR.glob("daily_decisions_*.csv"))
    return files[-1] if files else None


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily_path = latest_daily_file()
    if daily_path is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    daily = pd.read_csv(daily_path, keep_default_na=False)
    for col in ["p_loss", "bullish_true_count", "bearish_true_count"]:
        if col in daily.columns:
            daily[col] = pd.to_numeric(daily[col], errors="coerce")

    all_decisions_path = SIGNALS_DIR / "all_decisions.csv"
    all_decisions = (
        pd.read_csv(all_decisions_path, keep_default_na=False, low_memory=False)
        if all_decisions_path.exists()
        else pd.DataFrame()
    )

    trades_path = EXPLAIN_DIR / "trade_explanations_all.csv"
    trades = pd.read_csv(trades_path, keep_default_na=False) if trades_path.exists() else pd.DataFrame()

    for col in ["net_ret", "gross_ret", "entry_p_loss", "loss_label", "entry_price", "exit_price", "bars_held"]:
        if col in trades.columns:
            trades[col] = pd.to_numeric(trades[col], errors="coerce")

    for col in ["entry_date", "exit_date", "entry_signal_date", "exit_signal_date"]:
        if col in trades.columns:
            trades[col] = pd.to_datetime(trades[col], errors="coerce")

    if "net_ret" in trades.columns:
        trades["net_ret_pct"] = trades["net_ret"] * 100.0
    if "gross_ret" in trades.columns:
        trades["gross_ret_pct"] = trades["gross_ret"] * 100.0

    if "loss_label" in trades.columns:
        trades["sonuc"] = trades["loss_label"].apply(lambda x: "ZARAR" if int(x) == 1 else "KAR")

    return daily, trades, all_decisions


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 10% 10%, #14213d 0%, #0b1220 45%, #070b14 100%);
        }
        .block-container {
            padding-top: 2rem;
            max-width: 1500px;
        }
        .kpi {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 16px;
            padding: 16px;
        }
        .kpi-title {
            font-size: 0.9rem;
            color: #9fb3c8;
        }
        .kpi-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #f5f7fa;
        }
        .subtle {
            color: #9fb3c8;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(title: str, value: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi">
          <div class="kpi-title">{title}</div>
          <div class="kpi-value">{value}</div>
          <div class="subtle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(daily: pd.DataFrame, trades: pd.DataFrame, all_decisions: pd.DataFrame) -> None:
    st.subheader("Genel Durum")

    total_signals = 0
    decision_rows = 0
    if not all_decisions.empty and "decision" in all_decisions.columns:
        decision_rows = len(all_decisions)
        total_signals = int(all_decisions["decision"].isin(["AL", "SAT"]).sum())

    signal_ratio = (100.0 * total_signals / decision_rows) if decision_rows else 0.0

    total_trades = len(trades)
    win_rate = 0.0
    avg_net = 0.0
    if total_trades > 0 and "loss_label" in trades.columns:
        win_rate = 100.0 * (1.0 - float(trades["loss_label"].mean()))
    if total_trades > 0 and "net_ret_pct" in trades.columns:
        avg_net = float(trades["net_ret_pct"].mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Toplam Trade", f"{total_trades}", "Kapanmis islemler")
    with c2:
        kpi_card("Win Rate", f"%{win_rate:.1f}", "Kazanma orani")
    with c3:
        kpi_card("Ortalama Net Getiri", f"%{avg_net:.2f}", "Trade basi")
    with c4:
        kpi_card("Sinyal Yogunlugu", f"%{signal_ratio:.3f}", f"{total_signals}/{decision_rows} AL+SAT")

    st.info(
        "Sinyal az cikmasinin ana nedeni: AL icin RSI<35 cross + en az 2 bullish filtre, SAT icin RSI>70 cross + en az 2 bearish filtre zorunlu. "
        "Ayrica pozisyonlar uzun sure acik kaldigi icin (ortalama bar held yuksek) yeni AL firsati seyreklesiyor."
    )

    st.subheader("Bugunku Kararlar")
    show_daily = daily.copy()
    if "p_loss" in show_daily.columns:
        show_daily["p_loss"] = show_daily["p_loss"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    st.dataframe(show_daily, width="stretch")


def render_all_trades(trades: pd.DataFrame) -> None:
    st.subheader("Tum Hisseler - Trade Gecmisi")
    if trades.empty:
        st.warning("Trade verisi bulunamadi.")
        return

    tickers = sorted(trades["Ticker"].dropna().unique().tolist()) if "Ticker" in trades.columns else []
    selected = st.multiselect("Ticker filtre", options=tickers, default=tickers)

    tdf = trades.copy()
    if selected and "Ticker" in tdf.columns:
        tdf = tdf[tdf["Ticker"].isin(selected)]

    if tdf.empty:
        st.warning("Secilen filtrede trade yok.")
        return

    if "entry_date" in tdf.columns:
        min_d = tdf["entry_date"].min().date()
        max_d = tdf["entry_date"].max().date()
        start_d, end_d = st.date_input("Tarih araligi", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        tdf = tdf[(tdf["entry_date"].dt.date >= start_d) & (tdf["entry_date"].dt.date <= end_d)]

    summary = tdf.groupby("Ticker", as_index=False).agg(
        trade_sayisi=("Ticker", "size"),
        kazanma_orani=("loss_label", lambda s: (1.0 - s.mean()) * 100.0),
        ort_net_getiri_pct=("net_ret_pct", "mean"),
        toplam_net_getiri_pct=("net_ret_pct", "sum"),
    )
    summary = summary.sort_values("trade_sayisi", ascending=False)

    st.markdown("#### Ticker Bazli Ozet")
    st.dataframe(
        summary.style.format(
            {
                "kazanma_orani": "{:.1f}%",
                "ort_net_getiri_pct": "{:.2f}%",
                "toplam_net_getiri_pct": "{:.2f}%",
            }
        ),
        width="stretch",
    )

    cols = [
        "Ticker",
        "entry_date",
        "exit_date",
        "entry_price",
        "exit_price",
        "gross_ret_pct",
        "net_ret_pct",
        "sonuc",
        "bars_held",
        "entry_p_loss",
        "rule_reason_tr",
        "model_reason_tr",
        "loss_reason_tr",
    ]
    cols = [c for c in cols if c in tdf.columns]

    show = tdf[cols].sort_values(["entry_date", "Ticker"], ascending=[False, True]).copy()

    st.markdown("#### Tum Islemler")
    st.dataframe(
        show.style.format(
            {
                "entry_price": "{:.3f}",
                "exit_price": "{:.3f}",
                "gross_ret_pct": "{:.2f}%",
                "net_ret_pct": "{:.2f}%",
                "entry_p_loss": "{:.3f}",
            }
        ),
        width="stretch",
    )


def render_ticker_detail(daily: pd.DataFrame, trades: pd.DataFrame) -> None:
    st.subheader("Ticker Detay")
    ticker = st.selectbox("Ticker sec", sorted(daily["Ticker"].unique()))
    row = daily[daily["Ticker"] == ticker].iloc[-1]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Kural Durumu")
        st.write(f"Karar: **{row['decision']}**")
        bullish_count = int(row["bullish_true_count"]) if pd.notna(row.get("bullish_true_count")) else 0
        bearish_count = int(row["bearish_true_count"]) if pd.notna(row.get("bearish_true_count")) else 0
        st.write(f"Bullish count: {bullish_count}")
        st.write(f"Bearish count: {bearish_count}")
        st.write(f"Bullish hits: {row.get('bullish_hits', '')}")
        st.write(f"Bearish hits: {row.get('bearish_hits', '')}")
        st.write(f"Kural nedeni: {row.get('rule_reason_tr', '')}")

    with col2:
        st.markdown("### Model Durumu")
        p_loss = row.get("p_loss")
        if pd.isna(p_loss):
            st.write("p_loss: hesaplanmadi")
        else:
            st.write(f"p_loss: {float(p_loss):.2f}")
        st.write(f"Model nedeni: {row.get('model_reason_tr', '')}")

    if trades.empty:
        st.info("Trade aciklama verisi yok.")
        return

    tdf = trades[trades["Ticker"] == ticker].copy()
    if tdf.empty:
        st.info("Bu ticker icin kapanmis trade yok.")
        return

    cols = [
        "entry_date",
        "exit_date",
        "entry_price",
        "exit_price",
        "gross_ret_pct",
        "net_ret_pct",
        "sonuc",
        "entry_p_loss",
        "rule_reason_tr",
        "model_reason_tr",
        "loss_reason_tr",
    ]
    cols = [c for c in cols if c in tdf.columns]

    st.markdown("### Trade Gecmisi")
    st.dataframe(
        tdf[cols].sort_values("entry_date", ascending=False).style.format(
            {
                "entry_price": "{:.3f}",
                "exit_price": "{:.3f}",
                "gross_ret_pct": "{:.2f}%",
                "net_ret_pct": "{:.2f}%",
                "entry_p_loss": "{:.3f}",
            }
        ),
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="MAG7 Trade Kontrol Paneli", layout="wide")
    inject_style()

    st.title("MAG7 Trade Kontrol Paneli")
    st.caption("Sinyaller, tum trade gecmisi, alis/satis fiyatlari ve yuzdesel kar-zarar analizi")

    daily, trades, all_decisions = load_data()
    if daily.empty:
        st.warning("Karar dosyasi bulunamadi. Once `python3 run_train.py` calistirin.")
        return

    tab1, tab2, tab3 = st.tabs(["Dashboard", "Tum Trade Gecmisi", "Ticker Detay"])

    with tab1:
        render_dashboard(daily, trades, all_decisions)

    with tab2:
        render_all_trades(trades)

    with tab3:
        render_ticker_detail(daily, trades)


if __name__ == "__main__":
    main()
