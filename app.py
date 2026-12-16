import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import charts
import dashboard_data as data
from features import add_indicators
from signals import ORDER
from text import TEXT

DEFAULT_WATCH = ["2330", "2454", "2408", "6669"]
MAX_WATCH = 20
PAGES = ["overview", "stock", "screen", "perf"]
SIGNAL_COLOR = {"STRONG": charts.UP, "POSITIVE": "#c2570c", "NEUTRAL": "#666666", "WEAK": charts.DOWN}

st.set_page_config(page_title="AI 台股智慧儀表板 | Taiwan Stock Dashboard", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1320px;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #e3e6ea; border-radius: 10px; padding: 12px 16px;}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
h1 {font-size: 1.7rem !important; padding-bottom: 0 !important;}
h3 {font-size: 1.1rem !important;}
.badge {display: inline-block; padding: 2px 10px; border-radius: 999px; color: #fff; font-size: .8rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

predictions = st.cache_data(ttl=900, show_spinner=False)(data.predictions)
metrics = st.cache_data(ttl=900, show_spinner=False)(data.metrics)
backtest = st.cache_data(ttl=900, show_spinner=False)(data.backtest)
price_cache = st.cache_data(ttl=900, show_spinner=False, max_entries=1)(data.price_cache)
live_prices = st.cache_data(ttl=1800, show_spinner=False, max_entries=100)(data.live_prices)
accuracy_by_day = st.cache_data(ttl=900, show_spinner=False)(data.accuracy_by_day)
stock_history = st.cache_data(ttl=900, show_spinner=False, max_entries=100)(data.stock_history)


# ---- state kept in the page address, so it survives a refresh or a bookmark ----
def load_state(codes: set[str]):
    if "watch" in st.session_state:
        return
    raw = st.query_params.get("watch")
    wanted = DEFAULT_WATCH if raw is None else raw.split(",")
    st.session_state.watch = [c for c in dict.fromkeys(wanted) if c in codes][:MAX_WATCH]
    code = st.query_params.get("code", "2330")
    st.session_state.code = code if code in codes else sorted(codes)[0]
    st.session_state.lang = "English" if st.query_params.get("lang") == "en" else "中文"
    page = st.query_params.get("page")
    st.session_state.page = page if page in PAGES else "overview"


def save_state():
    st.query_params["watch"] = ",".join(st.session_state.watch)
    st.query_params["code"] = st.session_state.code
    st.query_params["page"] = st.session_state.page
    st.query_params["lang"] = "en" if st.session_state.lang == "English" else "zh"


def t(key: str) -> str:
    return TEXT[key][1 if st.session_state.get("lang") == "English" else 0]


def toggle_watch(code: str):
    watch = st.session_state.watch
    if code in watch:
        watch.remove(code)
    elif len(watch) < MAX_WATCH:
        watch.append(code)


def pct(value, digits=1, sign=False) -> str:
    if value is None or pd.isna(value):
        return "–"
    return f"{value * 100:{'+' if sign else ''}.{digits}f}%"


def badge(signal: str) -> str:
    return f'<span class="badge" style="background:{SIGNAL_COLOR[signal]}">{t("sig_" + signal)}</span>'


def table(df: pd.DataFrame, key: str, height="auto"):
    """Ranked stock table. Clicking a row opens that stock."""
    show = pd.DataFrame({
        t("code"): df["code"], t("name"): df["name"], t("industry"): df["industry"],
        t("outlook"): df["signal"].map(lambda s: t("sig_" + s)), t("close"): df["Close"],
        t("change"): df["Return_1d"] * 100, t("rank"): df["rank_pct"] * 100,
        t("prob_up"): df["prob_up"] * 100, "RSI": df["RSI14"],
    })
    event = st.dataframe(
        show, hide_index=True, width="stretch", height=height, key=key, on_select="rerun", selection_mode="single-row",
        column_config={
            t("close"): st.column_config.NumberColumn(format="%.2f"),
            t("change"): st.column_config.NumberColumn(format="%+.2f%%"),
            t("rank"): st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100, help=t("rank_help")),
            t("prob_up"): st.column_config.NumberColumn(format="%.1f%%", help=t("prob_help")),
            "RSI": st.column_config.NumberColumn(format="%.0f"),
        })
    rows = event.selection.rows
    if rows:
        st.session_state.code = df["code"].iloc[rows[0]]
        st.session_state.page = "stock"
        save_state()
        st.rerun()


def overview(pred: pd.DataFrame):
    moved = pred["Return_1d"].dropna()
    c = st.columns(4)
    c[0].metric(t("market_median"), pct(moved.median(), 2, True))
    c[1].metric(t("advancers"), f"{(moved > 0).sum()} / {(moved < 0).sum()}")
    c[2].metric(t("above_ma20"), pct((pred["Close"] > pred["MA20"]).mean(), 0))
    c[3].metric(t("strong_count"), int((pred["signal"] == "STRONG").sum()))

    st.subheader(t("watchlist"))
    watch = pred.set_index("code").reindex(st.session_state.watch).dropna(subset=["Close"])
    if watch.empty:
        st.info(t("watch_empty"))
    else:
        table(watch.reset_index(), "watch_table")
        st.caption(t("watch_note"))

    st.subheader(t("top"))
    st.caption(t("top_note"))
    table(pred[pred["tradable"]].head(10).reset_index(drop=True), "top_table")


def stock(pred: pd.DataFrame):
    rows = pred.set_index("code")
    codes = rows.index.tolist()
    picked = st.selectbox(t("choose"), sorted(codes), index=sorted(codes).index(st.session_state.code),
                          format_func=lambda c: f"{c}  {rows.at[c, 'name']}")
    st.session_state.code = picked
    row = rows.loc[picked]

    left, right = st.columns([5, 1], vertical_alignment="center")
    left.markdown(f"### {picked} {row['name']} · {row['industry']}　{badge(row['signal'])}", unsafe_allow_html=True)
    watching = picked in st.session_state.watch
    right.button(t("unwatch" if watching else "watch"), on_click=toggle_watch, args=(picked,), width="stretch",
                 disabled=not watching and len(st.session_state.watch) >= MAX_WATCH)

    c = st.columns(5)
    c[0].metric(t("close"), f"{row['Close']:.2f}", pct(row["Return_1d"], 2, True), delta_color="inverse")
    c[1].metric(t("rank"), f"{row['rank_pct'] * 100:.0f} / 100", help=t("rank_help"))
    c[2].metric(t("prob_up"), pct(row["prob_up"]), help=t("prob_help"))
    c[3].metric(t("pred_price"), f"{row['pred_price']:.2f}", pct(row["pred_return"], 2, True), delta_color="inverse")
    c[4].metric("RSI 14", f"{row['RSI14']:.0f}")

    try:
        with st.spinner(t("loading")):
            px, source = live_prices(row["ticker"]), "Yahoo Finance"
    except Exception:
        cache = price_cache()
        px, source = cache[cache["code"] == picked] if not cache.empty else cache, t("saved_prices")
    if px.empty:
        st.warning(t("no_prices"))
    else:
        px = add_indicators(px.sort_values("Date"))
        spans = {"3M": 63, "6M": 126, "1Y": 250, "2Y": 520}
        span = st.segmented_control(t("range"), list(spans), default="6M", label_visibility="collapsed") or "6M"
        with st.container(border=True):
            st.plotly_chart(charts.price(px.tail(spans[span]), t), width="stretch")
        st.caption(f"{t('source')}: {source} · {t('color_note')}")

        st.subheader(t("bias"))
        close = px["Close"]
        b = st.columns(4)
        for col, w in zip(b, (6, 12, 20, 60)):
            col.metric(t("bias_n").format(w), pct(close.iloc[-1] / close.rolling(w).mean().iloc[-1] - 1, 2, True))
        st.caption(t("bias_note"))

    st.subheader(t("past"))
    hist = stock_history(row["ticker"]).dropna(subset=["actual_close"]).sort_values("prediction_date", ascending=False)
    if hist.empty:
        st.info(t("no_past"))
        return
    graded = hist["direction_correct"].dropna()
    st.caption(t("past_summary").format(len(graded), pct(graded.astype(float).mean()) if len(graded) else "–"))
    arrows = {"UP": "▲", "DOWN": "▼", "FLAT": "–"}
    st.dataframe(pd.DataFrame({
        t("date"): hist["actual_date"].dt.date,
        t("predicted"): hist["predicted_direction"].map(arrows) + " " + hist["predicted_close"].map("{:.2f}".format),
        t("actual"): hist["actual_direction"].map(arrows) + " " + hist["actual_close"].map("{:.2f}".format),
        t("correct"): hist["direction_correct"].map({True: "✓", False: "✗"}).fillna("–"),
    }).head(60), hide_index=True, width="stretch", height=300)


def screener(pred: pd.DataFrame):
    c = st.columns([2, 2, 2, 1.4], vertical_alignment="bottom")
    query = c[0].text_input(t("search"), placeholder="2330 / 台積電")
    industries = c[1].multiselect(t("industry"), sorted(pred["industry"].dropna().unique()))
    signals = c[2].multiselect(t("outlook"), ORDER, format_func=lambda s: t("sig_" + s))
    liquid = c[3].toggle(t("liquid"), value=True, help=t("liquid_help"))
    df = pred
    if query.strip():
        q = query.strip()
        df = df[df["code"].str.startswith(q) | df["name"].str.contains(q, case=False, regex=False)]
    if industries:
        df = df[df["industry"].isin(industries)]
    if signals:
        df = df[df["signal"].isin(signals)]
    if liquid:
        df = df[df["tradable"]]
    st.caption(t("matches").format(len(df)))
    if df.empty:
        return
    table(df.reset_index(drop=True), "screen_table", height=560)
    st.download_button(t("download"), df.to_csv(index=False).encode("utf-8-sig"), "taiwan_stocks.csv", "text/csv")


def performance():
    m, acc, bt = metrics(), accuracy_by_day(), backtest()
    st.subheader(t("real"))
    st.caption(t("real_note"))
    if acc.empty:
        st.info(t("no_past"))
    else:
        last30 = acc[acc["target_date"] > acc["target_date"].max() - pd.Timedelta(days=30)]
        c = st.columns(4)
        c[0].metric(t("acc_all"), pct(acc["correct"].sum() / acc["directional"].sum()))
        c[1].metric(t("acc_30"), pct(last30["correct"].sum() / last30["directional"].sum()))
        c[2].metric(t("mape"), pct((last30["mape"] * last30["evaluated"]).sum() / last30["evaluated"].sum(), 2))
        c[3].metric(t("evaluated"), f"{int(acc['evaluated'].sum()):,}")
        with st.container(border=True):
            st.plotly_chart(charts.accuracy(acc, t), width="stretch")

    if "rank_ic" not in m or bt.empty:
        return
    st.subheader(t("bt"))
    st.caption(t("bt_note").format(m["test_start"], m["test_end"], m["top_n"], pct(m["round_trip_cost"], 3)))
    c = st.columns(4)
    c[0].metric(t("bt_dir"), pct(m["direction_accuracy"]), help=t("bt_dir_help").format(pct(m["direction_baseline"])))
    c[1].metric(t("bt_ic"), f"{m['rank_ic']:.3f}", help=t("bt_ic_help"))
    c[2].metric(t("bt_gross_day"), pct(m["top_tradable_return"], 2, True))
    c[3].metric(t("bt_net_day"), pct(m["top_net_return"], 2, True))
    with st.container(border=True):
        st.plotly_chart(charts.backtest(bt, t), width="stretch")
    if m["top_net_return"] <= 0:
        st.warning(t("bt_warning"))


def main():
    pred = predictions()
    if pred.empty:
        st.error("No predictions yet. Run: python src/daily_pipeline.py")
        return
    load_state(set(pred["code"]))

    head, lang = st.columns([5, 1], vertical_alignment="center")
    with lang:
        choice = st.segmented_control("Language", ["中文", "English"], default=st.session_state.lang,
                                      label_visibility="collapsed")
        st.session_state.lang = choice or st.session_state.lang
    head.title(t("title"))
    head.caption(t("subtitle").format(pred["Date"].max().strftime("%Y-%m-%d"), len(pred)))

    # Not st.tabs: only the open page is drawn, and a table row can switch to the stock page.
    current = st.session_state.page
    picked = st.segmented_control("Page", PAGES, default=current, format_func=lambda p: t("tab_" + p),
                                  label_visibility="collapsed", key=f"nav_{current}")
    if picked and picked != current:
        st.session_state.page = picked
        st.rerun()

    if current == "overview":
        overview(pred)
    elif current == "stock":
        stock(pred)
    elif current == "screen":
        screener(pred)
    else:
        performance()
    st.divider()
    st.caption(t("disclaimer"))
    save_state()


main()
