"""Plotly figures for the dashboard.

Candles follow the Taiwan convention: red is up, green is down.
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

UP, DOWN = "#d92d3a", "#0b8a4b"
BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e8eaed"


def _style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8), hovermode="x unified",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color=MUTED, size=12),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def price(df: pd.DataFrame, t) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.62, 0.18, 0.20])
    if df["Open"].notna().all():
        fig.add_trace(go.Candlestick(
            x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name=t("price"), showlegend=False,
            increasing=dict(line=dict(color=UP, width=1), fillcolor=UP),
            decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN)), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name=t("price"), line=dict(color=INK, width=2)), row=1, col=1)
    for col, color in (("MA5", VIOLET), ("MA20", BLUE), ("MA60", ORANGE)):
        fig.add_trace(go.Scatter(x=df["Date"], y=df[col], name=col, line=dict(color=color, width=2),
                                 hovertemplate="%{y:.2f}"), row=1, col=1)
    colors = [UP if c >= o else DOWN for c, o in zip(df["Close"], df["Close"].shift(1).fillna(df["Close"]))]
    fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], name=t("volume"), marker_color=colors, opacity=0.6,
                         showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["RSI14"], name="RSI", line=dict(color=BLUE, width=2),
                             showlegend=False, hovertemplate="%{y:.1f}"), row=3, col=1)
    for level in (30, 70):
        fig.add_hline(y=level, line=dict(color=MUTED, width=1, dash="dot"), row=3, col=1)
    fig.update_yaxes(title_text=t("volume"), row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], tickvals=[30, 70], row=3, col=1)
    fig.update_xaxes(rangeslider_visible=False)
    # Skip every calendar day without trading, not only weekends.
    closed = pd.date_range(df["Date"].min(), df["Date"].max()).difference(df["Date"])
    fig.update_xaxes(rangebreaks=[dict(values=closed.strftime("%Y-%m-%d").tolist())])
    return _style(fig, 620)


def accuracy(df: pd.DataFrame, t) -> go.Figure:
    # Days with a handful of results would swing between 0% and 100%.
    df = df[df["directional"] >= 100].sort_values("target_date")
    daily = df["correct"] / df["directional"] * 100
    rolling = df["correct"].rolling(20, min_periods=5).sum() / df["directional"].rolling(20, min_periods=5).sum() * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["target_date"], y=daily, mode="markers", name=t("daily"),
                             marker=dict(color="#b9bec6", size=8), hovertemplate="%{y:.1f}%"))
    fig.add_trace(go.Scatter(x=df["target_date"], y=rolling, name=t("rolling20"),
                             line=dict(color=BLUE, width=2), hovertemplate="%{y:.1f}%"))
    fig.add_hline(y=50, line=dict(color=MUTED, width=1, dash="dot"), annotation_text=t("coin_flip"),
                  annotation_position="bottom left")
    fig.update_yaxes(ticksuffix="%", range=[0, 100])
    return _style(fig, 320)


def backtest(df: pd.DataFrame, t) -> go.Figure:
    fig = go.Figure()
    for col, name, color in (("cum_gross", "bt_gross", BLUE), ("cum_net", "bt_net", ORANGE), ("cum_market", "bt_market", "#8a9099")):
        fig.add_trace(go.Scatter(x=df["Date"], y=df[col] * 100, name=t(name), line=dict(color=color, width=2),
                                 hovertemplate="%{y:.1f}%"))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_yaxes(ticksuffix="%")
    return _style(fig, 340)
