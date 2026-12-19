import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

st.set_page_config(
    page_title="FX AI Pro | 外汇智能分析终端",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- 样式微调 ---
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
        .disclaimer-box {
            background: rgba(245, 158, 11, 0.10);
            border-left: 4px solid #f59e0b;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            font-size: 0.88rem;
            color: #fde68a;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

PAIRS = {
    "EUR/USD (欧元/美元)": "EURUSD=X",
    "USD/JPY (美元/日元)": "JPY=X",
    "GBP/USD (英镑/美元)": "GBPUSD=X",
    "AUD/USD (澳元/美元)": "AUDUSD=X",
    "USD/CHF (美元/瑞郎)": "CHF=X",
    "XAU/USD (现货黄金)": "GC=F",
    "BTC/USD (比特币)": "BTC-USD",
}

PERIOD_INTERVAL_MAP = {
    "5d": ["15m", "1h"],
    "1mo": ["1h", "1d"],
    "3mo": ["1d", "1wk"],
    "6mo": ["1d", "1wk"],
    "1y": ["1d", "1wk"],
}


@st.cache_data(ttl=300, show_spinner=False)
def load_market_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf_download_safe(ticker, period, interval)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    return df


def yf_download_safe(ticker: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    try:
        return yf.download(
            tickers=ticker,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception:
        return pd.DataFrame()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]

    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - (100 / (1 + rs))

    # MACD(12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    # ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.rolling(14).mean()

    # 近期支撑/阻力（20根）
    out["RES_20"] = high.rolling(20).max()
    out["SUP_20"] = low.rolling(20).min()
    return out


def rule_based_brief(pair_label: str, df: pd.DataFrame, macro_note: str) -> str:
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last
    price = float(last["Close"])
    chg_pct = ((price - float(prev["Close"])) / float(prev["Close"])) * 100 if float(prev["Close"]) else 0.0
    rsi = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0
    ema20 = float(last["EMA20"]) if pd.notna(last["EMA20"]) else price
    ema50 = float(last["EMA50"]) if pd.notna(last["EMA50"]) else price
    macd = float(last["MACD"]) if pd.notna(last["MACD"]) else 0.0
    sig = float(last["MACD_SIGNAL"]) if pd.notna(last["MACD_SIGNAL"]) else 0.0
    atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else 0.0
    sup = float(last["SUP_20"]) if pd.notna(last["SUP_20"]) else float(df["Low"].min())
    res = float(last["RES_20"]) if pd.notna(last["RES_20"]) else float(df["High"].max())

    if price > ema20 > ema50 and macd >= sig:
        bias = "偏多震荡（顺势看多为主，防冲高回落）"
    elif price < ema20 < ema50 and macd <= sig:
        bias = "偏空震荡（顺势反弹承压为主，防急跌反抽）"
    else:
        bias = "多空交织 / 区间整理（等待突破确认）"

    rsi_state = "超买（>70）" if rsi > 70 else ("超卖（<30）" if rsi < 30 else "中性区间")

    return f"""### 量化研判摘要 — {pair_label}
- **结构倾向**：{bias}
- **最新报价**：`{price:.5f}`（较前一根 `{chg_pct:+.2f}%`）
- **动量与均线**：RSI(14) 为 `{rsi:.1f}`（{rsi_state}）；MACD 与信号线差值 `{(macd - sig):+.5f}`。
- **关键价位参考**：支撑 `{sup:.5f}` ｜ 阻力 `{res:.5f}` ｜ 单根 ATR(14) 波幅约 `{atr:.5f}`。
- **宏观/事件提示**：{macro_note.strip() if macro_note.strip() else "未填写额外事件；交易前仍需核对 CPI、非农、央行利率决议与流动性时段。"}
- **执行建议**：若在关键位附近交易，建议以结构破位+止损单控制单笔风险，避免在数据公布前重仓追单。"""


def call_openai_compatible_llm(
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.25,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是严谨的外汇与宏观量化分析助手。只基于提供的指标与用户输入做结构化推演，"
                    "明确列出多空情景、失效条件与风险控制，不给确定性喊单。"
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


# --- 顶部标题 ---
st.title("📊 FX AI Pro — 外汇量化与 AI 分析终端")
st.markdown(
    '<div class="disclaimer-box">⚠️ <b>风险提示</b>：本工具仅作行情可视化与量化/AI 辅助研判，不构成投资建议或收益承诺。杠杆外汇波动剧烈，请务必做好仓位与止损管理。</div>',
    unsafe_allow_html=True,
)

# --- 侧边栏参数 ---
with st.sidebar:
    st.header("交易对与周期")
    pair_label = st.selectbox("品种", list(PAIRS.keys()), index=0)
    ticker = PAIRS[pair_label]
    period = st.selectbox("回看周期", list(PERIOD_INTERVAL_MAP.keys()), index=2)
    interval = st.selectbox("K 线周期", PERIOD_INTERVAL_MAP[period], index=len(PERIOD_INTERVAL_MAP[period]) - 1)

    st.divider()
    st.header("AI 模型设置（可选）")
    default_key = os.getenv("OPENAI_API_KEY", "")
    api_key = st.text_input("API Key", value=default_key, type="password", help="留空则自动使用本地量化规则引擎")
    base_url = st.text_input("Base URL", value="https://api.openai.com/v1")
    model_name = st.text_input("模型名称", value="gpt-4o-mini")
    macro_note = st.text_area(
        "补充宏观/事件背景",
        placeholder="例如：今晚有美国 CPI；欧央行官员偏鹰；美元指数承压。",
        height=90,
    )

# --- 主区快捷栏（方便手机直接调参） ---
c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
with c1:
    pair_label = st.selectbox("快速切换品种", list(PAIRS.keys()), index=list(PAIRS.keys()).index(pair_label), label_visibility="collapsed")
    ticker = PAIRS[pair_label]
with c2:
    show_ema = st.toggle("EMA 20/50", value=True)
with c3:
    show_sr = st.toggle("支撑/阻力", value=True)
with c4:
    run_ai = st.button("生成 AI 研报", type="primary", use_container_width=True)

raw_df = load_market_data(ticker, period, interval)
if raw_df.empty or len(raw_df) < 25:
    st.error("未能获取足够的行情数据，请切换周期或稍后重试。")
    st.stop()

df = compute_indicators(raw_df)
last = df.iloc[-1]
prev = df.iloc[-2]

# --- KPI 卡片 ---
price = float(last["Close"])
delta_abs = price - float(prev["Close"])
delta_pct = (delta_abs / float(prev["Close"])) * 100 if float(prev["Close"]) else 0.0
rsi_val = float(last["RSI14"]) if pd.notna(last["RSI14"]) else np.nan
atr_val = float(last["ATR14"]) if pd.notna(last["ATR14"]) else np.nan

m1, m2, m3, m4 = st.columns(4)
m1.metric("最新价格", f"{price:.5f}", f"{delta_abs:+.5f} ({delta_pct:+.2f}%)")
m2.metric("RSI (14)", f"{rsi_val:.1f}" if pd.notna(rsi_val) else "N/A")
m3.metric("ATR (14)", f"{atr_val:.5f}" if pd.notna(atr_val) else "N/A")
m4.metric("20 周期区间", f"{last['SUP_20']:.4f} ~ {last['RES_20']:.4f}")

# --- 分页内容 ---
tab_chart, tab_ai, tab_data = st.tabs(["📈 多指标图表", "🤖 AI 深度推演", "📋 近期数据"])

with tab_chart:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.21, 0.21],
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="K线",
        ),
        row=1,
        col=1,
    )
    if show_ema:
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA20"], name="EMA20", line=dict(width=1.4)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"], name="EMA50", line=dict(width=1.4)), row=1, col=1)
    if show_sr:
        fig.add_hline(y=float(last["RES_20"]), line_dash="dot", line_color="#f87171", row=1, col=1)
        fig.add_hline(y=float(last["SUP_20"]), line_dash="dot", line_color="#34d399", row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["RSI14"], name="RSI(14)", line=dict(width=1.5)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#f87171", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#34d399", row=2, col=1)

    fig.add_trace(go.Bar(x=df.index, y=df["MACD_HIST"], name="MACD柱"), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(width=1.3)), row=3, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_SIGNAL"], name="Signal", line=dict(width=1.3)), row=3, col=1)

    fig.update_layout(
        height=680,
        xaxis_rangeslider_visible=False,
        margin=dict(l=8, r=8, t=20, b=8),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_ai:
    fallback_report = rule_based_brief(pair_label, df, macro_note)
    if run_ai or "ai_report" not in st.session_state:
        if api_key.strip():
            recent_tail = df[["Open", "High", "Low", "Close", "RSI14", "MACD", "MACD_SIGNAL"]].tail(8).round(5).to_string()
            prompt = (
                f"品种：{pair_label} ({ticker})，周期：{period} / {interval}\n"
                f"补充背景：{macro_note or '无'}\n"
                f"近期数据：\n{recent_tail}\n\n"
                "请输出：1) 核心倾向与置信度 2) 看多/看空触发条件 3) 止损与失效位 4) 风险提示。"
            )
            try:
                with st.spinner("正在调用 AI 模型生成研报..."):
                    st.session_state["ai_report"] = call_openai_compatible_llm(
                        api_key.strip(), base_url.strip(), model_name.strip(), prompt
                    )
            except Exception as exc:
                st.warning(f"LLM 请求失败（{exc}），已自动切换至本地量化规则引擎：")
                st.session_state["ai_report"] = fallback_report
        else:
            st.session_state["ai_report"] = fallback_report

    st.markdown(st.session_state["ai_report"])

with tab_data:
    st.dataframe(df.tail(30).sort_index(ascending=False).round(5), use_container_width=True)
