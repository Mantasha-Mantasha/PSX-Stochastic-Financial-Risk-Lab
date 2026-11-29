from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
import json
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

APP_DIR = Path(__file__).resolve().parent
DEFAULT_LONG = APP_DIR / "data" / "fertilizer_prices_long.csv"
DEFAULT_WIDE = APP_DIR / "data" / "adjusted_close_wide_common_dates.csv"

NAVY = "#0B1730"
BLUE = "#1D4ED8"
MID_BLUE = "#2563EB"
PALE_BLUE = "#DBEAFE"
INK = "#172554"
MUTED = "#64748B"
BG = "#F4F7FB"
# Streamlit reports the active appearance selected by the viewer.
try:
    ACTIVE_THEME = st.context.theme.type
except Exception:
    ACTIVE_THEME = "light"
IS_DARK = ACTIVE_THEME == "dark"
PLOTLY_TEMPLATE = "plotly_dark" if IS_DARK else "plotly_white"
PAGE_BG = "#0B1220" if IS_DARK else "#F4F7FB"
CARD_BG = "#111C2E" if IS_DARK else "#FFFFFF"
TEXT = "#E5E7EB" if IS_DARK else "#172554"
MUTED_TEXT = "#B6C2D2" if IS_DARK else "#64748B"
BORDER = "#334155" if IS_DARK else "#DCE5F1"

st.set_page_config(
    page_title="PSX Stochastic Financial Risk Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      .stApp {{ background: {PAGE_BG}; color: {TEXT}; }}
      [data-testid="stHeader"] {{ background: transparent; }}
      .block-container {{ padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1450px; }}
      .hero {{
        background: linear-gradient(120deg, {NAVY}, #173B70);
        color: #FFFFFF; padding: 1.45rem 1.7rem; border-radius: 18px;
        margin-bottom: 1.1rem; box-shadow: 0 8px 24px rgba(11,23,48,.20);
      }}
      .hero h1 {{ color: #FFFFFF !important; font-size: 1.85rem; margin: 0 0 .25rem 0; }}
      .hero p {{ color: #D8E6FA !important; margin: 0; font-size: .96rem; }}
      .metric-card {{ background: {CARD_BG}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 14px; padding: .95rem 1rem; min-height: 94px; }}
      .metric-label {{ color: {MUTED_TEXT} !important; font-size: .78rem; }}
      .metric-value {{ color: {TEXT} !important; font-size: 1.45rem; font-weight: 750; margin-top: .2rem; }}
      .section-note {{ color: {MUTED_TEXT} !important; font-size: .9rem; }}
      div[data-testid="stMetric"] {{ background: {CARD_BG}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 12px; padding: 12px 14px; }}
      div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"], div[data-testid="stMarkdownContainer"] p, label, .stCaption {{ color: {TEXT}; }}
      .stButton > button, .stDownloadButton > button {{ border-radius: 9px; border: 1px solid {MID_BLUE}; font-weight: 650; }}
      h1, h2, h3, h4 {{ color: {TEXT} !important; }}
      [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; }}
      /* Keep controls, metrics and charts within narrow phone screens. */
      [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; gap: .75rem; }}
      [data-testid="stHorizontalBlock"] > [data-testid="column"] {{ min-width: min(100%, 220px); flex: 1 1 220px; }}
      [data-testid="stPlotlyChart"] {{ width: 100%; min-width: 0; }}
      .stSelectbox, .stMultiSelect, .stSlider, .stNumberInput, .stRadio {{ min-width: 0; }}
      @media (max-width: 768px) {{
        .block-container {{ padding: .75rem .8rem 1.5rem .8rem; }}
        .hero {{ padding: 1rem 1.05rem; border-radius: 13px; }}
        .hero h1 {{ font-size: 1.35rem; line-height: 1.25; }}
        .hero p {{ font-size: .84rem; line-height: 1.45; }}
        h1 {{ font-size: 1.45rem !important; }}
        h2 {{ font-size: 1.25rem !important; }}
        h3 {{ font-size: 1.08rem !important; }}
        [data-testid="stMetric"] {{ padding: .65rem .7rem; }}
        [data-testid="stMetricValue"] {{ font-size: 1.15rem !important; }}
        [data-testid="stMetricLabel"] {{ font-size: .78rem !important; }}
        [data-testid="stPlotlyChart"] {{ overflow: hidden; }}
        [data-testid="stDataFrame"] {{ max-width: 100%; overflow-x: auto; }}
        .stDownloadButton button, .stButton button {{ width: 100%; white-space: normal; }}
      }}
      @media (max-width: 420px) {{
        .block-container {{ padding-left: .55rem; padding-right: .55rem; }}
        .hero h1 {{ font-size: 1.2rem; }}
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {{ flex-basis: 100%; }}
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

def normalize_column_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")

def prepare_long_frame(df: pd.DataFrame, ticker_hint: str | None = None) -> pd.DataFrame:
    """Normalize a company CSV or combined long-format CSV."""
    x = df.copy()
    x.columns = [normalize_column_name(c) for c in x.columns]
    aliases = {
        "timestamp": "date", "trading_date": "date",
        "adj_close": "close_adjusted", "adjusted_close": "close_adjusted",
        "close_adj": "close_adjusted", "close": "close_adjusted",
        "symbol": "company", "ticker": "company", "stock": "company",
        "vol": "volume",
    }
    x = x.rename(columns={c: aliases[c] for c in x.columns if c in aliases})

    if "date" not in x.columns:
        raise ValueError("A date column is required (for example: date or Date).")
    if "close_adjusted" not in x.columns:
        raise ValueError("A closing-price column is required (close_adjusted, adjusted_close, adj_close or close).")

    x["date"] = pd.to_datetime(x["date"], errors="coerce")
    x["close_adjusted"] = pd.to_numeric(x["close_adjusted"], errors="coerce")

    if "company" not in x.columns:
        if not ticker_hint:
            ticker_hint = "STOCK_1"
        x["company"] = ticker_hint
    else:
        x["company"] = x["company"].astype(str).str.strip().str.upper()
        if ticker_hint and (x["company"].isna().all() or (x["company"] == "").all()):
            x["company"] = ticker_hint

    for c in ["open", "high", "low", "volume"]:
        if c in x.columns:
            x[c] = pd.to_numeric(x[c], errors="coerce")
        else:
            x[c] = np.nan

    x = x.dropna(subset=["date", "close_adjusted"])
    x = x[(x["close_adjusted"] > 0) & x["company"].notna()]
    x["company"] = x["company"].replace({"": "STOCK_1"})
    x = x.sort_values(["company", "date"]).drop_duplicates(["company", "date"], keep="last")
    if x.empty:
        raise ValueError("No usable rows found after parsing dates and closing prices.")
    return x[["date", "company", "open", "high", "low", "close_adjusted", "volume"]]

def load_uploaded_files(files) -> pd.DataFrame:
    chunks = []
    for f in files:
        hint = Path(f.name).stem.upper()
        raw = pd.read_csv(f)
        chunks.append(prepare_long_frame(raw, hint))
    return pd.concat(chunks, ignore_index=True).sort_values(["date", "company"])

def wide_prices_from_long(long_df: pd.DataFrame) -> pd.DataFrame:
    wide = long_df.pivot_table(index="date", columns="company", values="close_adjusted", aggfunc="last")
    return wide.sort_index()

def filter_period(wide: pd.DataFrame, period: str) -> pd.DataFrame:
    if wide.empty:
        return wide
    end = wide.index.max()
    days = {"1 year": 365, "2 years": 730, "5 years": 1825, "All available": None}[period]
    if days is None:
        return wide.copy()
    start = end - pd.Timedelta(days=days)
    return wide.loc[wide.index >= start].copy()

def estimate_parameters(prices: pd.DataFrame):
    returns = np.log(prices / prices.shift(1)).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(returns) < 30:
        raise ValueError("At least 31 common daily price observations are recommended for estimation.")
    sigma = returns.std(ddof=1) * np.sqrt(252)
    mu = returns.mean() * 252 + 0.5 * sigma.pow(2)
    corr = returns.corr()
    cov = returns.cov() * 252
    return returns, mu, sigma, corr, cov

def stable_cholesky(corr: np.ndarray) -> np.ndarray:
    corr = np.asarray(corr, dtype=float)
    corr = (corr + corr.T) / 2
    vals, vecs = np.linalg.eigh(corr)
    vals = np.clip(vals, 1e-10, None)
    psd = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(psd))
    psd = psd / np.outer(d, d)
    try:
        return np.linalg.cholesky(psd)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(psd + np.eye(len(psd)) * 1e-8)

def simulate_correlated_gbm(prices: pd.DataFrame, mu: pd.Series, sigma: pd.Series,
                            corr: pd.DataFrame, horizon_days: int, n_sims: int,
                            seed: int = 42):
    tickers = list(prices.columns)
    n_assets = len(tickers)
    dt = 1 / 252
    s0 = prices.iloc[-1].to_numpy(dtype=float)
    mus = mu.reindex(tickers).to_numpy(dtype=float)
    sigmas = sigma.reindex(tickers).to_numpy(dtype=float)
    chol = stable_cholesky(corr.reindex(index=tickers, columns=tickers).to_numpy())
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((horizon_days, n_sims, n_assets))
    z_corr = z @ chol.T
    increments = (mus - 0.5 * sigmas**2)[None, None, :] * dt + sigmas[None, None, :] * np.sqrt(dt) * z_corr
    log_paths = np.cumsum(increments, axis=0)
    paths = np.empty((horizon_days + 1, n_sims, n_assets), dtype=float)
    paths[0, :, :] = s0[None, :]
    paths[1:, :, :] = s0[None, None, :] * np.exp(log_paths)
    return paths

def portfolio_metrics(paths, tickers, weights, initial_investment, confidence):
    terminal = paths[-1, :, :]
    initial_prices = paths[0, 0, :]
    asset_growth = terminal / initial_prices[None, :]
    portfolio_growth = asset_growth @ np.asarray(weights, dtype=float)
    terminal_values = initial_investment * portfolio_growth
    pnl = terminal_values - initial_investment
    loss = -pnl
    alpha = 1 - confidence
    var = float(np.quantile(loss, confidence))
    tail = loss[loss >= var]
    es = float(tail.mean()) if len(tail) else var
    return terminal_values, pnl, var, es

def make_pdf_report(summary: dict, data_summary: dict, parameter_table: pd.DataFrame,
                    weights_table: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=17*mm, bottomMargin=17*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], textColor=colors.HexColor(NAVY),
                              alignment=TA_CENTER, fontSize=19, leading=24, spaceAfter=8))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], textColor=colors.HexColor("#52627A"),
                              alignment=TA_CENTER, fontSize=9, leading=13))
    styles.add(ParagraphStyle(name="SectionBlue", parent=styles["Heading2"],
                              textColor=colors.HexColor(BLUE), spaceBefore=12, spaceAfter=6))
    story = [
        Paragraph("PSX STOCHASTIC FINANCIAL RISK LAB", styles["CoverTitle"]),
        Paragraph("Project Progress & Analysis Report", styles["Sub"]),
        Spacer(1, 8*mm),
        Paragraph("1. Dataset and scope", styles["SectionBlue"]),
        Paragraph(
            f"Companies: {', '.join(data_summary['companies'])}<br/>"
            f"Date range: {data_summary['start']} to {data_summary['end']}<br/>"
            f"Common daily observations: {data_summary['observations']}<br/>"
            f"Analysis generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["BodyText"]),
        Paragraph("2. Methodology", styles["SectionBlue"]),
        Paragraph(
            "Daily continuously compounded returns are calculated as ln(Pt/Pt-1). "
            "Annualized volatility uses the square-root-of-time convention with 252 trading days. "
            "Annual drift is estimated as 252 times the mean daily log return plus one-half annualized "
            "variance. Correlated Geometric Brownian Motion paths are generated using a Cholesky-based "
            "correlation adjustment and Monte Carlo random numbers. Portfolio risk is summarized using "
            "Value at Risk (VaR) and Expected Shortfall (ES).",
            styles["BodyText"]),
        Paragraph("3. Simulation and portfolio results", styles["SectionBlue"]),
        Paragraph(
            f"Simulation horizon: {summary['horizon']} trading days<br/>"
            f"Simulation paths: {summary['simulations']:,}<br/>"
            f"Initial portfolio value: PKR {summary['investment']:,.2f}<br/>"
            f"Confidence level: {summary['confidence']:.0%}<br/>"
            f"Estimated VaR: PKR {summary['var']:,.2f}<br/>"
            f"Estimated Expected Shortfall: PKR {summary['es']:,.2f}<br/>"
            f"Median terminal portfolio value: PKR {summary['median_terminal']:,.2f}",
            styles["BodyText"]),
        Paragraph("4. Estimated annual parameters", styles["SectionBlue"]),
    ]
    p_data = [["Company", "Annual drift", "Annual volatility"]]
    for _, r in parameter_table.iterrows():
        p_data.append([str(r["Company"]), f"{r['Annual drift']:.2%}", f"{r['Annual volatility']:.2%}"])
    t = Table(p_data, hAlign="LEFT", colWidths=[45*mm, 55*mm, 55*mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor(NAVY)),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#D7E0EC")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F1F5FB")]),
        ("PADDING", (0,0), (-1,-1), 7),
    ]))
    story += [t, Paragraph("5. Portfolio weights", styles["SectionBlue"])]
    w_data = [["Company", "Weight"]] + [[r["Company"], f"{r['Weight']:.2%}"] for _, r in weights_table.iterrows()]
    wt = Table(w_data, hAlign="LEFT", colWidths=[70*mm, 70*mm])
    wt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor(NAVY)),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#D7E0EC")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F1F5FB")]),
        ("PADDING", (0,0), (-1,-1), 7),
    ]))
    story += [
        wt,
        Paragraph("6. Interpretation and limitations", styles["SectionBlue"]),
        Paragraph(
            "The simulated paths are hypothetical scenarios generated under the selected GBM assumptions; "
            "they are not price forecasts or investment recommendations. Standard GBM assumes constant "
            "drift and volatility and normally distributed innovations. It does not fully represent jumps, "
            "changing market regimes, liquidity constraints, transaction costs, taxes, or all corporate actions. "
            "Historical adjusted prices and the data source should be independently checked before academic "
            "or professional reliance. VaR and ES are model-dependent estimates, not guaranteed loss limits.",
            styles["BodyText"]),
        Spacer(1, 5*mm),
        Paragraph("Generated by PSX Stochastic Financial Risk Lab", styles["Sub"]),
    ]
    doc.build(story)
    return buffer.getvalue()

def build_results_zip(long_df, prices, returns, paths, tickers, weights, terminal_values,
                      summary, parameter_table, corr):
    mem = BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("processed_uploaded_or_selected_data.csv", long_df.to_csv(index=False))
        z.writestr("adjusted_close_price_matrix.csv", prices.to_csv())
        z.writestr("daily_log_returns.csv", returns.to_csv())
        terminal_df = pd.DataFrame(paths[-1, :, :], columns=tickers)
        terminal_df.insert(0, "simulation_id", np.arange(1, len(terminal_df)+1))
        z.writestr("simulated_terminal_stock_prices.csv", terminal_df.to_csv(index=False))
        z.writestr("portfolio_terminal_values.csv", pd.DataFrame({"simulation_id": np.arange(1, len(terminal_values)+1),
                                                                  "terminal_portfolio_value_PKR": terminal_values}).to_csv(index=False))
        z.writestr("correlation_matrix.csv", corr.to_csv())
        z.writestr("summary.json", json.dumps(summary, indent=2))
        z.writestr("annual_parameters.csv", parameter_table.to_csv(index=False))
    return mem.getvalue()

st.markdown(
    """
    <div class="hero">
      <h1>PSX Stochastic Financial Risk Lab</h1>
      <p>Stochastic calculus · Geometric Brownian Motion · Monte Carlo simulation · Portfolio risk analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Analysis controls")
    data_mode = st.radio("Choose data source", ["Default fertilizer dataset", "Upload your own CSV data"])
    st.caption("Uploaded files are processed for this app session and are not intentionally saved to the repository.")
    period = st.selectbox("Historical estimation period", ["1 year", "2 years", "5 years", "All available"], index=0)
    horizon = st.slider("Simulation horizon (trading days)", 21, 252, 90, 1)
    n_sims = st.select_slider("Monte Carlo paths", options=[500, 1000, 2000, 3000, 5000], value=2000)
    confidence = st.selectbox("Risk confidence level", [0.95, 0.99], format_func=lambda x: f"{x:.0%}", index=0)
    investment = st.number_input("Initial portfolio investment (PKR)", min_value=1000.0, max_value=1_000_000_000.0,
                                 value=1_000_000.0, step=50_000.0)
    seed = st.number_input("Random seed (reproducibility)", min_value=0, max_value=999999, value=42, step=1)

try:
    if data_mode == "Default fertilizer dataset":
        if not DEFAULT_LONG.exists():
            st.error("Default dataset is missing. Ensure data/fertilizer_prices_long.csv is included in the repository.")
            st.stop()
        source_long = pd.read_csv(DEFAULT_LONG)
        source_long = prepare_long_frame(source_long)
        data_label = "Default PSX fertilizer dataset"
    else:
        uploads = st.file_uploader(
            "Upload one or more company CSV files",
            type=["csv"],
            accept_multiple_files=True,
            help="Each file should contain a date column and a closing-price column. Filename is used as the company ticker if no company column exists.",
        )
        st.info("Accepted columns include Date, Open, High, Low, Close / Adjusted Close, Volume. You can upload separate company CSVs or a combined long-format CSV with a company/ticker column.")
        if not uploads:
            st.warning("Upload at least one CSV file to begin custom analysis.")
            st.stop()
        source_long = load_uploaded_files(uploads)
        data_label = "User-uploaded custom dataset"

    all_prices = wide_prices_from_long(source_long)
    available_tickers = list(all_prices.columns.astype(str))
    if len(available_tickers) < 1:
        st.error("No companies with usable adjusted closing prices were found.")
        st.stop()

    st.subheader("1. Dataset selection and validation")
    a, b, c, d = st.columns(4)
    a.metric("Companies detected", len(available_tickers))
    b.metric("Available observations", f"{len(all_prices):,}")
    c.metric("First date", str(all_prices.index.min().date()))
    d.metric("Last date", str(all_prices.index.max().date()))
    with st.expander("View data quality and available companies", expanded=False):
        st.write("Companies:", ", ".join(available_tickers))
        st.write("Missing adjusted-close values by company:")
        st.dataframe(all_prices.isna().sum().rename("Missing values").to_frame(), use_container_width=True)
        st.dataframe(source_long.head(12), use_container_width=True)

    selected = st.multiselect("Select companies for analysis", available_tickers, default=available_tickers)
    if not selected:
        st.warning("Select at least one company.")
        st.stop()
    selected_long = source_long[source_long["company"].isin(selected)].copy()
    selected_wide_all = wide_prices_from_long(selected_long)[selected]
    selected_wide_all = filter_period(selected_wide_all, period)
    prices = selected_wide_all.dropna(how="any")
    if len(prices) < 31:
        st.error("After aligning selected companies to common dates and applying the period filter, fewer than 31 observations remain. Select more companies with overlapping data or a longer period.")
        st.stop()

    returns, mu, sigma, corr, cov = estimate_parameters(prices)
    st.subheader("2. Historical market analysis")
    st.markdown(f'<p class="section-note">Source: {data_label}. Calculations use adjusted closing prices on common trading dates.</p>', unsafe_allow_html=True)

    price_fig = px.line(prices, x=prices.index, y=prices.columns, title="Adjusted closing prices",
                        labels={"value": "Adjusted close (PKR)", "date": "Date", "variable": "Company"})
    price_fig.update_layout(template=PLOTLY_TEMPLATE, legend_title="Company", height=420,
                            title_font_color=TEXT, colorway=[BLUE, "#0F766E", "#7C3AED", "#D97706", "#DB2777"])
    st.plotly_chart(price_fig, use_container_width=True, config={"responsive": True, "displayModeBar": False})

    p1, p2 = st.columns(2)
    with p1:
        ret_fig = px.line(returns, x=returns.index, y=returns.columns, title="Daily log returns",
                          labels={"value": "Log return", "date": "Date", "variable": "Company"})
        ret_fig.update_layout(template=PLOTLY_TEMPLATE, height=350, colorway=[BLUE, "#0F766E", "#7C3AED", "#D97706"])
        st.plotly_chart(ret_fig, use_container_width=True, config={"responsive": True, "displayModeBar": False})
    with p2:
        corr_fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", zmin=-1, zmax=1,
                             title="Return correlation matrix")
        corr_fig.update_layout(template=PLOTLY_TEMPLATE, height=350)
        st.plotly_chart(corr_fig, use_container_width=True, config={"responsive": True, "displayModeBar": False})

    parameter_table = pd.DataFrame({
        "Company": selected,
        "Annual drift": [float(mu[t]) for t in selected],
        "Annual volatility": [float(sigma[t]) for t in selected],
    })
    st.markdown("**Estimated annual parameters**")
    st.dataframe(parameter_table.style.format({"Annual drift": "{:.2%}", "Annual volatility": "{:.2%}"}),
                 use_container_width=True, hide_index=True)

    st.subheader("3. Portfolio construction")
    st.caption("Choose weights. They are normalized to sum to 100% if their total differs slightly.")
    use_custom_weights = st.checkbox("Set custom portfolio weights", value=False)
    if use_custom_weights:
        raw_weights = {}
        cols = st.columns(min(4, len(selected)))
        for i, ticker in enumerate(selected):
            with cols[i % len(cols)]:
                raw_weights[ticker] = st.slider(f"{ticker} weight", 0, 100, int(100/len(selected)), 1)
        if sum(raw_weights.values()) <= 0:
            st.error("At least one portfolio weight must be greater than zero.")
            st.stop()
        weights = np.array([raw_weights[t] for t in selected], dtype=float)
        weights = weights / weights.sum()
    else:
        weights = np.repeat(1 / len(selected), len(selected))
    weights_table = pd.DataFrame({"Company": selected, "Weight": weights})
    st.dataframe(weights_table.style.format({"Weight": "{:.2%}"}), use_container_width=True, hide_index=True)

    st.subheader("4. Correlated Geometric Brownian Motion")
    st.latex(r"dS_t = \mu S_t\,dt + \sigma S_t\,dW_t")
    st.caption("The application estimates drift, volatility and correlation from historical daily log returns, then generates correlated hypothetical price paths.")
    run = st.button("Run Monte Carlo simulation", type="primary", use_container_width=True)
    if run or "simulation_result" in st.session_state:
        if run:
            with st.spinner(f"Generating {n_sims:,} correlated scenarios for {horizon} trading days..."):
                paths = simulate_correlated_gbm(prices, mu, sigma, corr, int(horizon), int(n_sims), int(seed))
                terminal_values, pnl, var, es = portfolio_metrics(paths, selected, weights, investment, confidence)
                st.session_state["simulation_result"] = {
                    "paths": paths, "terminal_values": terminal_values, "pnl": pnl,
                    "var": var, "es": es, "selected": selected, "weights": weights,
                    "horizon": int(horizon), "n_sims": int(n_sims), "confidence": float(confidence),
                    "investment": float(investment), "seed": int(seed),
                    "prices_index": prices.index.astype(str).tolist(),
                    "data_label": data_label,
                }
        result = st.session_state["simulation_result"]
        # Avoid accidentally using old results with a different selection/settings.
        data_signature = (
            data_label,
            str(prices.index.min().date()),
            str(prices.index.max().date()),
            tuple(np.round(prices.iloc[-1].to_numpy(dtype=float), 8)),
            int(len(prices)),
        )
        settings_key = (data_signature, tuple(selected), int(horizon), int(n_sims),
                        float(confidence), float(investment), int(seed), tuple(np.round(weights, 8)))
        if st.session_state.get("settings_key") != settings_key:
            if run:
                st.session_state["settings_key"] = settings_key
            else:
                st.info("Settings have changed since the last simulation. Click Run Monte Carlo simulation to refresh the results.")
                st.stop()

        paths = result["paths"]
        terminal_values = result["terminal_values"]
        pnl = result["pnl"]
        var = result["var"]
        es = result["es"]
        median_terminal = float(np.median(terminal_values))
        st.subheader("5. Simulation and portfolio risk results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Median terminal value", f"PKR {median_terminal:,.0f}")
        m2.metric(f"VaR ({confidence:.0%})", f"PKR {var:,.0f}")
        m3.metric(f"Expected Shortfall ({confidence:.0%})", f"PKR {es:,.0f}")
        m4.metric("Simulated paths", f"{len(terminal_values):,}")

        path_fig = go.Figure()
        time_axis = np.arange(paths.shape[0])
        for j, ticker in enumerate(selected):
            # Plot a subset of paths for readability.
            for k in range(min(35, paths.shape[1])):
                path_fig.add_trace(go.Scatter(x=time_axis, y=paths[:, k, j], mode="lines",
                                              line=dict(width=0.7), opacity=0.22,
                                              name=ticker, legendgroup=ticker,
                                              showlegend=(k == 0)))
        path_fig.update_layout(title="Example simulated GBM price paths", xaxis_title="Trading day",
                               yaxis_title="Simulated price (PKR)", template=PLOTLY_TEMPLATE, height=430,
                               title_font_color=TEXT)
        st.plotly_chart(path_fig, use_container_width=True, config={"responsive": True, "displayModeBar": False})

        hist_fig = px.histogram(x=terminal_values, nbins=55, title="Simulated terminal portfolio value distribution",
                                labels={"x": "Terminal portfolio value (PKR)", "count": "Scenario count"})
        hist_fig.add_vline(x=investment-var, line_dash="dash", line_color="#DC2626",
                           annotation_text=f"VaR threshold ≈ PKR {investment-var:,.0f}")
        hist_fig.update_layout(template=PLOTLY_TEMPLATE, height=380, title_font_color=TEXT)
        st.plotly_chart(hist_fig, use_container_width=True, config={"responsive": True, "displayModeBar": False})

        summary = {
            "data_source": data_label,
            "companies": selected,
            "date_start": str(prices.index.min().date()),
            "date_end": str(prices.index.max().date()),
            "historical_common_observations": int(len(prices)),
            "horizon_trading_days": int(horizon),
            "simulation_paths": int(n_sims),
            "confidence": float(confidence),
            "initial_investment_PKR": float(investment),
            "VaR_PKR": float(var),
            "Expected_Shortfall_PKR": float(es),
            "median_terminal_portfolio_value_PKR": median_terminal,
            "portfolio_weights": {t: float(w) for t, w in zip(selected, weights)},
            "random_seed": int(seed),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            # Aliases used by the PDF report builder
            "horizon": int(horizon),
            "simulations": int(n_sims),
            "investment": float(investment),
            "var": float(var),
            "es": float(es),
            "median_terminal": median_terminal,
        }
        data_summary = {
            "companies": selected,
            "start": str(prices.index.min().date()),
            "end": str(prices.index.max().date()),
            "observations": int(len(prices)),
        }
        pdf_bytes = make_pdf_report(summary, data_summary, parameter_table, weights_table)
        zip_bytes = build_results_zip(selected_long, prices, returns, paths, selected, weights,
                                      terminal_values, summary, parameter_table, corr)

        st.subheader("6. Download your analysis")
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button("Download PDF report", data=pdf_bytes,
                               file_name="PSX_Stochastic_Analysis_Report.pdf",
                               mime="application/pdf", use_container_width=True)
        with dl2:
            st.download_button("Download results ZIP", data=zip_bytes,
                               file_name="PSX_Stochastic_Analysis_Results.zip",
                               mime="application/zip", use_container_width=True)
        with dl3:
            st.download_button("Download summary CSV", data=pd.DataFrame([summary]).to_csv(index=False),
                               file_name="PSX_Analysis_Summary.csv",
                               mime="text/csv", use_container_width=True)
        st.success("Analysis completed. Download your report and results package above.")

    st.divider()
    st.subheader("About the model")
    st.markdown(
        """
        **Model assumptions and limitations:** GBM assumes constant drift and volatility over the simulation horizon and normally distributed log-return innovations. It does not explicitly model jumps, regime changes, liquidity, transaction costs, taxes or all corporate actions. Results are hypothetical model scenarios, not guaranteed forecasts or investment advice. Historical data quality and source permissions should be independently checked.
        """
    )
except Exception as exc:
    st.error(f"Unable to process this dataset: {exc}")
    st.info("Check that the CSV contains a valid date column and a positive closing-price column. If you uploaded separate files, each filename is used as its company symbol unless a company/ticker column is present.")
