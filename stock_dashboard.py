"""
Stock Analysis Interactive Dashboard
=====================================
Plotly Dash application with:
  - Login screen (user / pwd), 10-minute session with renewal
  - Monitor tab: CSV upload (cached), tabular ↔ graphical toggle, decomposition + candlestick
  - Projection tab: 7-day point + HDI range forecast
  - Simulation tab: editable data with colour-coded original/modified, retrain, forecast

Reuses core classes from stock_analysis.py:
  DataLoader, TimeSeriesDecomposer, BayesianPredictor, BambiRangePredictor
"""
import io
import time
import base64
import warnings
import traceback

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, dash_table, Input, Output, State, callback, no_update, ctx
import dash_bootstrap_components as dbc

# Import core analysis classes
from stock_analysis import (
    DataLoader, TimeSeriesDecomposer, BayesianPredictor,
    BambiRangePredictor, recursive_apply
)

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════
VALID_USER = "user"
VALID_PASS = "pwd"
SESSION_DURATION_SEC = 600  # 10 minutes
TARGETS = ["close", "volume", "no_of_trades"]
TARGET_LABELS = {"close": "Closing Price", "volume": "Volume", "no_of_trades": "No. of Trades"}

# Color palette
ACCENT       = "#6C63FF"
ACCENT2      = "#00D4AA"
ACCENT3      = "#FF6B6B"
MODIFIED_CLR = "#FFB347"   # Orange for user-modified values
ORIGINAL_CLR = "#e0e0e0"   # Default for original values
BG_DARK      = "#0f0f23"
CARD_BG      = "#1a1a2e"
CARD_BG2     = "#16213e"
TEXT_COLOR    = "#e0e0e0"
BORDER_COLOR = "#2d2d5e"

# ══════════════════════════════════════════════════════════════════════════════
# App initialization
# ══════════════════════════════════════════════════════════════════════════════
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    suppress_callback_exceptions=True,
    title="Stock Analysis Dashboard",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS
# ══════════════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
body {
    background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
    font-family: 'Inter', 'Segoe UI', sans-serif;
    min-height: 100vh;
}
.login-container {
    display: flex; justify-content: center; align-items: center;
    min-height: 100vh;
    background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
}
.login-card {
    background: rgba(26, 26, 46, 0.95);
    border: 1px solid rgba(108, 99, 255, 0.3);
    border-radius: 20px; padding: 50px 40px; width: 420px;
    backdrop-filter: blur(10px);
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5), 0 0 40px rgba(108, 99, 255, 0.1);
}
.login-title {
    text-align: center; font-size: 28px; font-weight: 700;
    background: linear-gradient(90deg, #6C63FF, #00D4AA);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}
.login-subtitle {
    text-align: center; color: #888; font-size: 14px; margin-bottom: 30px;
}
.custom-input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(108, 99, 255, 0.3) !important;
    border-radius: 12px !important; color: #e0e0e0 !important;
    padding: 12px 16px !important; font-size: 15px !important;
}
.custom-input:focus {
    border-color: #6C63FF !important;
    box-shadow: 0 0 15px rgba(108, 99, 255, 0.3) !important;
}
.login-btn {
    width: 100%; padding: 14px; border: none; border-radius: 12px;
    background: linear-gradient(135deg, #6C63FF, #4a47a3);
    color: white; font-size: 16px; font-weight: 600;
    cursor: pointer; transition: all 0.3s ease; margin-top: 10px;
}
.login-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(108, 99, 255, 0.4);
}
.dash-card {
    background: rgba(26, 26, 46, 0.9);
    border: 1px solid rgba(108, 99, 255, 0.15);
    border-radius: 16px; padding: 24px; margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    transition: border-color 0.3s ease;
}
.dash-card:hover { border-color: rgba(108, 99, 255, 0.4); }
.tab-container .nav-link {
    color: #888 !important; border: none !important;
    border-radius: 12px !important; margin: 0 4px;
    padding: 10px 24px !important; font-weight: 500;
    transition: all 0.3s ease;
}
.tab-container .nav-link.active {
    background: linear-gradient(135deg, #6C63FF, #4a47a3) !important;
    color: white !important;
}
.upload-area {
    border: 2px dashed rgba(108, 99, 255, 0.4);
    border-radius: 16px; padding: 40px; text-align: center;
    cursor: pointer; transition: all 0.3s ease;
    background: rgba(108, 99, 255, 0.03);
}
.upload-area:hover {
    border-color: #6C63FF; background: rgba(108, 99, 255, 0.08);
}
.section-title {
    font-size: 18px; font-weight: 600; color: #e0e0e0;
    margin-bottom: 16px; padding-left: 12px;
    border-left: 3px solid #6C63FF;
}
.session-bar {
    display: flex; align-items: center; gap: 12px;
    justify-content: flex-end; flex-wrap: wrap;
}
.renew-btn {
    background: transparent; border: 1px solid #00D4AA;
    color: #00D4AA; border-radius: 8px;
    padding: 3px 12px; font-size: 11px; cursor: pointer;
    transition: all 0.3s ease;
}
.renew-btn:hover {
    background: rgba(0, 212, 170, 0.15);
    box-shadow: 0 0 10px rgba(0, 212, 170, 0.2);
}
"""

# ══════════════════════════════════════════════════════════════════════════════
# Layout helpers
# ══════════════════════════════════════════════════════════════════════════════

def make_login_layout():
    return html.Div(className="login-container", children=[
        html.Div(className="login-card", children=[
            html.Div("📊 Stock Analysis", className="login-title"),
            html.Div("Interactive Bayesian Forecasting Dashboard", className="login-subtitle"),
            dbc.Input(id="login-user", placeholder="Username", type="text",
                      className="custom-input mb-3"),
            dbc.Input(id="login-pass", placeholder="Password", type="password",
                      className="custom-input mb-3"),
            html.Button("Sign In →", id="login-btn", className="login-btn"),
            html.Div(id="login-error", style={"color": ACCENT3, "textAlign": "center",
                                               "marginTop": "15px", "fontSize": "13px"}),
        ])
    ])


def make_dashboard_layout():
    return dbc.Container(fluid=True, style={"padding": "20px 30px"}, children=[
        # Session timer  (fires every 5 seconds)
        dcc.Interval(id="session-timer", interval=5_000, n_intervals=0),

        # Header
        dbc.Row([
            dbc.Col([
                html.H3("📊 Stock Analysis Dashboard",
                         style={"fontWeight": "700", "marginBottom": "4px",
                                "background": "linear-gradient(90deg, #6C63FF, #00D4AA)",
                                "-webkit-background-clip": "text",
                                "-webkit-text-fill-color": "transparent"}),
                html.Span("Bayesian Forecasting & Uncertainty Quantification",
                           style={"color": "#888", "fontSize": "13px"}),
            ], width=6),
            dbc.Col([
                html.Div(className="session-bar", children=[
                    html.Span(id="data-status", children="No data loaded",
                              style={"color": "#888", "fontSize": "12px"}),
                    html.Span("│", style={"color": "#444"}),
                    html.Span("⏱", style={"fontSize": "13px"}),
                    html.Span(id="session-countdown", children="10:00",
                              style={"color": ACCENT2, "fontSize": "12px", "fontWeight": "600",
                                     "fontFamily": "monospace"}),
                    html.Button("Renew", id="renew-session-btn", className="renew-btn"),
                    html.Button("Logout", id="logout-btn",
                                style={"background": "transparent",
                                       "border": f"1px solid {ACCENT3}",
                                       "color": ACCENT3, "borderRadius": "8px",
                                       "padding": "3px 12px", "fontSize": "11px",
                                       "cursor": "pointer"}),
                ]),
            ], width=6),
        ], className="mb-4",
           style={"borderBottom": f"1px solid {BORDER_COLOR}", "paddingBottom": "16px"}),

        # Tabs
        dbc.Tabs(id="main-tabs", active_tab="monitor", className="tab-container mb-4",
                 children=[
                     dbc.Tab(label="📡 Monitor", tab_id="monitor",
                             label_style={"fontSize": "14px"}),
                     dbc.Tab(label="📈 Projection", tab_id="projection",
                             label_style={"fontSize": "14px"}),
                     dbc.Tab(label="🔬 Simulation", tab_id="simulation",
                             label_style={"fontSize": "14px"}),
                 ]),

        html.Div(id="tab-content"),

        # ── Hidden stores ────────────────────────────────────────────
        # CSV cache persists across session renewals (local storage)
        dcc.Store(id="store-df", storage_type="local"),
        dcc.Store(id="store-forecast", storage_type="memory"),
        dcc.Store(id="store-sim-forecast", storage_type="memory"),
        # Stores the original (unmodified) values for diff colouring
        dcc.Store(id="store-sim-original", storage_type="memory"),
        dcc.Loading(id="loading-overlay", type="dot", color=ACCENT,
                    children=html.Div(id="loading-target")),
    ])


def make_monitor_tab():
    return html.Div([
        html.Div(className="dash-card", children=[
            html.Div("Upload NSE Data", className="section-title"),
            dcc.Upload(id="csv-upload", children=html.Div([
                html.Div("📁", style={"fontSize": "36px", "marginBottom": "8px"}),
                html.Div("Drag & drop or click to upload CSV from NSE",
                         style={"color": "#888", "fontSize": "14px"}),
                html.Div("Supported: .csv files", style={"color": "#555", "fontSize": "12px",
                                                          "marginTop": "4px"}),
            ]), className="upload-area", multiple=False),
        ]),
        html.Div(className="dash-card", children=[
            dbc.Row([
                dbc.Col(html.Div("Data View", className="section-title"), width=6),
                dbc.Col(dbc.RadioItems(
                    id="monitor-view-toggle",
                    options=[{"label": "📋 Table", "value": "table"},
                             {"label": "📊 Chart", "value": "chart"}],
                    value="table", inline=True,
                    style={"textAlign": "right"},
                    input_style={"marginRight": "4px"},
                    label_style={"marginRight": "16px", "color": TEXT_COLOR, "fontSize": "13px"},
                ), width=6),
            ]),
            html.Div(id="monitor-content"),
        ]),
    ])


def make_projection_tab():
    return html.Div([
        html.Div(className="dash-card", children=[
            dbc.Row([
                dbc.Col(html.Div("7-Day Bayesian Forecast", className="section-title"), width=6),
                dbc.Col(dbc.Button("🚀 Generate Forecast", id="btn-run-forecast",
                                   color="primary", size="sm",
                                   style={"borderRadius": "10px", "float": "right",
                                          "background": f"linear-gradient(135deg, {ACCENT}, #4a47a3)",
                                          "border": "none", "fontWeight": "600"}), width=6),
            ]),
            html.Div(id="projection-status", style={"marginTop": "10px"}),
        ]),
        html.Div(className="dash-card", children=[
            dbc.Row([
                dbc.Col(dbc.RadioItems(
                    id="proj-view-toggle",
                    options=[{"label": "📋 Table", "value": "table"},
                             {"label": "📊 Chart", "value": "chart"}],
                    value="table", inline=True,
                    input_style={"marginRight": "4px"},
                    label_style={"marginRight": "16px", "color": TEXT_COLOR, "fontSize": "13px"},
                ), width=6),
                dbc.Col(dbc.Select(
                    id="proj-target-select",
                    options=[{"label": TARGET_LABELS[t], "value": t} for t in TARGETS],
                    value="close",
                    style={"background": CARD_BG, "color": TEXT_COLOR,
                           "border": f"1px solid {BORDER_COLOR}", "borderRadius": "8px",
                           "fontSize": "13px", "maxWidth": "200px", "float": "right"},
                ), width=6),
            ]),
            html.Div(id="projection-content", style={"marginTop": "16px"}),
        ]),
    ])


def make_simulation_tab():
    return html.Div([
        html.Div(className="dash-card", children=[
            html.Div("What-If Simulation", className="section-title"),
            html.Div([
                html.Span("🟠 Orange", style={"color": MODIFIED_CLR, "fontWeight": "600",
                                                "fontSize": "12px"}),
                html.Span(" = User-modified value  •  ", style={"color": "#888",
                                                                  "fontSize": "12px"}),
                html.Span("⚪ Default", style={"color": ORIGINAL_CLR, "fontWeight": "600",
                                                 "fontSize": "12px"}),
                html.Span(" = Original value", style={"color": "#888", "fontSize": "12px"}),
            ], style={"marginBottom": "12px"}),
            dbc.Row([
                dbc.Col(dbc.Select(
                    id="sim-edit-target",
                    options=[{"label": TARGET_LABELS[t], "value": t} for t in TARGETS],
                    value="close",
                    style={"background": CARD_BG, "color": TEXT_COLOR,
                           "border": f"1px solid {BORDER_COLOR}", "borderRadius": "8px",
                           "fontSize": "13px"},
                ), width=3),
                dbc.Col(dbc.Button("🔁 Train Model", id="btn-sim-train",
                                   color="success", size="sm",
                                   style={"borderRadius": "10px",
                                          "background": f"linear-gradient(135deg, {ACCENT2}, #00a884)",
                                          "border": "none", "fontWeight": "600"}), width=3),
                dbc.Col([], width=6),
            ]),
            html.Div(id="sim-table-container", style={"marginTop": "16px",
                                                        "maxHeight": "400px",
                                                        "overflowY": "auto"}),
        ]),
        html.Div(className="dash-card", children=[
            html.Div(id="sim-status", style={"marginBottom": "10px"}),
            dbc.Row([
                dbc.Col(dbc.RadioItems(
                    id="sim-view-toggle",
                    options=[{"label": "📋 Table", "value": "table"},
                             {"label": "📊 Chart", "value": "chart"}],
                    value="table", inline=True,
                    input_style={"marginRight": "4px"},
                    label_style={"marginRight": "16px", "color": TEXT_COLOR, "fontSize": "13px"},
                ), width=6),
                dbc.Col(dbc.Select(
                    id="sim-target-select",
                    options=[{"label": TARGET_LABELS[t], "value": t} for t in TARGETS],
                    value="close",
                    style={"background": CARD_BG, "color": TEXT_COLOR,
                           "border": f"1px solid {BORDER_COLOR}", "borderRadius": "8px",
                           "fontSize": "13px", "maxWidth": "200px", "float": "right"},
                ), width=6),
            ]),
            html.Div(id="sim-result-content", style={"marginTop": "16px"}),
        ]),
    ])


# ══════════════════════════════════════════════════════════════════════════════
# Chart helpers
# ══════════════════════════════════════════════════════════════════════════════

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(26, 26, 46, 0.0)",
    plot_bgcolor="rgba(26, 26, 46, 0.3)",
    font=dict(family="Inter, sans-serif", color=TEXT_COLOR, size=12),
    margin=dict(l=60, r=30, t=50, b=50),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
)


def build_decomposition_chart(df, target):
    from statsmodels.tsa.seasonal import seasonal_decompose
    series = df[target].dropna()
    result = seasonal_decompose(series, model="additive", period=5)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=["Trend", "Seasonality", "Residual (Cyclicity)"],
                        vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=result.trend.index, y=result.trend.values,
                             mode="lines", name="Trend",
                             line=dict(color=ACCENT, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=result.seasonal.index, y=result.seasonal.values,
                             mode="lines", name="Seasonality",
                             line=dict(color=ACCENT2, width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=result.resid.index, y=result.resid.values,
                             mode="lines", name="Residual",
                             line=dict(color=ACCENT3, width=1.5)), row=3, col=1)
    fig.update_layout(**CHART_LAYOUT,
                      title=f"{TARGET_LABELS.get(target, target)} — Decomposition", height=550)
    for i in range(1, 4):
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", row=i, col=1)
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", row=i, col=1)
    return fig


def build_candlestick_chart(df):
    fig = go.Figure(data=[go.Candlestick(
        x=df.index, open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        increasing_line_color=ACCENT2, decreasing_line_color=ACCENT3,
        increasing_fillcolor=ACCENT2, decreasing_fillcolor=ACCENT3,
    )])
    fig.update_layout(**CHART_LAYOUT, title="OHLC Candlestick Chart",
                      height=450, xaxis_rangeslider_visible=False)
    return fig


def build_forecast_chart(df, forecast_data, target, modified_dates=None):
    """Build historical + point forecast line chart + HDI area.
    modified_dates: list of date strings where user changed values."""
    fc = forecast_data.get(target, {})
    if not fc:
        return go.Figure()

    dates = fc.get("dates", [])
    values = fc.get("values", [])
    lower = fc.get("lower", [])
    upper = fc.get("upper", [])
    hist = df[target].iloc[-60:]

    fig = go.Figure()

    # Historical: split into original vs modified
    if modified_dates:
        mod_set = set(str(d)[:10] for d in modified_dates)
        orig_x, orig_y, mod_x, mod_y = [], [], [], []
        for dt, val in zip(hist.index, hist.values):
            if str(dt)[:10] in mod_set:
                mod_x.append(dt); mod_y.append(val)
            else:
                orig_x.append(dt); orig_y.append(val)
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values,
                                 mode="lines", name="Historical",
                                 line=dict(color=ACCENT, width=2)))
        if mod_x:
            fig.add_trace(go.Scatter(x=mod_x, y=mod_y,
                                     mode="markers", name="Modified (User)",
                                     marker=dict(color=MODIFIED_CLR, size=9, symbol="circle",
                                                 line=dict(width=2, color="#fff"))))
    else:
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values,
                                 mode="lines+markers", name="Historical",
                                 line=dict(color=ACCENT, width=2), marker=dict(size=3)))

    # Point forecast
    fc_x = [hist.index[-1]] + dates
    fc_y = [float(hist.iloc[-1])] + values
    fig.add_trace(go.Scatter(x=fc_x, y=fc_y,
                             mode="lines+markers", name="Point Forecast",
                             line=dict(color=ACCENT2, width=2.5, dash="dash"),
                             marker=dict(size=7, symbol="diamond")))

    # HDI band
    if lower and upper:
        fig.add_trace(go.Scatter(
            x=dates + dates[::-1], y=list(upper) + list(lower)[::-1],
            fill="toself", fillcolor="rgba(108, 99, 255, 0.15)",
            line=dict(color="rgba(108, 99, 255, 0.3)", width=1),
            name="70% HDI Range", hoverinfo="skip"))

    fig.update_layout(**CHART_LAYOUT,
                      title=f"{TARGET_LABELS.get(target, target)} — 7-Day Forecast",
                      height=450, yaxis_title=TARGET_LABELS.get(target, target))
    return fig


def build_forecast_table(forecast_data, target, original_values=None):
    """Build forecast DataTable. If original_values provided, show both columns."""
    fc = forecast_data.get(target, {})
    if not fc:
        return html.Div("No forecast data available.", style={"color": "#888"})

    rows = []
    for i in range(len(fc.get("dates", []))):
        dt = fc["dates"][i]
        row = {
            "Day": f"Day {i+1}",
            "Date": dt.strftime("%d-%b-%Y") if hasattr(dt, "strftime") else str(dt),
            "Forecast": f"{fc['values'][i]:,.2f}",
        }
        if fc.get("lower") and fc.get("upper"):
            row["HDI Lower"] = f"{fc['lower'][i]:,.2f}"
            row["HDI Upper"] = f"{fc['upper'][i]:,.2f}"
        if original_values and target in original_values:
            orig = original_values[target]
            if i < len(orig.get("values", [])):
                ov = orig["values"][i]
                nv = fc["values"][i]
                row["Original"] = f"{ov:,.2f}"
                row["Modified"] = "—" if abs(ov - nv) < 0.01 else f"{nv:,.2f}"
        rows.append(row)

    cols = [{"name": c, "id": c} for c in rows[0].keys()]

    style_cond = [
        {"if": {"column_id": "Day"}, "textAlign": "left", "fontWeight": "600"},
        {"if": {"column_id": "Date"}, "textAlign": "center"},
        {"if": {"column_id": "Modified"}, "color": MODIFIED_CLR, "fontWeight": "600"},
        {"if": {"column_id": "Original"}, "color": ORIGINAL_CLR},
    ]

    return dash_table.DataTable(
        data=rows, columns=cols,
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": CARD_BG2, "color": ACCENT,
                      "fontWeight": "600", "border": f"1px solid {BORDER_COLOR}",
                      "fontSize": "13px"},
        style_cell={"backgroundColor": CARD_BG, "color": TEXT_COLOR,
                    "border": f"1px solid {BORDER_COLOR}",
                    "padding": "10px 14px", "fontSize": "13px", "textAlign": "right"},
        style_data_conditional=style_cond,
    )


# ══════════════════════════════════════════════════════════════════════════════
# App layout
# ══════════════════════════════════════════════════════════════════════════════
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>''' + CUSTOM_CSS + '''</style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

app.layout = html.Div([
    dcc.Store(id="auth-store", storage_type="session"),
    dcc.Location(id="url", refresh=False),
    html.Div(id="page-content"),
])


# ══════════════════════════════════════════════════════════════════════════════
# Callbacks
# ══════════════════════════════════════════════════════════════════════════════

# ---- Routing ----
@callback(Output("page-content", "children"), Input("auth-store", "data"))
def route_page(auth):
    if auth and auth.get("logged_in"):
        now = time.time()
        login_ts = auth.get("login_ts", now)
        if now - login_ts > SESSION_DURATION_SEC:
            return make_login_layout()  # session expired
        return make_dashboard_layout()
    return make_login_layout()


# ---- Login ----
@callback(
    Output("auth-store", "data", allow_duplicate=True),
    Output("login-error", "children"),
    Input("login-btn", "n_clicks"),
    State("login-user", "value"), State("login-pass", "value"),
    prevent_initial_call=True,
)
def handle_login(n_clicks, username, password):
    if not n_clicks:
        return no_update, no_update
    if username == VALID_USER and password == VALID_PASS:
        return {"logged_in": True, "login_ts": time.time()}, ""
    return no_update, "⚠️ Invalid credentials. Please try again."


# ---- Logout ----
@callback(
    Output("auth-store", "data", allow_duplicate=True),
    Input("logout-btn", "n_clicks"),
    prevent_initial_call=True,
)
def handle_logout(n_clicks):
    if n_clicks:
        return {"logged_in": False}
    return no_update


# ---- Session timer + countdown ----
@callback(
    Output("session-countdown", "children"),
    Output("auth-store", "data", allow_duplicate=True),
    Input("session-timer", "n_intervals"),
    State("auth-store", "data"),
    prevent_initial_call=True,
)
def update_session_countdown(n, auth):
    if not auth or not auth.get("logged_in"):
        return no_update, no_update
    now = time.time()
    login_ts = auth.get("login_ts", now)
    remaining = max(0, SESSION_DURATION_SEC - (now - login_ts))
    mins, secs = divmod(int(remaining), 60)
    countdown = f"{mins:02d}:{secs:02d}"
    if remaining <= 0:
        return "00:00", {"logged_in": False}  # session expired → logout
    return countdown, no_update


# ---- Renew session ----
@callback(
    Output("auth-store", "data", allow_duplicate=True),
    Input("renew-session-btn", "n_clicks"),
    State("auth-store", "data"),
    prevent_initial_call=True,
)
def renew_session(n_clicks, auth):
    if not n_clicks or not auth:
        return no_update
    # Reset the timer, keep CSV cache intact (it's in local storage)
    return {"logged_in": True, "login_ts": time.time()}


# ---- Tab switching ----
@callback(Output("tab-content", "children"), Input("main-tabs", "active_tab"))
def render_tab(tab):
    dispatch = {"monitor": make_monitor_tab, "projection": make_projection_tab,
                "simulation": make_simulation_tab}
    return dispatch.get(tab, make_monitor_tab)()


# ---- CSV Upload ----
@callback(
    Output("store-df", "data"),
    Output("data-status", "children"),
    Input("csv-upload", "contents"),
    State("csv-upload", "filename"),
    prevent_initial_call=True,
)
def handle_upload(contents, filename):
    if contents is None:
        return no_update, no_update
    try:
        content_type, content_string = contents.split(",")
        decoded = base64.b64decode(content_string)
        raw_df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))

        col_map = DataLoader.COLUMN_MAP
        raw_df.rename(columns=col_map, inplace=True)
        raw_df["date"] = pd.to_datetime(raw_df["date"], format="%d-%b-%Y")

        numeric_cols = ["open", "high", "low", "prev_close", "ltp", "close",
                        "vwap", "52w_high", "52w_low", "volume", "value", "no_of_trades"]
        for col in numeric_cols:
            if col in raw_df.columns:
                raw_df[col] = raw_df[col].apply(DataLoader._clean_numeric)

        raw_df.sort_values("date", inplace=True)
        raw_df.reset_index(drop=True, inplace=True)

        store_data = {"columns": raw_df.columns.tolist(),
                      "data": raw_df.to_dict("records"),
                      "filename": filename, "n_rows": len(raw_df)}
        for row in store_data["data"]:
            if "date" in row and pd.notna(row["date"]):
                row["date"] = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")

        return store_data, f"✅ {filename} — {len(raw_df)} rows loaded"
    except Exception as e:
        return no_update, f"❌ Error: {str(e)}"


# ---- Monitor content ----
@callback(
    Output("monitor-content", "children"),
    Input("monitor-view-toggle", "value"),
    Input("store-df", "data"),
    prevent_initial_call=True,
)
def render_monitor(view, store_data):
    if not store_data:
        return html.Div("Upload a CSV file to begin.", style={"color": "#888", "padding": "20px"})
    df = pd.DataFrame(store_data["data"])
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)

    if view == "table":
        display_df = df.reset_index()
        display_df["date"] = display_df["date"].dt.strftime("%d-%b-%Y")
        show_cols = [c for c in ["date", "open", "high", "low", "close",
                                  "volume", "no_of_trades"] if c in display_df.columns]
        return dash_table.DataTable(
            data=display_df[show_cols].to_dict("records"),
            columns=[{"name": c.upper().replace("_", " "), "id": c} for c in show_cols],
            page_size=15,
            style_table={"overflowX": "auto"},
            style_header={"backgroundColor": CARD_BG2, "color": ACCENT,
                          "fontWeight": "600", "border": f"1px solid {BORDER_COLOR}",
                          "fontSize": "12px"},
            style_cell={"backgroundColor": CARD_BG, "color": TEXT_COLOR,
                        "border": f"1px solid {BORDER_COLOR}",
                        "padding": "8px 12px", "fontSize": "12px", "textAlign": "right"},
            style_data_conditional=[
                {"if": {"column_id": "date"}, "textAlign": "center", "fontWeight": "500"}],
        )
    else:
        return html.Div([
            dbc.Row([dbc.Col(dbc.Select(
                id="monitor-chart-target",
                options=[{"label": TARGET_LABELS[t], "value": t} for t in TARGETS],
                value="close",
                style={"background": CARD_BG, "color": TEXT_COLOR,
                       "border": f"1px solid {BORDER_COLOR}", "borderRadius": "8px",
                       "fontSize": "13px", "maxWidth": "200px"}), width=3)], className="mb-3"),
            html.Div(id="monitor-decomp-chart"),
            html.Hr(style={"borderColor": BORDER_COLOR}),
            html.Div("Candlestick (OHLC)", className="section-title"),
            dcc.Graph(figure=build_candlestick_chart(df),
                      config={"displayModeBar": True, "displaylogo": False}),
        ])


# ---- Monitor decomposition (dynamic target) ----
@callback(Output("monitor-decomp-chart", "children"),
          Input("monitor-chart-target", "value"), State("store-df", "data"),
          prevent_initial_call=True)
def update_decomp_chart(target, store_data):
    if not store_data or not target:
        return no_update
    df = pd.DataFrame(store_data["data"])
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return dcc.Graph(figure=build_decomposition_chart(df, target),
                     config={"displayModeBar": True, "displaylogo": False})


# ---- Projection: run forecast ----
@callback(
    Output("store-forecast", "data"), Output("projection-status", "children"),
    Input("btn-run-forecast", "n_clicks"), State("store-df", "data"),
    prevent_initial_call=True,
)
def run_forecast(n_clicks, store_data):
    if not n_clicks or not store_data:
        return no_update, html.Div("⚠️ Upload data in Monitor first.",
                                    style={"color": "orange", "fontSize": "13px"})
    try:
        df = pd.DataFrame(store_data["data"])
        df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
        predictor = BayesianPredictor(df)
        predictor.fit_all(TARGETS); predictor.forecast_7day(TARGETS)
        bambi_model = BambiRangePredictor(hdi_prob=0.7)
        bambi_model.fit_predict_all(TARGETS, predictor)

        forecast_store = {}
        for t in TARGETS:
            fc = predictor.forecasts[t]; hdi = bambi_model.hdi_results.get(t, {})
            forecast_store[t] = {
                "dates": [d.strftime("%Y-%m-%d") for d in fc["dates"]],
                "values": fc["values"],
                "lower": hdi.get("lower", np.zeros(7)).tolist(),
                "upper": hdi.get("upper", np.zeros(7)).tolist(),
            }
        status = html.Div([
            html.Span("✅ Forecast generated  ",
                       style={"color": ACCENT2, "fontWeight": "600"}),
            html.Span(f"(MAPE: Close {predictor.metrics['close']['mape']:.1f}%, "
                       f"Vol {predictor.metrics['volume']['mape']:.1f}%, "
                       f"Trades {predictor.metrics['no_of_trades']['mape']:.1f}%)",
                       style={"color": "#888", "fontSize": "12px"}),
        ])
        return forecast_store, status
    except Exception as e:
        traceback.print_exc()
        return no_update, html.Div(f"❌ Error: {str(e)}",
                                    style={"color": ACCENT3, "fontSize": "13px"})


# ---- Projection content ----
@callback(
    Output("projection-content", "children"),
    Input("proj-view-toggle", "value"), Input("proj-target-select", "value"),
    Input("store-forecast", "data"), Input("store-df", "data"),
    prevent_initial_call=True,
)
def render_projection(view, target, forecast_data, store_data):
    if not forecast_data:
        return html.Div("Click 'Generate Forecast' to run the model.",
                         style={"color": "#888", "padding": "20px"})
    fc = {}
    for t in TARGETS:
        if t in forecast_data:
            fc[t] = {"dates": [pd.Timestamp(d) for d in forecast_data[t]["dates"]],
                     "values": forecast_data[t]["values"],
                     "lower": forecast_data[t].get("lower", []),
                     "upper": forecast_data[t].get("upper", [])}
    if view == "table":
        return build_forecast_table(fc, target)
    else:
        if not store_data:
            return html.Div("No data.", style={"color": "#888"})
        df = pd.DataFrame(store_data["data"])
        df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
        return dcc.Graph(figure=build_forecast_chart(df, fc, target),
                         config={"displayModeBar": True, "displaylogo": False})


# ══════════════════════════════════════════════════════════════════════════════
# Simulation callbacks
# ══════════════════════════════════════════════════════════════════════════════

# ---- Simulation: editable table (historical + forecast) ----
@callback(
    Output("sim-table-container", "children"),
    Output("store-sim-original", "data"),
    Input("sim-edit-target", "value"),
    Input("store-df", "data"),
    Input("store-forecast", "data"),
    prevent_initial_call=True,
)
def render_sim_table(target, store_data, forecast_data):
    if not store_data:
        return html.Div("Upload data in Monitor first.", style={"color": "#888"}), no_update

    df = pd.DataFrame(store_data["data"])
    # Historical: last 30 rows
    hist = df.tail(30)[["date", target]].copy()
    hist.columns = ["Date", target]
    hist["_type"] = "historical"

    # Forecast rows (if projection has been run)
    fc_rows = []
    if forecast_data and target in forecast_data:
        for i, d in enumerate(forecast_data[target]["dates"]):
            fc_rows.append({
                "Date": d,
                target: round(forecast_data[target]["values"][i], 2),
                "_type": "forecast",
            })

    combined = pd.DataFrame(list(hist.to_dict("records")) + fc_rows)

    # Store original values for diff detection
    original = combined[["Date", target, "_type"]].to_dict("records")

    # Build the DataTable
    tbl_data = combined.to_dict("records")

    return [
        html.Div([
            html.Span("Historical", style={"color": ACCENT, "fontWeight": "600",
                                             "fontSize": "11px", "marginRight": "12px"}),
            html.Span("+ Forecast (editable)",
                       style={"color": ACCENT2, "fontWeight": "600", "fontSize": "11px"}),
        ], style={"marginBottom": "6px"}),
        dash_table.DataTable(
            id="sim-editable-table",
            data=tbl_data,
            columns=[
                {"name": "Date", "id": "Date", "editable": False},
                {"name": TARGET_LABELS[target], "id": target,
                 "editable": True, "type": "numeric"},
                {"name": "Type", "id": "_type", "editable": False},
            ],
            editable=True,
            row_deletable=False,
            page_size=20,
            style_table={"overflowX": "auto"},
            style_header={"backgroundColor": CARD_BG2, "color": ACCENT2,
                          "fontWeight": "600", "border": f"1px solid {BORDER_COLOR}",
                          "fontSize": "12px"},
            style_cell={"backgroundColor": CARD_BG, "color": TEXT_COLOR,
                        "border": f"1px solid {BORDER_COLOR}",
                        "padding": "8px 12px", "fontSize": "12px"},
            style_data_conditional=[
                # Editable cells get subtle highlight
                {"if": {"column_editable": True},
                 "backgroundColor": "rgba(108, 99, 255, 0.06)",
                 "border": f"1px solid rgba(108, 99, 255, 0.2)"},
                # Forecast rows in different bg
                {"if": {"filter_query": "{_type} = forecast"},
                 "backgroundColor": "rgba(0, 212, 170, 0.06)"},
                # Type column styling
                {"if": {"column_id": "_type", "filter_query": "{_type} = historical"},
                 "color": ACCENT, "fontWeight": "600", "fontSize": "10px"},
                {"if": {"column_id": "_type", "filter_query": "{_type} = forecast"},
                 "color": ACCENT2, "fontWeight": "600", "fontSize": "10px"},
            ],
        ),
    ], original


# ---- Simulation: live colour update on cell edit ----
@callback(
    Output("sim-editable-table", "style_data_conditional"),
    Input("sim-editable-table", "data"),
    State("store-sim-original", "data"),
    State("sim-edit-target", "value"),
    prevent_initial_call=True,
)
def highlight_modified_cells(current_data, original_data, target):
    """Compare current editable table with original values and highlight diffs."""
    base_cond = [
        {"if": {"column_editable": True},
         "backgroundColor": "rgba(108, 99, 255, 0.06)",
         "border": f"1px solid rgba(108, 99, 255, 0.2)"},
        {"if": {"filter_query": "{_type} = forecast"},
         "backgroundColor": "rgba(0, 212, 170, 0.06)"},
        {"if": {"column_id": "_type", "filter_query": "{_type} = historical"},
         "color": ACCENT, "fontWeight": "600", "fontSize": "10px"},
        {"if": {"column_id": "_type", "filter_query": "{_type} = forecast"},
         "color": ACCENT2, "fontWeight": "600", "fontSize": "10px"},
    ]

    if not original_data or not current_data:
        return base_cond

    # Build map: Date → original value
    orig_map = {}
    for row in original_data:
        try:
            orig_map[str(row["Date"])] = float(row[target])
        except (ValueError, KeyError, TypeError):
            pass

    # Compare and mark modified rows
    for i, row in enumerate(current_data):
        dt = str(row.get("Date", ""))
        try:
            cur_val = float(row.get(target, 0))
        except (ValueError, TypeError):
            continue
        orig_val = orig_map.get(dt)
        if orig_val is not None and abs(cur_val - orig_val) > 0.001:
            base_cond.append({
                "if": {"row_index": i, "column_id": target},
                "color": MODIFIED_CLR,
                "fontWeight": "700",
                "backgroundColor": "rgba(255, 179, 71, 0.12)",
                "border": f"1px solid {MODIFIED_CLR}",
            })

    return base_cond


# ---- Simulation: train ----
@callback(
    Output("store-sim-forecast", "data"), Output("sim-status", "children"),
    Input("btn-sim-train", "n_clicks"),
    State("store-df", "data"), State("sim-edit-target", "value"),
    State("sim-editable-table", "data"), State("store-sim-original", "data"),
    State("store-forecast", "data"),
    prevent_initial_call=True,
)
def run_simulation(n_clicks, store_data, edit_target, edited_rows,
                   original_data, orig_forecast):
    if not n_clicks or not store_data or not edited_rows:
        return no_update, no_update
    try:
        df = pd.DataFrame(store_data["data"])
        df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)

        # Track which dates have been modified
        orig_map = {}
        for row in (original_data or []):
            try:
                orig_map[str(row["Date"])] = float(row[edit_target])
            except (ValueError, KeyError, TypeError):
                pass

        modified_dates = []
        for row in edited_rows:
            if row.get("_type") != "historical":
                continue
            dt = str(row.get("Date", ""))
            try:
                cur_val = float(row.get(edit_target, 0))
            except (ValueError, TypeError):
                continue
            orig_val = orig_map.get(dt)
            dt_parsed = pd.Timestamp(dt)
            if dt_parsed in df.index:
                df.loc[dt_parsed, edit_target] = cur_val
            if orig_val is not None and abs(cur_val - orig_val) > 0.001:
                modified_dates.append(dt)

        # Re-run model
        predictor = BayesianPredictor(df)
        predictor.fit_all(TARGETS); predictor.forecast_7day(TARGETS)
        bambi_model = BambiRangePredictor(hdi_prob=0.7)
        bambi_model.fit_predict_all(TARGETS, predictor)

        # Serialize
        sim_forecast = {"_modified_dates": modified_dates}

        # Store original projection values for comparison
        if orig_forecast:
            sim_forecast["_original_forecast"] = {}
            for t in TARGETS:
                if t in orig_forecast:
                    sim_forecast["_original_forecast"][t] = {
                        "values": orig_forecast[t]["values"],
                    }

        for t in TARGETS:
            fc = predictor.forecasts[t]; hdi = bambi_model.hdi_results.get(t, {})
            sim_forecast[t] = {
                "dates": [d.strftime("%Y-%m-%d") for d in fc["dates"]],
                "values": fc["values"],
                "lower": hdi.get("lower", np.zeros(7)).tolist(),
                "upper": hdi.get("upper", np.zeros(7)).tolist(),
            }
        sim_forecast["_df"] = {
            "data": df.reset_index().assign(
                date=lambda x: x["date"].dt.strftime("%Y-%m-%d")).to_dict("records"),
        }

        status = html.Div([
            html.Span("✅ Simulation complete  ",
                       style={"color": ACCENT2, "fontWeight": "600"}),
            html.Span(f"({len(modified_dates)} value(s) modified)  ",
                       style={"color": MODIFIED_CLR, "fontSize": "12px"}),
            html.Span(f"MAPE: Close {predictor.metrics['close']['mape']:.1f}%, "
                       f"Vol {predictor.metrics['volume']['mape']:.1f}%, "
                       f"Trades {predictor.metrics['no_of_trades']['mape']:.1f}%",
                       style={"color": "#888", "fontSize": "12px"}),
        ])
        return sim_forecast, status
    except Exception as e:
        traceback.print_exc()
        return no_update, html.Div(f"❌ Error: {str(e)}",
                                    style={"color": ACCENT3, "fontSize": "13px"})


# ---- Simulation: results ----
@callback(
    Output("sim-result-content", "children"),
    Input("sim-view-toggle", "value"), Input("sim-target-select", "value"),
    Input("store-sim-forecast", "data"),
    prevent_initial_call=True,
)
def render_sim_results(view, target, sim_data):
    if not sim_data:
        return html.Div("Train the model to see results.",
                         style={"color": "#888", "padding": "20px"})

    fc, orig_fc = {}, {}
    for t in TARGETS:
        if t in sim_data:
            fc[t] = {"dates": [pd.Timestamp(d) for d in sim_data[t]["dates"]],
                     "values": sim_data[t]["values"],
                     "lower": sim_data[t].get("lower", []),
                     "upper": sim_data[t].get("upper", [])}
    # Original forecast values for comparison
    if "_original_forecast" in sim_data:
        for t in TARGETS:
            if t in sim_data["_original_forecast"]:
                orig_fc[t] = {"values": sim_data["_original_forecast"][t]["values"]}

    modified_dates = sim_data.get("_modified_dates", [])

    if view == "table":
        return build_forecast_table(fc, target, original_values=orig_fc if orig_fc else None)
    else:
        if "_df" not in sim_data:
            return html.Div("No chart data.", style={"color": "#888"})
        df = pd.DataFrame(sim_data["_df"]["data"])
        df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
        fig = build_forecast_chart(df, fc, target, modified_dates=modified_dates)

        # If we have original forecast, add dashed line for comparison
        if target in orig_fc and target in fc:
            orig_vals = orig_fc[target]["values"]
            fig.add_trace(go.Scatter(
                x=fc[target]["dates"],
                y=orig_vals,
                mode="lines+markers", name="Original Forecast",
                line=dict(color="#888", width=1.5, dash="dot"),
                marker=dict(size=5, symbol="circle-open"),
            ))

        return dcc.Graph(figure=fig, config={"displayModeBar": True, "displaylogo": False})


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  📊 Stock Analysis Dashboard")
    print("  Open: http://127.0.0.1:8050")
    print("  Login: user / pwd")
    print("  Session: 10 minutes (renewable)")
    print("=" * 60 + "\n")
    app.run(debug=False, port=8050)
