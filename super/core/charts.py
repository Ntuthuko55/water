from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import plotly.graph_objects as go


def _safe_list(values: Sequence[float]) -> list[float]:
    return [float(value) for value in values]


def _layout_defaults(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font={"color": "#f8fafc", "size": 16, "family": "Segoe UI"}),
        paper_bgcolor="#07111f",
        plot_bgcolor="#081424",
        font={"color": "#f8fafc", "family": "Segoe UI"},
        margin=dict(l=20, r=20, b=40, t=55),
        legend=dict(orientation="h", y=1.12, x=0.0, bgcolor="rgba(0,0,0,0)", font={"color": "#dbeafe"}),
        hoverlabel=dict(bgcolor="#0b1220", font={"color": "#ffffff"}),
    )
    fig.update_xaxes(color="#dbeafe", showline=True, linewidth=1, linecolor="rgba(255,255,255,0.14)", gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_yaxes(color="#dbeafe", showline=True, linewidth=1, linecolor="rgba(255,255,255,0.14)", gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    return fig


def build_risk_gauge(spi: float) -> go.Figure:
    risk_text = "Near Normal" if spi >= -0.5 else "Moderate" if spi >= -1.0 else "High" if spi >= -1.5 else "Extreme"
    color = "#32CD32" if spi >= -0.5 else "#FFD166" if spi >= -1.0 else "#FF8C42" if spi >= -1.5 else "#FF4D4D"
    ratio = np.clip((spi + 2.0) / 4.0, 0.0, 1.0)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=spi,
        title={"text": "Consensus Risk Gauge"},
        delta={"reference": 0, "increasing": {"color": "#1dd1a1"}, "decreasing": {"color": "#ff6b6b"}},
        gauge={
            "axis": {"range": [-2.0, 2.0], "tickmode": "array", "tickvals": [-2.0, -1.0, -0.5, 0.0, 1.0, 2.0], "tickfont": {"color": "#dbeafe"}},
            "bar": {"color": color},
            "steps": [
                {"range": [-2.0, -1.5], "color": "#ff4d4d"},
                {"range": [-1.5, -1.0], "color": "#ff8c42"},
                {"range": [-1.0, -0.5], "color": "#ffd166"},
                {"range": [-0.5, 2.0], "color": "#32cd32"},
            ],
            "threshold": {"line": {"color": "white", "width": 4}, "thickness": 0.75, "value": 0.0},
        },
        number={"suffix": " SPI3", "font": {"size": 30, "color": "#f8fafc"}},
    ))
    _layout_defaults(fig, "Consensus Risk Gauge")
    fig.update_layout(
        height=290,
        margin=dict(l=25, r=25, b=25, t=60),
    )
    return fig


def build_trend_chart(spi: float, future_spi: float) -> go.Figure:
    x = np.arange(0, 12)
    base = np.linspace(spi, future_spi, len(x))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=base, mode="lines+markers", name="SPI3 Trend", line=dict(color="#4cc9f0", width=4), marker=dict(size=8)))
    fig.add_shape(type="line", x0=0, x1=11, y0=0, y1=0, line=dict(color="white", width=2, dash="dash"))
    fig = _layout_defaults(fig, "AI Meteorologist Trend Signal")
    fig.update_layout(
        height=320,
        margin=dict(l=25, r=25, b=30, t=50),
        legend={"orientation": "h", "y": 1.15},
        xaxis=dict(showgrid=False, zeroline=False, title="Months"),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", title="SPI3"),
    )
    return fig


def build_future_cone(q10: float, q50: float, q90: float) -> go.Figure:
    x = np.arange(1, 8)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=np.full_like(x, q10), mode="lines", name="Worst Case", line=dict(color="#FF4D4D", dash="dot")))
    fig.add_trace(go.Scatter(x=x, y=np.full_like(x, q50), mode="lines", name="Expected", line=dict(color="#4CC9F0", width=3)))
    fig.add_trace(go.Scatter(x=x, y=np.full_like(x, q90), mode="lines", name="Best Case", line=dict(color="#32CD32", dash="dot")))
    fig.add_trace(go.Scatter(x=x, y=np.linspace(q10, q90, len(x)), mode="lines", name="Probability Cone", line=dict(color="#ffffff", width=1, dash="dash")))
    fig = _layout_defaults(fig, "Future Explorer Probability Cone")
    fig.update_layout(
        height=320,
        margin=dict(l=25, r=25, b=30, t=50),
        legend={"orientation": "h", "y": 1.15},
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", title="SPI3"),
    )
    return fig


def build_consensus_chart(values: Sequence[float], consensus_spi: float) -> go.Figure:
    experts = ["Linear", "Multiple", "Polynomial", "Ridge", "Lasso", "ElasticNet"]
    y = _safe_list(values)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=experts, y=y, marker_color=["#4cc9f0", "#ffd166", "#8d99ae", "#6ee7b7", "#f59e0b", "#60a5fa"]))
    fig.add_trace(go.Scatter(x=experts, y=[consensus_spi] * len(experts), mode="lines+markers", name="Consensus", line=dict(color="#ffffff", width=3), marker=dict(size=10)))
    fig = _layout_defaults(fig, "AI Consensus Ensemble")
    fig.update_layout(
        height=320,
        margin=dict(l=25, r=25, b=50, t=50),
        legend={"orientation": "h", "y": 1.15},
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", title="SPI3"),
    )
    return fig


def build_variable_importance(importance: dict[str, float]) -> go.Figure:
    labels = list(importance.keys())
    values = [importance[label] for label in labels]
    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color="#4cc9f0", line=dict(color="#ffffff", width=1)),
    ))
    fig = _layout_defaults(fig, "Climate Scientist Contribution Map")
    fig.update_layout(
        height=340,
        margin=dict(l=20, r=20, b=20, t=50),
        xaxis=dict(title="Relative Share", range=[0, max(values) * 1.2 + 0.05], showgrid=True, gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(categoryorder="array", categoryarray=labels),
    )
    return fig


def build_radar_chart(importance: dict[str, float]) -> go.Figure:
    labels = ["Rainfall", "Temperature", "Humidity", "Wind", "PET", "Seasonal Rain"]
    values = [importance.get(label, 0.12) for label in labels]
    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=labels,
        fill="toself",
        line=dict(color="#1dd1a1", width=3),
        marker=dict(size=8, color="#f8fafc"),
    ))
    fig = _layout_defaults(fig, "Climate Intelligence Radar")
    fig.update_layout(
        height=320,
        polar=dict(radialaxis=dict(visible=True, range=[0, 1.0])),
        margin=dict(l=20, r=20, b=20, t=60),
    )
    return fig


def build_hazard_timeline(hazard_ratio: float, days_to_moderate: int, days_to_severe: int) -> go.Figure:
    days = np.arange(0, 60, 5)
    y = np.linspace(0.0, hazard_ratio, len(days))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=y, mode="lines+markers", name="Hazard Ratio", line=dict(color="#ff6b6b", width=3)))
    fig.add_vline(x=days_to_moderate, line_dash="dash", line_color="#ffd166")
    fig.add_vline(x=days_to_severe, line_dash="dash", line_color="#ff8c42")
    fig = _layout_defaults(fig, "Hazard Timeline")
    fig.update_layout(
        height=320,
        margin=dict(l=25, r=25, b=25, t=50),
        xaxis=dict(title="Days", showgrid=False),
        yaxis=dict(title="Hazard Index", showgrid=True, gridcolor="rgba(255,255,255,0.08)"),
    )
    return fig


def build_drought_countdown(spi: float, drought_days: float, hazard_days_to_severe: int) -> go.Figure:
    steps = np.arange(0, 6)
    y = np.array([max(0.0, (spi + 2.0) * 12), max(0.0, drought_days / 4), max(0.0, hazard_days_to_severe / 2), 0.0, 0.0, 0.0])
    fig = go.Figure(go.Bar(x=["SPI3", "Drought Days", "Severe Threshold", "", "", ""], y=y, marker_color=["#4CC9F0", "#FFD166", "#FF4D4D", "#ffffff", "#ffffff", "#ffffff"]))
    fig = _layout_defaults(fig, "Drought Countdown")
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, b=30, t=50),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)"),
    )
    return fig


def build_climate_health_dashboard(
    rainfall: float = 0.0,
    rainfall_anomaly: float = 0.0,
    rainfall_intensity: float = 0.0,
    min_temperature: float = 0.0,
    max_temperature: float = 0.0,
    mean_temperature: float = 0.0,
    temperature_anomaly: float = 0.0,
    pet: float = 0.0,
    et0: float = 0.0,
    humidity: float = 0.0,
    solar_radiation: float = 0.0,
    wind_speed: float = 0.0,
    seasonal_rainfall_3m: float = 0.0,
    seasonal_rainfall_6m: float = 0.0,
    risk_label: str = "Moderate",
    consensus_spi: float = 0.0,
    drought_days: float = 0.0,
    hazard_ratio: float = 1.0,
) -> go.Figure:
    climate_score = max(0.0, min(100.0, 100 - (max(0.0, 40.0 - humidity) * 1.2) - (max(0.0, mean_temperature - 20.0) * 1.4) - (max(0.0, 50.0 - rainfall) * 0.2) - (max(0.0, pet - 4.0) * 1.5)))
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=climate_score,
        title={"text": "Climate Health Dashboard"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#4CC9F0"},
            "steps": [
                {"range": [0, 35], "color": "#ff4d4d"},
                {"range": [35, 70], "color": "#ffd166"},
                {"range": [70, 100], "color": "#32cd32"},
            ],
        },
        number={"suffix": "%", "font": {"size": 30}},
    ))
    fig = _layout_defaults(fig, "Climate Health Dashboard")
    fig.update_layout(
        height=320,
        margin=dict(l=20, r=20, b=20, t=60),
    )
    return fig
