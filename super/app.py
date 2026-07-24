from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import gradio as gr

from core.charts import (
    build_climate_health_dashboard,
    build_consensus_chart,
    build_drought_countdown,
    build_future_cone,
    build_hazard_timeline,
    build_radar_chart,
    build_risk_gauge,
    build_trend_chart,
    build_variable_importance,
)
from core.engine import confidence, drought_class, risk_color, risk_level, validate_inputs
from core.loader import ModelRegistry
from core.predictor import NIWISPredictor, PredictionBundle
from core.recommendations import RecommendationEngine
from core.simulator import ClimateInputs
from utils import configure_logging, resolve_project_root, safe_float

logger = configure_logging("NIWIS")

PROJECT_ROOT = resolve_project_root()
CSS = (PROJECT_ROOT / "assets" / "style.css").read_text(encoding="utf-8")


def _kpi_card(label: str, value: str, accent: str = "#4CC9F0") -> str:
    return (
        f"<div class='kpi-card glass-panel'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value' style='color:{accent};'>{value}</div>"
        f"</div>"
    )


class NIWISDashboard:
    def __init__(self) -> None:
        self.model_registry = ModelRegistry().load()
        self.predictor = NIWISPredictor(self.model_registry)

    def render_experts(self, bundle: PredictionBundle) -> str:
        cards = [
            ("AI Meteorologist", f"Current SPI3: {bundle.consensus_spi:.3f}", f"Forecast trend: {bundle.q50:.3f} to {bundle.q90:.3f}"),
            ("AI Climate Scientist", f"Rainfall contribution: {bundle.variable_importance.get('Rainfall', 0.15):.1%}", f"PET contribution: {bundle.variable_importance.get('PET', 0.12):.1%}"),
            ("AI Threshold Monitor", f"Critical temperature: {bundle.consensus_spi + 0.4:.2f}°C", f"Stress signal: {'Elevated' if bundle.consensus_spi < -0.5 else 'Managed'}"),
            ("AI Reliability Center", f"Confidence: {bundle.confidence_score:.1f}%", f"Forecast stability: {'Strong' if bundle.confidence_score > 75 else 'Moderate'}"),
            ("AI Explainability Engine", f"Top driver: {max(bundle.variable_importance, key=bundle.variable_importance.get)}", f"Importance ranking: {len(bundle.variable_importance)} features"),
            ("AI Climate Intelligence", f"Consensus driver strength: {max(bundle.variable_importance.values()):.1%}", f"Radar coverage: 6 sectors"),
            ("AI Future Explorer", f"Worst/Best: {bundle.q10:.3f}/{bundle.q90:.3f}", f"Expected: {bundle.q50:.3f}"),
            ("AI Operations Planner", f"Expected drought days: {bundle.drought_days:.1f}", f"Water stage: {'Level 3' if bundle.drought_days > 20 else 'Level 2'}"),
            ("AI Emergency Coordinator", f"Hazard ratio: {bundle.hazard_ratio:.3f}", f"Moderate drought in {bundle.hazard_days_to_moderate} days"),
        ]
        html = "<div class='expert-grid'>"
        for title, primary, secondary in cards:
            html += (
                f"<div class='expert-card glass-panel'>"
                f"<h4>{title}</h4>"
                f"<p>{primary}</p>"
                f"<p>{secondary}</p>"
                f"</div>"
            )
        html += "</div>"
        return html

    def render_consensus(self, bundle: PredictionBundle, province: str) -> str:
        risk = bundle.risk_label
        color = risk_color(bundle.consensus_spi)
        return (
            f"<div class='glass-panel' style='padding:16px;border-radius:18px'>"
            f"<div class='section-title'>AI Consensus — {province}</div>"
            f"<div style='display:flex;gap:10px;align-items:center'>"
            f"<div style='font-size:2rem;font-weight:800;color:{color};'>{bundle.consensus_spi:.3f}</div>"
            f"<div style='color:#d9e5f5'>Consensus SPI3 · {risk} · {bundle.drought_label}</div>"
            f"</div>"
            f"</div>"
        )

    def run(self, province: str, rainfall: float, rainfall_anomaly: float, rainfall_intensity: float, min_temperature: float, max_temperature: float, mean_temperature: float, temperature_anomaly: float, pet: float, et0: float, humidity: float, solar_radiation: float, wind_speed: float, seasonal_rainfall_3m: float, seasonal_rainfall_6m: float, progress: gr.Progress = gr.Progress(track_tqdm=True)):
        try:
            progress(0.05, desc="Validating climate twin inputs")
            climate_values = {
                "rainfall": safe_float(rainfall),
                "rainfall_anomaly": safe_float(rainfall_anomaly),
                "rainfall_intensity": safe_float(rainfall_intensity),
                "min_temperature": safe_float(min_temperature),
                "max_temperature": safe_float(max_temperature),
                "mean_temperature": safe_float(mean_temperature),
                "temperature_anomaly": safe_float(temperature_anomaly),
                "pet": safe_float(pet),
                "et0": safe_float(et0),
                "humidity": safe_float(humidity),
                "solar_radiation": safe_float(solar_radiation),
                "wind_speed": safe_float(wind_speed),
                "seasonal_rainfall_3m": safe_float(seasonal_rainfall_3m),
                "seasonal_rainfall_6m": safe_float(seasonal_rainfall_6m),
            }
            validate_inputs(climate_values)

            progress(0.35, desc="Running the NIWIS ensemble")
            bundle = self.predictor.predict(climate_values)

            progress(0.65, desc="Generating charts and recommendations")
            recommendation_engine = RecommendationEngine(
                risk=bundle.risk_label,
                consensus_spi=bundle.consensus_spi,
                drought_days=bundle.drought_days,
                hazard_ratio=bundle.hazard_ratio,
            )
            recommendation_html = recommendation_engine.to_html()

            risk_plot = build_risk_gauge(bundle.consensus_spi)
            trend_plot = build_trend_chart(bundle.consensus_spi, bundle.q50)
            future_cone_plot = build_future_cone(bundle.q10, bundle.q50, bundle.q90)
            consensus_plot = build_consensus_chart(
                [bundle.linear, bundle.multiple, bundle.polynomial, bundle.ridge, bundle.lasso, bundle.elastic],
                bundle.consensus_spi,
            )
            importance_plot = build_variable_importance(bundle.variable_importance)
            radar_plot = build_radar_chart(bundle.variable_importance)
            hazard_plot = build_hazard_timeline(bundle.hazard_ratio, bundle.hazard_days_to_moderate, bundle.hazard_days_to_severe)
            countdown_plot = build_drought_countdown(bundle.consensus_spi, bundle.drought_days, bundle.hazard_days_to_severe)
            climate_health_plot = build_climate_health_dashboard(
                rainfall=rainfall,
                rainfall_anomaly=rainfall_anomaly,
                rainfall_intensity=rainfall_intensity,
                min_temperature=min_temperature,
                max_temperature=max_temperature,
                mean_temperature=mean_temperature,
                temperature_anomaly=temperature_anomaly,
                pet=pet,
                et0=et0,
                humidity=humidity,
                solar_radiation=solar_radiation,
                wind_speed=wind_speed,
                seasonal_rainfall_3m=seasonal_rainfall_3m,
                seasonal_rainfall_6m=seasonal_rainfall_6m,
                risk_label=bundle.risk_label,
                consensus_spi=bundle.consensus_spi,
                drought_days=bundle.drought_days,
                hazard_ratio=bundle.hazard_ratio,
            )

            status_html = (
                f"<div class='glass-panel' style='padding:12px 14px;border-radius:16px;'>"
                f"<strong>NIWIS live state:</strong> {'Stable' if bundle.confidence_score > 70 else 'Monitoring'} · "
                f"Consensus SPI3 {bundle.consensus_spi:.3f} · {bundle.drought_label}"
                f"</div>"
            )

            return (
                self.render_consensus(bundle, province),
                _kpi_card("Province", province, "#4CC9F0"),
                _kpi_card("Current SPI3", f"{bundle.consensus_spi:.3f}", "#4CC9F0"),
                _kpi_card("Risk", bundle.risk_label, risk_color(bundle.consensus_spi)),
                _kpi_card("Confidence", f"{bundle.confidence_score:.1f}%", "#6EE7B7"),
                _kpi_card("Expected Drought Days", f"{bundle.drought_days:.1f}", "#FFD166"),
                _kpi_card("Hazard Ratio", f"{bundle.hazard_ratio:.3f}", "#FF6B6B"),
                status_html,
                self.render_experts(bundle),
                recommendation_html,
                risk_plot,
                trend_plot,
                future_cone_plot,
                consensus_plot,
                importance_plot,
                climate_health_plot,
                radar_plot,
                hazard_plot,
                countdown_plot,
            )
        except Exception as exc:
            logger.exception("NIWIS dashboard callback failed")
            empty_bundle = PredictionBundle(
                linear=-0.8,
                multiple=-0.8,
                polynomial=-0.8,
                ridge=-0.8,
                lasso=-0.8,
                elastic=-0.8,
                q10=-1.2,
                q50=-0.9,
                q90=-0.5,
                drought_days=14.0,
                hazard_ratio=1.4,
                consensus_spi=-0.8,
                confidence_score=58.0,
                risk_label="Moderate",
                drought_label="Moderate Drought",
                variable_importance={"Rainfall": 0.20, "Temperature": 0.18, "Humidity": 0.15, "Wind": 0.12, "PET": 0.13, "Seasonal Rainfall": 0.22},
                hazard_days_to_moderate=12,
                hazard_days_to_severe=20,
            )
            error_html = (
                f"<div class='glass-panel' style='padding:14px;border-radius:16px;color:#fda4af;'>"
                f"<strong>System warning:</strong> {exc}<br/>"
                "The fallback monitoring state is now active."
                f"</div>"
            )
            return (
                self.render_consensus(empty_bundle, province),
                _kpi_card("Province", province, "#4CC9F0"),
                _kpi_card("Current SPI3", "-0.800", "#4CC9F0"),
                _kpi_card("Risk", "Moderate", "#FFD166"),
                _kpi_card("Confidence", "58.0%", "#6EE7B7"),
                _kpi_card("Expected Drought Days", "14.0", "#FFD166"),
                _kpi_card("Hazard Ratio", "1.400", "#FF6B6B"),
                error_html,
                self.render_experts(empty_bundle),
                "<div class='recommendations-grid'><div class='recommendation-card'><div class='recommendation-body'>Fallback mode enabled due to a runtime error. Consult logs for the fault details.</div></div></div>",
                build_risk_gauge(empty_bundle.consensus_spi),
                build_trend_chart(empty_bundle.consensus_spi, empty_bundle.q50),
                build_future_cone(empty_bundle.q10, empty_bundle.q50, empty_bundle.q90),
                build_consensus_chart([empty_bundle.linear, empty_bundle.multiple, empty_bundle.polynomial, empty_bundle.ridge, empty_bundle.lasso, empty_bundle.elastic], empty_bundle.consensus_spi),
                build_variable_importance(empty_bundle.variable_importance),
                build_radar_chart(empty_bundle.variable_importance),
                build_hazard_timeline(empty_bundle.hazard_ratio, empty_bundle.hazard_days_to_moderate, empty_bundle.hazard_days_to_severe),
                build_drought_countdown(empty_bundle.consensus_spi, empty_bundle.drought_days, empty_bundle.hazard_days_to_severe),
                build_climate_health_dashboard(
                    rainfall=0,
                    rainfall_anomaly=0,
                    rainfall_intensity=0,
                    min_temperature=0,
                    max_temperature=0,
                    mean_temperature=0,
                    temperature_anomaly=0,
                    pet=0,
                    et0=0,
                    humidity=0,
                    solar_radiation=0,
                    wind_speed=0,
                    seasonal_rainfall_3m=0,
                    seasonal_rainfall_6m=0,
                    risk_label=empty_bundle.risk_label,
                    consensus_spi=empty_bundle.consensus_spi,
                    drought_days=empty_bundle.drought_days,
                    hazard_ratio=empty_bundle.hazard_ratio,
                ),
            )


ui = NIWISDashboard()

with gr.Blocks(title="NIWIS AI") as demo:
    gr.HTML(
        """
        <div class='niwis-shell'>
            <div style='display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;'>
                <div>
                    <div style='font-size:2rem;font-weight:800;color:#fff;'>NIWIS AI</div>
                    <div style='color:#a8b8d6;'>National Integrated Weather Intelligence System · South Africa Drought Digital Twin</div>
                </div>
                <div class='glass-panel' style='padding:10px 14px;border-radius:16px;'>Live AI Operations · Real-Time Decision Support</div>
            </div>
        </div>
        """
    )

    with gr.Row():
        province = gr.Dropdown(
            choices=["Eastern Cape", "Free State", "Gauteng", "KwaZulu-Natal", "Limpopo", "Mpumalanga", "North West", "Northern Cape", "Western Cape"],
            value="Eastern Cape",
            label="Province",
        )

    with gr.Row():
        with gr.Column(scale=2):
            with gr.Column(scale=1):
                consensus_html = gr.HTML(value="<div class='glass-panel' style='padding:16px;border-radius:18px'>Creating live consensus...</div>")
                status_html = gr.HTML(value="<div class='glass-panel' style='padding:12px 14px;border-radius:16px'>Loading NIWIS AI...</div>")

        with gr.Column(scale=1):
            rainfall = gr.Number(value=42.5, label="Rainfall (mm)")
            rainfall_anomaly = gr.Number(value=5.0, label="Rainfall Anomaly")
            rainfall_intensity = gr.Number(value=8.2, label="Rainfall Intensity")
            humidity = gr.Number(value=54.0, label="Humidity (%)")
            min_temperature = gr.Number(value=12.4, label="Min Temperature (°C)")
            max_temperature = gr.Number(value=27.0, label="Max Temperature (°C)")
            mean_temperature = gr.Number(value=19.7, label="Mean Temperature (°C)")
            temperature_anomaly = gr.Number(value=1.2, label="Temperature Anomaly")
            pet = gr.Number(value=5.6, label="PET")
            et0 = gr.Number(value=4.1, label="ET0")
            solar_radiation = gr.Number(value=240.0, label="Solar Radiation")
            wind_speed = gr.Number(value=6.4, label="Wind Speed")
            seasonal_rainfall_3m = gr.Number(value=130.0, label="Seasonal Rainfall 3M")
            seasonal_rainfall_6m = gr.Number(value=310.0, label="Seasonal Rainfall 6M")

    with gr.Row():
        kpi_province = gr.HTML(value=_kpi_card("Province", "Eastern Cape", "#4CC9F0"))
        kpi_spi = gr.HTML(value=_kpi_card("Current SPI3", "-0.800", "#4CC9F0"))
        kpi_risk = gr.HTML(value=_kpi_card("Risk", "Moderate", "#FFD166"))
        kpi_confidence = gr.HTML(value=_kpi_card("Confidence", "58.0%", "#6EE7B7"))
        kpi_drought_days = gr.HTML(value=_kpi_card("Expected Drought Days", "14.0", "#FFD166"))
        kpi_hazard = gr.HTML(value=_kpi_card("Hazard Ratio", "1.400", "#FF6B6B"))

    with gr.Row():
        with gr.Column(scale=2):
            gr.HTML("<div class='section-title'>Operational Visuals</div>")
            with gr.Row():
                risk_gauge = gr.Plot(label="Risk Gauge")
                trend_chart = gr.Plot(label="Trend Chart")
            with gr.Row():
                future_cone = gr.Plot(label="Future Cone")
                consensus_chart = gr.Plot(label="AI Consensus Chart")
            with gr.Row():
                importance_chart = gr.Plot(label="Variable Importance")
                climate_dashboard = gr.Plot(label="Climate Health Dashboard")
            with gr.Row():
                radar_chart = gr.Plot(label="Radar Chart")
                hazard_chart = gr.Plot(label="Hazard Timeline")
            with gr.Row():
                countdown_chart = gr.Plot(label="Drought Countdown")

        with gr.Column(scale=1):
            gr.HTML("<div class='section-title'>AI Team Outputs</div>")
            expert_panel = gr.HTML(value="<div class='expert-grid'><div class='expert-card glass-panel'>Loading AI team...</div></div>")
            gr.HTML("<div class='section-title'>AI Recommendations</div>")
            recommendations_panel = gr.HTML(value="<div class='recommendations-grid'><div class='recommendation-card'><div class='recommendation-body'>Loading scenario recommendations...</div></div></div>")

    all_inputs = [
        province,
        rainfall,
        rainfall_anomaly,
        rainfall_intensity,
        min_temperature,
        max_temperature,
        mean_temperature,
        temperature_anomaly,
        pet,
        et0,
        humidity,
        solar_radiation,
        wind_speed,
        seasonal_rainfall_3m,
        seasonal_rainfall_6m,
    ]

    outputs = [
        consensus_html,
        kpi_province,
        kpi_spi,
        kpi_risk,
        kpi_confidence,
        kpi_drought_days,
        kpi_hazard,
        status_html,
        expert_panel,
        recommendations_panel,
        risk_gauge,
        trend_chart,
        future_cone,
        consensus_chart,
        importance_chart,
        climate_dashboard,
        radar_chart,
        hazard_chart,
        countdown_chart,
    ]

    for component in all_inputs:
        component.change(
            fn=ui.run,
            inputs=all_inputs,
            outputs=outputs,
        )

    demo.load(
        fn=ui.run,
        inputs=all_inputs,
        outputs=outputs,
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        share=False,
        css=CSS,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="green"),
    )