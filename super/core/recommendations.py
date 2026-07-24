from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence


@dataclass(frozen=True)
class RecommendationCard:
    sector: str
    title: str
    body: str
    priority: str


class RecommendationEngine:
    """Generate sector-aware drought response recommendations."""

    def __init__(self, risk: str, consensus_spi: float, drought_days: float, hazard_ratio: float) -> None:
        self.risk = risk
        self.consensus_spi = consensus_spi
        self.drought_days = drought_days
        self.hazard_ratio = hazard_ratio

    def generate(self) -> List[RecommendationCard]:
        recommendations: List[RecommendationCard] = []

        if self.consensus_spi >= -0.5:
            primary = "Monitor and continue system readiness"
        elif self.consensus_spi >= -1.0:
            primary = "Raise public awareness and tighten demand management"
        elif self.consensus_spi >= -1.5:
            primary = "Introduce controlled water restrictions and irrigation curbs"
        else:
            primary = "Activate emergency drought response and prioritize relief allocation"

        recommendations.extend(
            [
                RecommendationCard(
                    sector="Farmers",
                    title="Field Response",
                    body=f"Adopt deficit irrigation, crop stress monitoring, and early harvest timing. {primary}",
                    priority="High" if self.consensus_spi < -0.5 else "Medium",
                ),
                RecommendationCard(
                    sector="Municipalities",
                    title="Demand Management",
                    body="Reduce non-essential consumption, accelerate leak detection, and secure emergency contingency reserves.",
                    priority="High" if self.consensus_spi < -1.0 else "Medium",
                ),
                RecommendationCard(
                    sector="Water Authorities",
                    title="Operations",
                    body="Increase reservoir balancing, prioritise critical allocations, and review cross-basin transfer schedules.",
                    priority="High" if self.consensus_spi < -1.0 else "Medium",
                ),
                RecommendationCard(
                    sector="Government",
                    title="Policy Coordination",
                    body="Trigger drought relief procedures, align inter-department response, and publish advisory notices.",
                    priority="High" if self.consensus_spi < -1.5 else "Medium",
                ),
                RecommendationCard(
                    sector="Disaster Management",
                    title="Preparedness",
                    body="Stage response teams, pre-position relief logistics, and target vulnerable districts for rapid support.",
                    priority="High" if self.consensus_spi < -1.0 else "Medium",
                ),
                RecommendationCard(
                    sector="Livestock",
                    title="Animal Welfare",
                    body="Shift to feed reserves, monitor water access points, and protect herds from heat stress and grazing losses.",
                    priority="High" if self.consensus_spi < -0.5 else "Medium",
                ),
            ]
        )

        return recommendations

    def to_html(self) -> str:
        cards: List[str] = []
        for card in self.generate():
            cards.append(
                f"""
                <div class='recommendation-card'>
                    <div class='recommendation-card-header'>
                        <div>
                            <div class='recommendation-sector'>{card.sector}</div>
                            <div class='recommendation-title'>{card.title}</div>
                        </div>
                        <span class='recommendation-priority'>{card.priority}</span>
                    </div>
                    <div class='recommendation-body'>{card.body}</div>
                </div>
                """
            )
        return "<div class='recommendations-grid'>" + "".join(cards) + "</div>"
