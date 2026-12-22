"""Lance les agents du SMA.

    python -m agents.run_agents                       # CNN et décision réels
    python -m agents.run_agents --mock-cnn --mock-decision
"""
import argparse
import asyncio

import spade

from agents import config
from agents.classification_agent import ClassificationAgent
from agents.coordinator import CoordinatorAgent
from agents.explainability_agent import ExplainabilityAgent
from agents.learning_agent import LearningAgent
from agents.quality_agent import QualityAgent


def build_agents(mock_cnn: bool, mock_decision: bool) -> dict:
    """Crée les agents (sans les démarrer)."""
    if mock_decision:
        from agents.mock_decision_agent import MockDecisionAgent as Decision
    else:
        from agents.decision_agent import DecisionAgent as Decision  # Membre 3
    return {
        "coordinator": CoordinatorAgent(config.COORDINATOR_JID, config.PASSWORD),
        "decision": Decision(config.DECISION_JID, config.PASSWORD),
        "quality": QualityAgent(config.QUALITY_JID, config.PASSWORD),
        "classification": ClassificationAgent(config.CLASSIFICATION_JID,
                                              config.PASSWORD, mock=mock_cnn),
        "explainability": ExplainabilityAgent(config.EXPLAINABILITY_JID,
                                              config.PASSWORD, mock=mock_cnn),
        "learning": LearningAgent(config.LEARNING_JID, config.PASSWORD, mock=mock_cnn),
    }


async def main(mock_cnn: bool, mock_decision: bool):
    agents = build_agents(mock_cnn, mock_decision)
    for name, agent in agents.items():
        await agent.start(auto_register=True)
        print(f"[ok] {name} démarré")
    print("SMA prêt. Ctrl+C pour arrêter.")
    try:
        while True:
            await asyncio.sleep(1)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        for agent in agents.values():
            await agent.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock-cnn", action="store_true")
    ap.add_argument("--mock-decision", action="store_true")
    a = ap.parse_args()
    spade.run(main(a.mock_cnn, a.mock_decision))
