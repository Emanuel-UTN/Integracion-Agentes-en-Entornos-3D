# Fábrica y registro de los 8 agentes (A0..A6)

from typing import Dict

from agents.base_agent import BaseCognitiveAgent
from agents.variants import (
    CausalDualHeadAgent,
    EpisodicV9PlusAgent,
    HybridBestAgent,
    RobustSemanticsAgent,
    SpatialBatchAgent,
    SpatialCoordsAgent,
    TokenMinimalAgent,
    VoyagerSynthAgent,
    VoyagerSynthLiteAgent,
)
from inference import KevClient

AGENT_CLASSES = {
    "A0": BaseCognitiveAgent,
    "A1a": SpatialCoordsAgent,
    "A1b": SpatialBatchAgent,
    "A2": EpisodicV9PlusAgent,
    "A3": RobustSemanticsAgent,
    "A4": CausalDualHeadAgent,
    "A5": TokenMinimalAgent,
    "A6": HybridBestAgent,
    "A7": VoyagerSynthAgent,
    "A7_Lite": VoyagerSynthLiteAgent,
}


def build_agent_registry(llm: KevClient) -> Dict[str, BaseCognitiveAgent]:
    return {agent_id: cls(llm) for agent_id, cls in AGENT_CLASSES.items()}