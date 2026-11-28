# Contratos Pydantic (Unity <-> Python) con soporte multi-meta

from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class StartRunRequest(BaseModel):
    run_id: str = "dev_run"
    phase: str = "dev"  # "dev" | "validation_blind"
    notes: str = ""
    resume: bool = False

class PositionXZ(BaseModel):
    x: float = 0.0
    z: float = 0.0


class EntityStateDTO(BaseModel):
    id: str
    type: str
    description: str
    x: float = 0.0
    z: float = 0.0
    distance_m: float = 999.0
    is_reachable: bool = True


class StartEpisodeRequest(BaseModel):
    agent_id: str = "A0"
    scenario_id: str = "E1"
    seed: int = 0
    episode_index: int = 1
    mission: str = ""
    optimal_distance_m: float = 0.0
    reset_long_term_memory: bool = False
    # Opcional: roles reales del generador procedural SOLO para métricas (nunca se pasan al modelo)
    ground_truth_roles: Dict[str, str] = Field(default_factory=dict)


class PlanGoalRequest(BaseModel):
    agent_id: str = "A0"
    scenario_id: str = "E1"
    mission: str = ""
    event_type: str = "MISSION_START"
    agent_position: PositionXZ = Field(default_factory=PositionXZ)
    inventory: List[str] = Field(default_factory=list)
    last_observation: str = ""
    last_interacted_id: str = ""
    last_interaction_succeeded: Optional[bool] = None
    newly_spotted: List[EntityStateDTO] = Field(default_factory=list)
    remembered_entities: List[EntityStateDTO] = Field(default_factory=list)


class DecisionTelemetryDTO(BaseModel):
    tokens_q1: int = 0
    tokens_precond: int = 0
    tokens_q2: int = 0
    tokens_total: int = 0
    calls_q1: int = 0
    calls_precond: int = 0
    calls_q2: int = 0
    latency_s: float = 0.0
    confidence_q2: float = 1.0
    applied_rule: str = "NONE"
    used_batch: bool = False


class PlanGoalResponse(BaseModel):
    directive: str  # "INTERACT_TARGET" | "INTERACT_BATCH" | "EXPLORE"
    target_id: str
    target_queue: List[str] = Field(default_factory=list)
    target_type: str
    useful_ids: List[str] = Field(default_factory=list)
    useless_ids: List[str] = Field(default_factory=list)
    hazard_ids: List[str] = Field(default_factory=list)
    thought: str = ""
    telemetry: DecisionTelemetryDTO = Field(default_factory=DecisionTelemetryDTO)


class EndEpisodeRequest(BaseModel):
    agent_id: str = "A0"
    scenario_id: str = "E1"
    seed: int = 0
    episode_index: int = 1
    success: bool = False
    termination_reason: str = "COMPLETED"  # COMPLETED | TIMEOUT | STALLED | LOOP | HAZARD_FAIL
    wall_time_s: float = 0.0
    distance_traveled_m: float = 0.0
    optimal_distance_m: float = 0.0
    subgoals_completed: int = 0
    subgoals_total: int = 0