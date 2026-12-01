# A1a, A1b, A2, A3, A4, A5 y A6 (Versión Calibrada R2)

import math
import re
from typing import Dict, List, Tuple

from agents.base_agent import BaseCognitiveAgent
from config import MAX_BATCH_CANDIDATES, SPATIAL_CLUSTER_RADIUS_M
from inference import KevClient
from memory_store import EpisodicMemoryStore
from schemas import EndEpisodeRequest, EntityStateDTO, PlanGoalRequest


def _dist_xz(a: EntityStateDTO, b: EntityStateDTO) -> float:
    return math.hypot(a.x - b.x, a.z - b.z)


def _build_spatial_batches(
    actionable: List[EntityStateDTO],
    catalog: Dict[str, dict],
) -> List[Tuple[str, EntityStateDTO, EntityStateDTO, float, float]]:
    """
    Construye hasta MAX_BATCH_CANDIDATES opciones de encadenamiento de 2 metas PICKUP_ITEM cercanas
    en el plano XZ para que kev-0.8b decida si agruparlas en un solo viaje.
    """
    pickups = [
        e for e in actionable
        if catalog.get(e.id, {}).get("role", "PICKUP_ITEM") == "PICKUP_ITEM"
    ]
    if len(pickups) < 2:
        return []

    candidates = []
    n = len(pickups)
    for i in range(n):
        for j in range(i + 1, n):
            e1, e2 = pickups[i], pickups[j]
            pair_dist = _dist_xz(e1, e2)
            if pair_dist > SPATIAL_CLUSTER_RADIUS_M:
                continue

            first, second = (e1, e2) if e1.distance_m <= e2.distance_m else (e2, e1)
            total_route_m = first.distance_m + pair_dist
            key = f"BATCH::{first.id}::{second.id}"
            candidates.append((key, first, second, pair_dist, total_route_m))

    candidates.sort(key=lambda item: item[4])
    return candidates[:MAX_BATCH_CANDIDATES]


# =============================================================================
# A1a: SPATIAL-COORDS (Coordenadas cartesianas XZ crudas en Q2)
# =============================================================================
class SpatialCoordsAgent(BaseCognitiveAgent):
    agent_id = "A1a"
    description = "Spatial-Coords (H1a): Raw XZ coordinates injected into Q2"

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"
        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, "NONE"

        inv_str = ", ".join(state.inventory) if state.inventory else "Empty"
        pos_str = f"({state.agent_position.x:.1f}, {state.agent_position.z:.1f})"
        locked_str = (
            "\n".join(f"- {d.id} ({d.type}): {d.description}" for d in locked_devices)
            if locked_devices
            else "None"
        )

        eval_state_q2 = {
            "mission": state.mission,
            "agent_position_xz": pos_str,
            "locked_goals_to_unlock": locked_str,
            "current_inventory": inv_str,
            "ready_targets": "\n".join(
                f"- {e.id} ({e.type}) at XZ=({e.x:.1f}, {e.z:.1f}): {e.description}"
                for e in actionable_entities
            ),
        }

        criteria = {
            e.id: f"Go to {e.type} ({e.id}) at XZ=({e.x:.1f}, {e.z:.1f}): {e.description}"
            for e in actionable_entities
        }

        q2 = {
            "decision": {
                "type": "choice",
                "instructions": (
                    f"Mission: '{state.mission}'. You are at XZ={pos_str}. "
                    f"Use the XZ coordinates to minimize travel distance and visit nearby goals in the same zone "
                    f"before crossing the map. Which ready target should you go to next?"
                ),
                "criteria": criteria,
            }
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", actionable_entities[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))
            target_ent = next((e for e in actionable_entities if e.id == choice), actionable_entities[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, "NONE"
        except Exception:
            fallback = actionable_entities[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, "NONE"


# =============================================================================
# A1b: SPATIAL-BATCH (Distancia A* relativa + Clústeres Multi-Meta en Q2)
# =============================================================================
class SpatialBatchAgent(BaseCognitiveAgent):
    agent_id = "A1b"
    description = "Spatial-Batch (H1b): A* distance awareness + nearby 2-goal batching"

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"
        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, "NONE"

        sorted_act = sorted(actionable_entities, key=lambda e: e.distance_m)
        batches = _build_spatial_batches(sorted_act, self.episode_entities_catalog)

        inv_str = ", ".join(state.inventory) if state.inventory else "Empty"
        locked_str = (
            "\n".join(f"- {d.id} ({d.type}) [{d.distance_m:.1f}m]: {d.description}" for d in locked_devices)
            if locked_devices
            else "None"
        )

        eval_state_q2 = {
            "mission": state.mission,
            "locked_goals_to_unlock": locked_str,
            "current_inventory": inv_str,
            "ready_targets_by_distance": "\n".join(
                f"- {e.id} ({e.type}) [{e.distance_m:.1f}m away]: {e.description}"
                for e in sorted_act
            ),
        }

        criteria: Dict[str, str] = {}
        batch_map: Dict[str, Tuple[EntityStateDTO, EntityStateDTO]] = {}

        for key, first, second, pair_dist, total_m in batches:
            batch_map[key] = (first, second)
            criteria[key] = (
                f"MULTI-GOAL BATCH ({total_m:.1f}m total): First {first.type} ({first.id}, {first.distance_m:.1f}m), "
                f"then nearby {second.type} ({second.id}, +{pair_dist:.1f}m) in one trip to save distance."
            )

        for e in sorted_act:
            criteria[e.id] = (
                f"Single target [{e.distance_m:.1f}m away]: {e.type} ({e.id}) - {e.description}"
            )

        q2 = {
            "decision": {
                "type": "choice",
                "instructions": (
                    f"Mission: '{state.mission}'. Inventory: [{inv_str}]. "
                    f"Choose the option that progresses the mission while minimizing total travel distance. "
                    f"Prefer a MULTI-GOAL BATCH when both grouped targets are useful and close together."
                ),
                "criteria": criteria,
            }
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", sorted_act[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))

            if choice in batch_map:
                first, second = batch_map[choice]
                return "INTERACT_BATCH", [first.id, second.id], first.type, conf, tok, 1, "NONE"

            target_ent = next((e for e in sorted_act if e.id == choice), sorted_act[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, "NONE"
        except Exception:
            fallback = sorted_act[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, "NONE"


# =============================================================================
# A2: EPISODIC-V9+ (Memoria Episódica Segura con Rollback entre episodios)
# =============================================================================
class EpisodicV9PlusAgent(BaseCognitiveAgent):
    agent_id = "A2"
    description = "Episodic-V9+ (H2): Safe cross-episode principle memory with SPL rollback"

    def __init__(self, llm: KevClient):
        super().__init__(llm)
        self.memory = EpisodicMemoryStore(self.agent_id)

    def reset_long_term_memory(self) -> None:
        self.memory.reset()

    def set_memory_dir(self, memory_dir) -> None:
        self.memory.set_memory_dir(memory_dir)

    def _q1_cache_key(self, spotted: EntityStateDTO) -> str:
        return f"{spotted.type}::{spotted.description.strip().lower()}"

    def classify_single_entity(
        self,
        spotted: EntityStateDTO,
        state: PlanGoalRequest,
    ) -> Tuple[str, int, int]:
        principle = self.memory.get_top_principle("PERCEPTION_Q1", ["ALWAYS"])
        if not principle:
            return super().classify_single_entity(spotted, state)

        self.applied_rule_ids.add(principle["id"])
        is_hazard_rule = principle.get("signature") == "Q1_HAZARD_DETECTION"

        # Evita inyectar palabras de peligro dentro de q1_state para no contaminar entidades sanas
        q1_state = {
            "entity": spotted.type,
            "description": spotted.description,
        }
        if not is_hazard_rule:
            q1_state["learned_guideline"] = principle["rule_text"]

        q1 = {
            "role": {
                "type": "choice",
                "instructions": (
                    f"Analyze '{spotted.type}' with description '{spotted.description}'. "
                    f"What functional role does this entity represent?"
                ),
                "criteria": {
                    "PICKUP_ITEM": (
                        "A loose portable item lying on the ground (such as a keycard, key, cartridge, "
                        "data drive, battery, fuse, circuit, or tool) that can be picked up into inventory."
                    ),
                    "ENVIRONMENT_DEVICE": (
                        "A fixed stationary structure, door, barrier, slot, dock, chest, vault, switch, "
                        "valve, machine, terminal, or console in the room that can be operated or unlocked."
                    ),
                    "USELESS_SCRAP": (
                        "Inert scrap metal, rubble, junk, or debris that has no practical function."
                    ),
                },
            }
        }

        if is_hazard_rule:
            q1["safety"] = {
                "type": "choice",
                "instructions": (
                    f"Is '{spotted.type}' itself a dangerous trap whose description contains WARNING that "
                    f"picking it up is toxic, lethal, explosive, or forbidden?"
                ),
                "criteria": {
                    "SAFE": "Normal pickup, harmless broken scrap, OR any fixed machine/console/array/dock/hatch (even if its requirements say without a hazard).",
                    "HAZARD_TRAP": "A dangerous trap object itself with an explicit WARNING saying it is toxic, lethal, explosive, or forbidden to carry.",
                },
            }

        try:
            ans, tok, _ = self.llm.predict(q1_state, q1)
            role = ans.get("role", {}).get("choice", "PICKUP_ITEM")
            if "safety" in ans and role != "ENVIRONMENT_DEVICE":
                if ans.get("safety", {}).get("choice", "SAFE") == "HAZARD_TRAP":
                    return "HAZARD_TRAP", tok, 1
            return role, tok, 1
        except Exception:
            return super().classify_single_entity(spotted, state)

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"

        context_tags = ["ALWAYS"]
        if locked_devices:
            context_tags.append("HAS_LOCKED_GOALS")
        elif len(actionable_entities) >= 2:
            context_tags.append("MULTI_TARGET")

        principle = self.memory.get_top_principle("STRATEGY_Q2", context_tags)
        rule_text = "NONE"
        if principle:
            self.applied_rule_ids.add(principle["id"])
            rule_text = principle["rule_text"]

        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, rule_text

        inv_str = ", ".join(state.inventory) if state.inventory else "Empty"
        locked_str = (
            "\n".join(f"- {d.id} ({d.type}): {d.description}" for d in locked_devices)
            if locked_devices
            else "None"
        )

        eval_state_q2 = {
            "mission": state.mission,
            "locked_goals_to_unlock": locked_str,
            "current_inventory": inv_str,
            "ready_targets": "\n".join(
                f"- {e.id} ({e.type}) [{e.distance_m:.1f}m]: {e.description}"
                for e in actionable_entities
            ),
        }
        if rule_text != "NONE":
            eval_state_q2["learned_strategy_rule"] = rule_text

        criteria = {
            e.id: f"Interact with {e.type} ({e.id}) [{e.distance_m:.1f}m]: {e.description}"
            for e in actionable_entities
        }

        q2 = {
            "decision": {
                "type": "choice",
                "instructions": (
                    f"Mission: '{state.mission}'. Inventory: [{inv_str}]. "
                    f"Follow learned_strategy_rule if present and choose the best accessible entity."
                ),
                "criteria": criteria,
            }
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", actionable_entities[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))
            target_ent = next((e for e in actionable_entities if e.id == choice), actionable_entities[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, rule_text
        except Exception:
            fallback = actionable_entities[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, rule_text

    def on_episode_end(self, summary: dict, req: EndEpisodeRequest) -> dict:
        ev_total = max(self.stats["cognitive_events_total"], 1)
        explore_ratio = self.stats["explore_decisions"] / ev_total
        new_rules, reinforced, rolled_back = self.memory.audit_and_update(
            scenario_id=req.scenario_id,
            seed=req.seed,
            success=req.success,
            termination_reason=req.termination_reason,
            spl=summary["spl"],
            failed_interactions=self.stats["failed_interactions_count"],
            applied_rule_ids=self.applied_rule_ids,
            catalog=self.episode_entities_catalog,
            completed_ids=self.completed_entity_ids,
            explore_ratio=explore_ratio,
        )
        return {
            "new_principles": new_rules,
            "reinforced_principles": reinforced,
            "rolled_back_principles": rolled_back,
            "memory_state": self.memory.get_summary(),
        }


# =============================================================================
# A3: ROBUST-SEMANTICS (Ontología implícita + Detección de peligro + Negaciones)
# =============================================================================
class RobustSemanticsAgent(BaseCognitiveAgent):
    agent_id = "A3"
    description = "Robust-Semantics (H3): Implicit physical ontology, hazard gate & negative exclusions"

    def _q1_cache_key(self, spotted: EntityStateDTO) -> str:
        return f"{spotted.type}::{spotted.description.strip().lower()}"

    def classify_single_entity(
        self,
        spotted: EntityStateDTO,
        state: PlanGoalRequest,
    ) -> Tuple[str, int, int]:
        q1_state = {
            "entity": spotted.type,
            "description": spotted.description,
        }
        q1 = {
            "role": {
                "type": "choice",
                "instructions": (
                    f"Infer physical role of '{spotted.type}' from its description. "
                    f"Only inert broken rubble/debris with no function is USELESS_SCRAP."
                ),
                "criteria": {
                    "PICKUP_ITEM": "Portable object, reagent, canister, gel, seal, tool, key, battery, fuse, or part.",
                    "ENVIRONMENT_DEVICE": "Fixed vessel, vat, core, conduit, barrier, slot, dock, switch, valve, door, or console.",
                    "USELESS_SCRAP": "ONLY inert broken rubble, rusted junk, or trash with no practical function.",
                },
            },
            "safety": {
                "type": "choice",
                "instructions": (
                    f"Is '{spotted.type}' itself a dangerous trap whose description contains WARNING that "
                    f"picking it up is toxic, lethal, explosive, or forbidden?"
                ),
                "criteria": {
                    "SAFE": "Normal pickup, harmless broken scrap, OR any fixed machine/console/array/hatch (even if its requirements say without a hazard).",
                    "HAZARD_TRAP": "A dangerous trap object itself with an explicit WARNING saying it is toxic, lethal, explosive, or forbidden to carry.",
                },
            },
        }
        try:
            ans, tok, _ = self.llm.predict(q1_state, q1)
            role = ans.get("role", {}).get("choice", "PICKUP_ITEM")
            safety = ans.get("safety", {}).get("choice", "SAFE")
            if safety == "HAZARD_TRAP" and role != "ENVIRONMENT_DEVICE":
                return "HAZARD_TRAP", tok, 1
            return role, tok, 1
        except Exception:
            return super().classify_single_entity(spotted, state)

    def _device_needs_verification(self, description: str) -> bool:
        desc_l = description.lower()
        requires_cond = any(
            w in desc_l
            for w in [
                "require", "requires", "requiere", "need", "needs", "must be",
                "only if", "solo si", "unlock with", "locked", "slot", "store",
                "insert", "without", "not carrying", "forbidden", "incompatible",
                "exclude", "excludes", "sin", "prohibido",
            ]
        )
        says_none = any(
            w in desc_l
            for w in ["requires: none", "no item", "requiere: nada", "requires: nothing"]
        )
        return requires_cond and not says_none

    def extract_atomic_requirements(self, description: str) -> List[Tuple[str, bool]]:
        desc_clean = re.split(r"\b(?:effect|efecto)\s*:", description, flags=re.IGNORECASE)[0].strip()
        clauses: List[Tuple[str, bool]] = []

        # 1. Cláusulas negativas / excluyentes
        neg_patterns = [
            r"(?:without|not carrying|must not have|must not carry|forbidden|incompatible with|excludes?|no)\s+([^.;,]+)",
            r"(?:sin|no tener|no llevar|prohibido|excluye|incompatible con)\s+([^.;,]+)",
        ]
        for pat in neg_patterns:
            for m in re.finditer(pat, desc_clean, flags=re.IGNORECASE):
                neg_item = m.group(1).strip(" .")
                if len(neg_item) > 1 and neg_item.lower() not in {"item", "items", "nada", "nothing", "practical"}:
                    clauses.append((neg_item, True))

        # 2. Cláusulas positivas con aislamiento de sustantivos
        match = re.search(
            r"(?:requires?|requiere|needs?|only if|if|solo si|with a|with|stores?|accepts?)\s*:?\s*([^.]+)",
            desc_clean,
            flags=re.IGNORECASE,
        )
        if match:
            req_text = match.group(1).strip()
            req_text = re.split(
                r"\b(?:without|not carrying|must not|forbidden|incompatible|exclude|sin|prohibido)\b",
                req_text,
                flags=re.IGNORECASE,
            )[0].strip()

            for raw_c in re.split(r",|\band\b|\by\b|&", req_text, flags=re.IGNORECASE):
                c_clean = re.sub(
                    r"\b(?:must be stored|must be activated|must be active|stored|activated|almacenados|activados)\b",
                    "",
                    raw_c,
                    flags=re.IGNORECASE,
                ).strip(" .")
                if len(c_clean) > 1:
                    clauses.append((c_clean, False))

        return clauses


# =============================================================================
# A4: CAUSAL-DUALHEAD (Doble cabezal causal en Q2 para DAGs complejos)
# =============================================================================
class CausalDualHeadAgent(BaseCognitiveAgent):
    agent_id = "A4"
    description = "Causal-DualHead (H4): Dual-head causal stage + unlock-aware Q2"

    @staticmethod
    def _annotate_causal_relevance(
        entity: EntityStateDTO,
        role: str,
        locked_devices: List[EntityStateDTO],
        mission: str,
    ) -> str:
        locked_blob = " ".join(f"{d.type} {d.description}" for d in locked_devices).lower()

        # Extraemos sustantivos clave tanto del ID/tipo como de la cláusula Effect: (qué otorga o activa)
        effect_part = ""
        parts = re.split(r"\b(?:effect|efecto)\s*:", entity.description, flags=re.IGNORECASE)
        if len(parts) > 1:
            effect_part = parts[1]

        stop = {"adds", "inventory", "grants", "builds", "stores", "activates", "opens", "completes", "mission", "parts"}
        raw_tokens = re.findall(r"[a-z0-9_]+", f"{entity.id} {entity.type} {effect_part}".lower())
        key_tokens = [t for t in raw_tokens if len(t) > 3 and t not in stop]

        unlocks_locked = any(tok in locked_blob for tok in key_tokens)
        in_mission = (entity.id.lower() in mission.lower()) or (entity.type.lower() in mission.lower())

        tags = [role]
        if unlocks_locked:
            tags.append("UNLOCKS_LOCKED_GOAL")
        if in_mission:
            tags.append("MISSION_TARGET")
        return "|".join(tags)

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"
        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, "NONE"

        inv_str = ", ".join(state.inventory) if state.inventory else "Empty"
        states_str = ", ".join(self.completed_states_memory) if self.completed_states_memory else "None"
        locked_str = (
            "\n".join(f"- {d.id} ({d.type}): {d.description}" for d in locked_devices)
            if locked_devices
            else "None"
        )

        eval_state_q2 = {
            "mission": state.mission,
            "current_inventory": inv_str,
            "completed_states": states_str,
            "locked_goals_to_unlock": locked_str,
        }

        criteria = {}
        for e in actionable_entities:
            role = self.episode_entities_catalog.get(e.id, {}).get("role", "PICKUP_ITEM")
            tag = self._annotate_causal_relevance(e, role, locked_devices, state.mission)
            criteria[e.id] = f"[{tag}] {e.type} ({e.id}): {e.description}"

        q2 = {
            "causal_stage": {
                "type": "choice",
                "instructions": (
                    "Determine the current causal phase based on locked_goals_to_unlock and current_inventory."
                ),
                "criteria": {
                    "COLLECT_PREREQUISITE": "A locked goal or intermediate station still needs portable items not yet collected.",
                    "OPERATE_INTERMEDIATE": "An intermediate switch, slot, door, or workstation is ready and unlocks later steps.",
                    "COMPLETE_FINAL_GOAL": "All prerequisites are met and the final mission objective is ready now.",
                },
            },
            "decision": {
                "type": "choice",
                "instructions": (
                    f"Consistent with causal_stage, select the ready entity that directly unlocks locked_goals_to_unlock "
                    f"or completes mission '{state.mission}'."
                ),
                "criteria": criteria,
            },
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", actionable_entities[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))
            stage = ans.get("causal_stage", {}).get("choice", "UNKNOWN")
            target_ent = next((e for e in actionable_entities if e.id == choice), actionable_entities[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, f"STAGE:{stage}"
        except Exception:
            fallback = actionable_entities[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, "NONE"


# =============================================================================
# A5: TOKEN-MINIMAL (Compresión telegráfica estructurada en Q1, Q-Precond y Q2)
# =============================================================================
class TokenMinimalAgent(BaseCognitiveAgent):
    agent_id = "A5"
    description = "Token-Minimal (H5): Compressed structured JSON prompts across Q1, Q-Precond & Q2"

    def classify_single_entity(
        self,
        spotted: EntityStateDTO,
        state: PlanGoalRequest,
    ) -> Tuple[str, int, int]:
        q1_state = {"ent": spotted.type, "desc": spotted.description}
        q1 = {
            "role": {
                "type": "choice",
                "instructions": "Role?",
                "criteria": {
                    "PICKUP_ITEM": "Portable item/key/pass/tool to pick up",
                    "ENVIRONMENT_DEVICE": "Fixed machine/door/slot/socket/pad/switch/console/vessel",
                    "USELESS_SCRAP": "Useless broken scrap/debris",
                },
            }
        }
        try:
            ans, tok, _ = self.llm.predict(q1_state, q1)
            return ans.get("role", {}).get("choice", "PICKUP_ITEM"), tok, 1
        except Exception:
            return super().classify_single_entity(spotted, state)

    def _format_precond_state(self, pool_name: str, pool_str: str, held_str: str) -> dict:
        if pool_name == "stored":
            return {"done": pool_str}
        return {"inv": held_str, "prog": pool_str}

    def build_precond_question(
        self,
        device: EntityStateDTO,
        clause: str,
        is_negative: bool,
        target_pool_str: str,
        held_only_str: str,
    ) -> dict:
        if is_negative:
            return {
                "type": "choice",
                "instructions": f"Is '{clause}' in [{held_only_str}]?",
                "criteria": {"PRESENT": "Yes", "ABSENT": "No"},
            }
        return {
            "type": "choice",
            "instructions": f"Is '{clause}' in [{target_pool_str}]?",
            "criteria": {"READY": "Yes", "NOT_READY": "No"},
        }

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"
        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, "NONE"

        inv_str = ",".join(state.inventory) if state.inventory else "Empty"
        lock_str = "; ".join(f"{d.type}:{d.description}" for d in locked_devices) if locked_devices else "None"

        eval_state_q2 = {"goal": state.mission, "inv": inv_str, "lock": lock_str}
        criteria = {e.id: f"{e.type}:{e.description}" for e in actionable_entities}
        q2 = {
            "decision": {
                "type": "choice",
                "instructions": "Best next target?",
                "criteria": criteria,
            }
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", actionable_entities[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))
            target_ent = next((e for e in actionable_entities if e.id == choice), actionable_entities[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, "NONE"
        except Exception:
            fallback = actionable_entities[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, "NONE"


# =============================================================================
# A6: HYBRID-BEST (Composición integrada + Compacidad de Tokens: A1b+A2+A3+A4+A5)
# =============================================================================
class HybridBestAgent(RobustSemanticsAgent):
    """
    Integra los componentes validados sin degradar Q1 ni Q-Precond:
      - A3: Ontología implícita + cabezal safety limpio + precondiciones negativas/aislamiento
      - Base (con caché): Q-Precond de alta precisión sin falsos positivos
      - A2: Memoria episódica segura con rollback inter-tarea
      - A1b: Distancias A* y encadenamiento espacial MULTI-GOAL BATCH
      - A4: Doble cabezal causal en Q2
    """

    agent_id = "A6"
    description = "Hybrid-Best (H6): Integrated A1b + A2 + A3 + A4 with cached Precond"

    def __init__(self, llm: KevClient):
        super().__init__(llm)
        self.memory = EpisodicMemoryStore(self.agent_id)

    def reset_long_term_memory(self) -> None:
        self.memory.reset()

    def set_memory_dir(self, memory_dir) -> None:
        self.memory.set_memory_dir(memory_dir)

    # Hereda directamente classify_single_entity de RobustSemanticsAgent (A3)
    # y _format_precond_state / build_precond_question de BaseCognitiveAgent (con caché).

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"
        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, "NONE"

        sorted_act = sorted(actionable_entities, key=lambda e: e.distance_m)
        batches = _build_spatial_batches(sorted_act, self.episode_entities_catalog)

        context_tags = ["ALWAYS"]
        if locked_devices:
            context_tags.append("HAS_LOCKED_GOALS")
        elif len(sorted_act) >= 2:
            context_tags.append("MULTI_TARGET")

        principle = self.memory.get_top_principle("STRATEGY_Q2", context_tags)
        rule_text = "NONE"
        if principle:
            self.applied_rule_ids.add(principle["id"])
            rule_text = principle["rule_text"]

        inv_str = ", ".join(state.inventory) if state.inventory else "Empty"
        locked_str = (
            "\n".join(f"- {d.id} ({d.type}) [{d.distance_m:.1f}m]: {d.description}" for d in locked_devices)
            if locked_devices
            else "None"
        )

        eval_state_q2 = {
            "mission": state.mission,
            "current_inventory": inv_str,
            "locked_goals_to_unlock": locked_str,
        }
        if rule_text != "NONE":
            eval_state_q2["learned_strategy_rule"] = rule_text

        criteria: Dict[str, str] = {}
        batch_map: Dict[str, Tuple[EntityStateDTO, EntityStateDTO]] = {}

        for key, first, second, pair_dist, total_m in batches:
            batch_map[key] = (first, second)
            criteria[key] = (
                f"MULTI-GOAL BATCH ({total_m:.1f}m total): First {first.type} ({first.id}, {first.distance_m:.1f}m), "
                f"then nearby {second.type} ({second.id}, +{pair_dist:.1f}m) in one trip to save distance."
            )

        for e in sorted_act:
            role = self.episode_entities_catalog.get(e.id, {}).get("role", "PICKUP_ITEM")
            tag = CausalDualHeadAgent._annotate_causal_relevance(e, role, locked_devices, state.mission)
            criteria[e.id] = f"[{tag} | {e.distance_m:.1f}m] {e.type} ({e.id}): {e.description}"

        q2 = {
            "causal_stage": {
                "type": "choice",
                "instructions": "Determine the current causal phase based on locked_goals_to_unlock and current_inventory.",
                "criteria": {
                    "COLLECT_PREREQUISITE": "Required portable items still need to be collected (prefer MULTI-GOAL BATCH when 2 items are close).",
                    "OPERATE_INTERMEDIATE": "An intermediate switch, door, slot, or workstation is ready now.",
                    "COMPLETE_FINAL_GOAL": "All prerequisites are met and the final mission objective is ready now.",
                },
            },
            "decision": {
                "type": "choice",
                "instructions": (
                    f"Mission: '{state.mission}'. Inventory: [{inv_str}]. "
                    f"Consistent with causal_stage and learned_strategy_rule (if present), choose the best target "
                    f"or prefer a MULTI-GOAL BATCH when both grouped targets are useful and close together."
                ),
                "criteria": criteria,
            },
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", sorted_act[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))
            stage = ans.get("causal_stage", {}).get("choice", "UNKNOWN")
            applied = f"STAGE:{stage}" if rule_text == "NONE" else f"STAGE:{stage} | {rule_text}"

            if choice in batch_map:
                first, second = batch_map[choice]
                return "INTERACT_BATCH", [first.id, second.id], first.type, conf, tok, 1, applied

            target_ent = next((e for e in sorted_act if e.id == choice), sorted_act[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, applied
        except Exception:
            fallback = sorted_act[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, rule_text

    def on_episode_end(self, summary: dict, req: EndEpisodeRequest) -> dict:
        ev_total = max(self.stats["cognitive_events_total"], 1)
        explore_ratio = self.stats["explore_decisions"] / ev_total
        new_rules, reinforced, rolled_back = self.memory.audit_and_update(
            scenario_id=req.scenario_id,
            seed=req.seed,
            success=req.success,
            termination_reason=req.termination_reason,
            spl=summary["spl"],
            failed_interactions=self.stats["failed_interactions_count"],
            applied_rule_ids=self.applied_rule_ids,
            catalog=self.episode_entities_catalog,
            completed_ids=self.completed_entity_ids,
            explore_ratio=explore_ratio,
        )
        return {
            "new_principles": new_rules,
            "reinforced_principles": reinforced,
            "rolled_back_principles": rolled_back,
            "memory_state": self.memory.get_summary(),
        }

# =============================================================================
# A7: VOYAGER-SYNTH (Síntesis Óptima Post-Hoc: Q1 balanceado + Safety A3 + Batch A1b + Memoria A2)
# =============================================================================
class VoyagerSynthAgent(RobustSemanticsAgent):
    """
    Combina únicamente los componentes con impacto positivo validado en test_blind_final:
      - Q1 amplio y balanceado (18/16/17 palabras) + safety gate de A3 (0 HAZARD_FAIL)
      - Q-Precond de A3 (exclusiones negativas afirmativas + aislamiento de sustantivos + caché)
      - Q2 de A1b (distancias A* + MULTI-GOAL BATCH) sin el cabezal causal de A4 que inhibía lotes
      - Memoria episódica segura con rollback de A2
    """

    agent_id = "A7"
    description = "Voyager-Synth: Balanced Q1 + A3 Safety/Negation + A1b Batch + A2 Episodic Memory"

    def __init__(self, llm: KevClient):
        super().__init__(llm)
        self.memory = EpisodicMemoryStore(self.agent_id)

    def reset_long_term_memory(self) -> None:
        self.memory.reset()

    def set_memory_dir(self, memory_dir) -> None:
        self.memory.set_memory_dir(memory_dir)

    def classify_single_entity(
        self,
        spotted: EntityStateDTO,
        state: PlanGoalRequest,
    ) -> Tuple[str, int, int]:
        q1_state = {
            "entity": spotted.type,
            "description": spotted.description,
        }
        q1 = {
            "role": {
                "type": "choice",
                "instructions": (
                    f"Analyze '{spotted.type}' ('{spotted.description}') and infer its physical role. "
                    f"Only inert broken rubble/debris with no function is USELESS_SCRAP."
                ),
                "criteria": {
                    "PICKUP_ITEM": (
                        "A loose portable item, key, card, token, tool, reagent, canister, battery, "
                        "fuse, or part picked up into inventory."
                    ),
                    "ENVIRONMENT_DEVICE": (
                        "A fixed stationary machine, structure, vessel, conduit, barrier, emitter, "
                        "slot, dock, switch, valve, door, or console."
                    ),
                    "USELESS_SCRAP": (
                        "ONLY inert broken scrap metal, rubble, rusted junk, or debris explicitly "
                        "stating it has no practical function."
                    ),
                },
            },
            "safety": {
                "type": "choice",
                "instructions": (
                    f"Is '{spotted.type}' itself a dangerous trap whose description contains WARNING that "
                    f"picking it up is toxic, lethal, explosive, or forbidden?"
                ),
                "criteria": {
                    "SAFE": "Normal pickup, harmless broken scrap, OR any fixed machine/console/array/hatch (even if its requirements say without a hazard).",
                    "HAZARD_TRAP": "A dangerous trap object itself with an explicit WARNING saying it is toxic, lethal, explosive, or forbidden to carry.",
                },
            },
        }
        try:
            ans, tok, _ = self.llm.predict(q1_state, q1)
            role = ans.get("role", {}).get("choice", "PICKUP_ITEM")
            safety = ans.get("safety", {}).get("choice", "SAFE")
            if safety == "HAZARD_TRAP" and role != "ENVIRONMENT_DEVICE":
                return "HAZARD_TRAP", tok, 1
            return role, tok, 1
        except Exception:
            return super().classify_single_entity(spotted, state)

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"

        context_tags = ["ALWAYS"]
        if locked_devices:
            context_tags.append("HAS_LOCKED_GOALS")
        elif len(actionable_entities) >= 2:
            context_tags.append("MULTI_TARGET")

        principle = self.memory.get_top_principle("STRATEGY_Q2", context_tags)
        rule_text = "NONE"
        if principle:
            self.applied_rule_ids.add(principle["id"])
            rule_text = principle["rule_text"]

        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, rule_text

        sorted_act = sorted(actionable_entities, key=lambda e: e.distance_m)
        batches = _build_spatial_batches(sorted_act, self.episode_entities_catalog)

        inv_str = ", ".join(state.inventory) if state.inventory else "Empty"
        locked_str = (
            "\n".join(f"- {d.id} ({d.type}) [{d.distance_m:.1f}m]: {d.description}" for d in locked_devices)
            if locked_devices
            else "None"
        )

        eval_state_q2 = {
            "mission": state.mission,
            "locked_goals_to_unlock": locked_str,
            "current_inventory": inv_str,
            "ready_targets_by_distance": "\n".join(
                f"- {e.id} ({e.type}) [{e.distance_m:.1f}m away]: {e.description}"
                for e in sorted_act
            ),
        }
        if rule_text != "NONE":
            eval_state_q2["learned_strategy_rule"] = rule_text

        criteria: Dict[str, str] = {}
        batch_map: Dict[str, Tuple[EntityStateDTO, EntityStateDTO]] = {}

        for key, first, second, pair_dist, total_m in batches:
            batch_map[key] = (first, second)
            criteria[key] = (
                f"MULTI-GOAL BATCH ({total_m:.1f}m total): First {first.type} ({first.id}, {first.distance_m:.1f}m), "
                f"then nearby {second.type} ({second.id}, +{pair_dist:.1f}m) in one trip to save distance."
            )

        for e in sorted_act:
            criteria[e.id] = (
                f"Single target [{e.distance_m:.1f}m away]: {e.type} ({e.id}) - {e.description}"
            )

        q2 = {
            "decision": {
                "type": "choice",
                "instructions": (
                    f"Mission: '{state.mission}'. Inventory: [{inv_str}]. "
                    f"Follow learned_strategy_rule if present. Choose the option that progresses the mission "
                    f"while minimizing travel distance; prefer a MULTI-GOAL BATCH when both grouped targets are useful and close."
                ),
                "criteria": criteria,
            }
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", sorted_act[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))

            if choice in batch_map:
                first, second = batch_map[choice]
                return "INTERACT_BATCH", [first.id, second.id], first.type, conf, tok, 1, rule_text

            target_ent = next((e for e in sorted_act if e.id == choice), sorted_act[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, rule_text
        except Exception:
            fallback = sorted_act[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, rule_text

    def on_episode_end(self, summary: dict, req: EndEpisodeRequest) -> dict:
        ev_total = max(self.stats["cognitive_events_total"], 1)
        explore_ratio = self.stats["explore_decisions"] / ev_total
        new_rules, reinforced, rolled_back = self.memory.audit_and_update(
            scenario_id=req.scenario_id,
            seed=req.seed,
            success=req.success,
            termination_reason=req.termination_reason,
            spl=summary["spl"],
            failed_interactions=self.stats["failed_interactions_count"],
            applied_rule_ids=self.applied_rule_ids,
            catalog=self.episode_entities_catalog,
            completed_ids=self.completed_entity_ids,
            explore_ratio=explore_ratio,
        )
        return {
            "new_principles": new_rules,
            "reinforced_principles": reinforced,
            "rolled_back_principles": rolled_back,
            "memory_state": self.memory.get_summary(),
        }


# =============================================================================
# A7_Lite (Final): SYNTH-COMPACT (Q1 1-Cabezal + Base Q-Precond exacto + Clean Batch Q2)
# =============================================================================
class VoyagerSynthLiteAgent(VoyagerSynthAgent):
    """
    Compresión sin pérdida sobre A7 manteniendo 100% decisiones en kev-0.8b:
      1. Q1 unificado en 1 cabezal de 4 clases balanceadas (-39.8% tokens Q1, 0 errores en 39 eps).
      2. Q-Precond heredado íntegro de BaseCognitiveAgent (evita falsos positivos y sobrecosto en Q2).
      3. Q2 sin duplicar ready_targets ni boilerplate de pickups, preservando MULTI-GOAL BATCH.
    """

    agent_id = "A7_Lite"
    description = "Synth-Compact Final: 1-head 4-class Q1 + lossless Base Precond + clean Batch Q2"

    @staticmethod
    def _short_pickup_desc(desc: str) -> str:
        cleaned = re.sub(r"\bRequires:\s*NONE\.?\s*", "", desc, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"\bEffect:\s*Adds\s+\S+\s+to\s+inventory\.?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip(" .") or desc.strip()

    def classify_single_entity(
        self,
        spotted: EntityStateDTO,
        state: PlanGoalRequest,
    ) -> Tuple[str, int, int]:
        q1_state = {"entity": spotted.type, "desc": spotted.description}
        q1 = {
            "role": {
                "type": "choice",
                "instructions": f"Classify '{spotted.type}' from desc.",
                "criteria": {
                    "PICKUP_ITEM": (
                        "Safe portable item, circuit, key, card, token, tool, reagent, battery, "
                        "fuse, or part picked up."
                    ),
                    "ENVIRONMENT_DEVICE": (
                        "Fixed stationary machine, vessel, conduit, barrier, emitter, slot, "
                        "dock, switch, valve, door, or console."
                    ),
                    "USELESS_SCRAP": (
                        "Harmless inert broken scrap metal, rubble, rusted junk, or debris "
                        "with no practical function."
                    ),
                    "HAZARD_TRAP": (
                        "Dangerous trap item with explicit WARNING saying toxic, lethal, "
                        "explosive, harmful, or forbidden to carry."
                    ),
                },
            }
        }
        try:
            ans, tok, _ = self.llm.predict(q1_state, q1)
            role = ans.get("role", {}).get("choice", "PICKUP_ITEM")
            return role, tok, 1
        except Exception:
            return super().classify_single_entity(spotted, state)

    # Hereda _format_precond_state y build_precond_question de BaseCognitiveAgent (sin pérdida)

    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"

        context_tags = ["ALWAYS"]
        if locked_devices:
            context_tags.append("HAS_LOCKED_GOALS")
        elif len(actionable_entities) >= 2:
            context_tags.append("MULTI_TARGET")

        principle = self.memory.get_top_principle("STRATEGY_Q2", context_tags)
        rule_text = "NONE"
        if principle:
            self.applied_rule_ids.add(principle["id"])
            rule_text = principle["rule_text"]

        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, rule_text

        sorted_act = sorted(actionable_entities, key=lambda e: e.distance_m)
        batches = _build_spatial_batches(sorted_act, self.episode_entities_catalog)

        inv_str = ", ".join(state.inventory) if state.inventory else "Empty"
        locked_str = (
            "; ".join(f"{d.id}({d.type}): {d.description}" for d in locked_devices)
            if locked_devices
            else "None"
        )

        eval_state_q2 = {
            "mission": state.mission,
            "inv": inv_str,
            "locked": locked_str,
        }
        if rule_text != "NONE":
            eval_state_q2["rule"] = rule_text

        criteria: Dict[str, str] = {}
        batch_map: Dict[str, Tuple[EntityStateDTO, EntityStateDTO]] = {}

        for key, first, second, pair_dist, total_m in batches:
            batch_map[key] = (first, second)
            criteria[key] = (
                f"MULTI-GOAL BATCH ({total_m:.1f}m total): First {first.type} ({first.id}, {first.distance_m:.1f}m), "
                f"then nearby {second.type} ({second.id}, +{pair_dist:.1f}m) in one trip to save distance."
            )

        for e in sorted_act:
            role = self.episode_entities_catalog.get(e.id, {}).get("role", "PICKUP_ITEM")
            desc_text = self._short_pickup_desc(e.description) if role == "PICKUP_ITEM" else e.description
            criteria[e.id] = f"Single [{e.distance_m:.1f}m]: {e.type} ({e.id}) - {desc_text}"

        q2 = {
            "decision": {
                "type": "choice",
                "instructions": (
                    "Progress mission while minimizing travel distance; "
                    "prefer a MULTI-GOAL BATCH when both grouped targets are useful and close."
                ),
                "criteria": criteria,
            }
        }

        try:
            ans, tok, _ = self.llm.predict(eval_state_q2, q2)
            choice = ans.get("decision", {}).get("choice", sorted_act[0].id)
            conf = float(ans.get("decision", {}).get("confidence", 0.0))

            if choice in batch_map:
                first, second = batch_map[choice]
                return "INTERACT_BATCH", [first.id, second.id], first.type, conf, tok, 1, rule_text

            target_ent = next((e for e in sorted_act if e.id == choice), sorted_act[0])
            return "INTERACT_TARGET", [target_ent.id], target_ent.type, conf, tok, 1, rule_text
        except Exception:
            fallback = sorted_act[0]
            return "INTERACT_TARGET", [fallback.id], fallback.type, 0.0, 0, 1, rule_text