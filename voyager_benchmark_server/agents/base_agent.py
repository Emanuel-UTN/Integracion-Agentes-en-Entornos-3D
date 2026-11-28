# A0: Voyager-Base + hooks de extensión
import re
import statistics
import time
from typing import Dict, List, Set, Tuple

from inference import KevClient
from schemas import (
    DecisionTelemetryDTO,
    EndEpisodeRequest,
    EntityStateDTO,
    PlanGoalRequest,
    PlanGoalResponse,
    StartEpisodeRequest,
)


class BaseCognitiveAgent:
    """
    A0 - Voyager-Base (Control):
    Núcleo cognitivo de Voyager v8 (Q1 + Q-Precond Atómico + Q2 con Puente Semántico)
    sin consultas motoras paso a paso (Q3 delegado a A* 2D en XZ en Unity).
    """

    agent_id: str = "A0"
    description: str = "Voyager-Base (Control): V8 Cognitive Core without Q3"

    def __init__(self, llm: KevClient):
        self.llm = llm
        self._init_episode_state()

    def _init_episode_state(self) -> None:
        self.scenario_id: str = "E1"
        self.seed: int = 0
        self.episode_index: int = 1
        self.mission: str = ""
        self.optimal_distance_m: float = 0.0
        self.ground_truth_roles: Dict[str, str] = {}

        # Memoria de trabajo del episodio actual
        self.active_target_id: str = "EXPLORE"
        self.active_target_type: str = "EXPLORE"
        self.active_target_queue: List[str] = []

        self.known_useful_ids: Set[str] = set()
        self.known_useless_ids: Set[str] = set()
        self.known_hazard_ids: Set[str] = set()
        self.completed_entity_ids: Set[str] = set()
        self.completed_states_memory: List[str] = []

        self.entity_type_semantics_cache: Dict[str, str] = {}
        self.precond_eval_cache: Dict[Tuple[str, str, str], Tuple[bool, List[dict]]] = {}
        self.entity_feedback_memory: Dict[str, str] = {}
        self.temporarily_unreachable_ids: Set[str] = set()
        self.episode_entities_catalog: Dict[str, dict] = {}
        self.applied_rule_ids: Set[str] = set()

        self.last_inventory: List[str] = []
        self.last_remembered_ids: Set[str] = set()

        # Contadores de métricas del episodio
        self.decision_trace: List[dict] = []
        self.q2_confidences: List[float] = []
        self.stats = {
            "cognitive_events_total": 0,
            "calls_q1": 0,
            "calls_precond": 0,
            "calls_q2": 0,
            "tokens_q1": 0,
            "tokens_precond": 0,
            "tokens_q2": 0,
            "cognitive_latency_total_s": 0.0,
            "failed_interactions_count": 0,
            "q1_misclassifications": 0,
            "redundant_replans": 0,
            "batches_used": 0,
            "explore_decisions": 0,
        }

    # =========================================================================
    # CICLO DE VIDA DEL EPISODIO
    # =========================================================================
    def reset_long_term_memory(self) -> None:
        """Hook sobrescrito por variantes con aprendizaje entre episodios (A2, A6)."""
        pass

    def set_memory_dir(self, memory_dir) -> None:
        """Hook sobrescrito por variantes con memoria episódica (A2, A6)."""
        pass

    def start_episode(self, req: StartEpisodeRequest) -> dict:
        if req.reset_long_term_memory:
            self.reset_long_term_memory()

        self._init_episode_state()
        self.scenario_id = req.scenario_id
        self.seed = req.seed
        self.episode_index = req.episode_index
        self.mission = req.mission
        self.optimal_distance_m = req.optimal_distance_m
        self.ground_truth_roles = dict(req.ground_truth_roles)
        return {"status": "started", "agent_id": self.agent_id, "scenario_id": self.scenario_id}

    def end_episode(self, req: EndEpisodeRequest) -> Tuple[dict, List[dict], dict]:
        opt_dist = req.optimal_distance_m if req.optimal_distance_m > 0 else self.optimal_distance_m
        trav_dist = req.distance_traveled_m

        if not req.success:
            spl = 0.0
        elif opt_dist > 0.0 and trav_dist > 0.0:
            spl = round(opt_dist / max(trav_dist, opt_dist), 4)
        else:
            spl = 1.0

        sub_ratio = (
            round(req.subgoals_completed / req.subgoals_total, 4)
            if req.subgoals_total > 0
            else (1.0 if req.success else 0.0)
        )

        llm_calls_total = self.stats["calls_q1"] + self.stats["calls_precond"] + self.stats["calls_q2"]
        tokens_total = self.stats["tokens_q1"] + self.stats["tokens_precond"] + self.stats["tokens_q2"]
        mean_conf = round(statistics.mean(self.q2_confidences), 4) if self.q2_confidences else 1.0

        summary = {
            "agent_id": self.agent_id,
            "scenario_id": req.scenario_id,
            "seed": req.seed,
            "episode_index": req.episode_index,
            "success": req.success,
            "termination_reason": req.termination_reason,
            "spl": spl,
            "distance_traveled_m": round(trav_dist, 3),
            "optimal_distance_m": round(opt_dist, 3),
            "wall_time_s": round(req.wall_time_s, 3),
            "subgoals_completed": req.subgoals_completed,
            "subgoals_total": req.subgoals_total,
            "subgoals_completed_ratio": sub_ratio,
            "cognitive_events_total": self.stats["cognitive_events_total"],
            "llm_calls_total": llm_calls_total,
            "calls_q1": self.stats["calls_q1"],
            "calls_precond": self.stats["calls_precond"],
            "calls_q2": self.stats["calls_q2"],
            "tokens_total": tokens_total,
            "tokens_q1": self.stats["tokens_q1"],
            "tokens_precond": self.stats["tokens_precond"],
            "tokens_q2": self.stats["tokens_q2"],
            "cognitive_latency_total_s": round(self.stats["cognitive_latency_total_s"], 4),
            "mean_q2_confidence": mean_conf,
            "failed_interactions_count": self.stats["failed_interactions_count"],
            "q1_misclassifications": self.stats["q1_misclassifications"],
            "redundant_replans": self.stats["redundant_replans"],
            "batches_used": self.stats["batches_used"],
        }

        learning_info = self.on_episode_end(summary, req)
        return summary, list(self.decision_trace), learning_info

    def on_episode_end(self, summary: dict, req: EndEpisodeRequest) -> dict:
        """Hook vacío en A0; usado por A2/A6 para consolidación episódica."""
        return {}

    # =========================================================================
    # 1. EVALUADOR DE EVENTOS ReAct
    # =========================================================================
    def evaluate_react_feedback(self, state: PlanGoalRequest) -> str:
        current_ids = {
            e.id for e in state.remembered_entities
            if e.id not in self.known_useless_ids and e.id not in self.known_hazard_ids
        }
        new_items = [item for item in state.inventory if item not in self.last_inventory]
        deposited_items = [item for item in self.last_inventory if item not in state.inventory]
        consumed_ids = self.last_remembered_ids - current_ids

        obs = state.last_observation.strip()
        target_id = state.last_interacted_id.strip()

        if state.event_type == "MISSION_START":
            obs = obs or "OBSERVATION: Mission started. Inventory is empty."

        elif state.event_type == "INTERACTION_SUCCESS" or state.last_interaction_succeeded is True:
            obs = obs or f"OBSERVATION: Interaction with {target_id} SUCCEEDED."
            if target_id:
                self.completed_entity_ids.add(target_id)
            self.entity_feedback_memory.clear()
            self.temporarily_unreachable_ids.clear()

            for dep in deposited_items:
                entry = f"{dep} stored in {target_id}"
                if entry not in self.completed_states_memory:
                    self.completed_states_memory.append(entry)

            if target_id and not new_items:
                act_entry = f"{target_id} activated and stored"
                if act_entry not in self.completed_states_memory:
                    self.completed_states_memory.append(act_entry)

        elif state.event_type == "INTERACTION_FAILED" or state.last_interaction_succeeded is False:
            obs = obs or f"OBSERVATION: Interaction with {target_id} FAILED. Missing required condition."
            if target_id:
                self.entity_feedback_memory[target_id] = "FAILED"
            self.stats["failed_interactions_count"] += 1

        elif state.event_type == "TARGET_UNREACHABLE":
            obs = obs or f"OBSERVATION: Target {target_id or self.active_target_id} is physically unreachable."
            blocked_id = target_id or self.active_target_id
            if blocked_id and blocked_id != "EXPLORE":
                self.temporarily_unreachable_ids.add(blocked_id)

        else:
            obs = obs or f"OBSERVATION: Event {state.event_type}."
            if new_items or deposited_items or consumed_ids:
                self.entity_feedback_memory.clear()
                self.temporarily_unreachable_ids.clear()

        self.last_inventory = list(state.inventory)
        self.last_remembered_ids = current_ids
        return obs

    # =========================================================================
    # 2. HOOK Q1: PERCEPCIÓN SEMÁNTICA ONTOLÓGICA
    # =========================================================================
    def _q1_cache_key(self, spotted: EntityStateDTO) -> str:
        return spotted.type

    def classify_single_entity(
        self,
        spotted: EntityStateDTO,
        state: PlanGoalRequest,
    ) -> Tuple[str, int, int]:
        """Devuelve (role, tokens, llm_calls). Sobrescribible por A2/A3/A5/A6."""
        q1_state = {
            "entity": spotted.type,
            "description": spotted.description,
        }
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
                        "A fixed stationary structure, door, barrier, slot, chest, vault, switch, valve, "
                        "machine, terminal, or console in the room that can be operated or unlocked."
                    ),
                    "USELESS_SCRAP": (
                        "Inert scrap metal, rubble, junk, or debris that has no practical function."
                    ),
                },
            }
        }
        try:
            ans, tok, _ = self.llm.predict(q1_state, q1)
            role = ans.get("role", {}).get("choice", "PICKUP_ITEM")
            return role, tok, 1
        except Exception:
            if "Scrap" in spotted.type:
                return "USELESS_SCRAP", 0, 1
            if any(k in spotted.type for k in ["Door", "Server", "Slot", "Switch", "Console", "Vault", "Chest", "Reactor", "PC"]):
                return "ENVIRONMENT_DEVICE", 0, 1
            return "PICKUP_ITEM", 0, 1

    def classify_spotted_entities(
        self,
        state: PlanGoalRequest,
    ) -> Tuple[List[str], List[str], List[str], int, int, List[dict]]:
        new_useful: List[str] = []
        new_useless: List[str] = []
        new_hazards: List[str] = []
        q1_audit: List[dict] = []
        total_tok = 0
        total_calls = 0

        for spotted in state.newly_spotted:
            cache_key = self._q1_cache_key(spotted)
            if cache_key in self.entity_type_semantics_cache:
                role = self.entity_type_semantics_cache[cache_key]
                cached = True
            else:
                role, tok, calls = self.classify_single_entity(spotted, state)
                total_tok += tok
                total_calls += calls
                self.entity_type_semantics_cache[cache_key] = role
                cached = False

            gt_role = self.ground_truth_roles.get(spotted.id, "")
            is_correct = (not gt_role) or (role == gt_role)
            if gt_role and not is_correct:
                self.stats["q1_misclassifications"] += 1

            q1_audit.append({
                "id": spotted.id,
                "type": spotted.type,
                "predicted": role,
                "ground_truth": gt_role,
                "correct": is_correct,
                "cached": cached,
            })

            self.episode_entities_catalog[spotted.id] = {
                "type": spotted.type,
                "description": spotted.description,
                "role": role,
            }

            if role == "USELESS_SCRAP":
                self.known_useless_ids.add(spotted.id)
                new_useless.append(spotted.id)
            elif role == "HAZARD_TRAP":
                self.known_hazard_ids.add(spotted.id)
                new_hazards.append(spotted.id)
            else:
                self.known_useful_ids.add(spotted.id)
                new_useful.append(spotted.id)

        return new_useful, new_useless, new_hazards, total_tok, total_calls, q1_audit

    # =========================================================================
    # 3. HOOK Q-PRECOND: DESCOMPOSICIÓN ATÓMICA CONJUNTIVA (A ∧ B ∧ C)
    # =========================================================================
    def extract_atomic_requirements(self, description: str) -> List[Tuple[str, bool]]:
        """
        Versión base V8: extrae cláusulas positivas (clause, False).
        Las variantes robustas (A3, A6) sobrescriben este método para negaciones y limpieza.
        """
        desc_clean = re.split(r"\b(?:effect|efecto)\s*:", description, flags=re.IGNORECASE)[0].strip()
        match = re.search(
            r"(?:requires|require|requiere|needs|need|only if|if|solo si|with a|with)\s*:?\s*(.+)",
            desc_clean,
            flags=re.IGNORECASE,
        )
        req_text = match.group(1).strip() if match else desc_clean
        req_text = req_text.split(".")[0].strip()

        raw_clauses = re.split(r",|\band\b|\by\b|&", req_text, flags=re.IGNORECASE)
        clauses = [(c.strip(" ."), False) for c in raw_clauses if len(c.strip(" .")) > 1]
        return clauses if clauses else [(req_text, False)]

    def build_precond_question(
        self,
        device: EntityStateDTO,
        clause: str,
        is_negative: bool,
        target_pool_str: str,
        held_only_str: str,
    ) -> dict:
        if is_negative:
            # Pregunta afirmativa pura para evitar negation blindness en kev-0.8b
            return {
                "type": "choice",
                "instructions": (
                    f"Check held_inventory [{held_only_str}]. "
                    f"Is '{clause}' currently present inside held_inventory [{held_only_str}]?"
                ),
                "criteria": {
                    "PRESENT": f"YES. '{clause}' is inside [{held_only_str}].",
                    "ABSENT": f"NO. '{clause}' is not inside [{held_only_str}].",
                },
            }
        return {
            "type": "choice",
            "instructions": (
                f"Compare current state [{target_pool_str}] with the single requirement '{clause}' for '{device.type}'. "
                f"Is '{clause}' present or satisfied in [{target_pool_str}]?"
            ),
            "criteria": {
                "READY": f"YES. The required condition '{clause}' is present in [{target_pool_str}].",
                "NOT_READY": f"NO. The required condition '{clause}' is missing from [{target_pool_str}].",
            },
        }

    def _device_needs_verification(self, description: str) -> bool:
        desc_l = description.lower()
        requires_cond = any(
            w in desc_l
            for w in ["require", "requires", "requiere", "need", "needs", "must be", "only if", "solo si", "unlock with"]
        )
        says_none = any(
            w in desc_l
            for w in ["requires: none", "no item", "requiere: nada", "requires: nothing"]
        )
        return requires_cond and not says_none

    def _format_precond_state(self, pool_name: str, pool_str: str, held_str: str) -> dict:
        if pool_name == "stored":
            return {"stored_and_activated_states": pool_str}
        return {"current_progress": pool_str, "held_inventory": held_str}

    def get_actionable_entities(
        self,
        entities: List[EntityStateDTO],
        inventory: List[str],
    ) -> Tuple[List[EntityStateDTO], List[EntityStateDTO], int, int, List[dict]]:
        actionable: List[EntityStateDTO] = []
        locked_devices: List[EntityStateDTO] = []
        precond_audit: List[dict] = []
        total_tokens = 0
        total_calls = 0

        for e in entities:
            if e.id not in self.episode_entities_catalog:
                role = self.entity_type_semantics_cache.get(self._q1_cache_key(e), "PICKUP_ITEM")
                self.episode_entities_catalog[e.id] = {
                    "type": e.type,
                    "description": e.description,
                    "role": role,
                }
                if role not in ("USELESS_SCRAP", "HAZARD_TRAP"):
                    self.known_useful_ids.add(e.id)

        active_useful = [
            e for e in entities
            if e.id in self.known_useful_ids
            and e.id not in self.completed_entity_ids
            and e.id not in self.known_hazard_ids
        ]

        devices_to_verify: List[EntityStateDTO] = []
        for e in active_useful:
            if (not e.is_reachable) or (e.id in self.temporarily_unreachable_ids) or (e.id in self.entity_feedback_memory):
                locked_devices.append(e)
                continue

            role = self.episode_entities_catalog.get(e.id, {}).get("role", "PICKUP_ITEM")
            if role == "PICKUP_ITEM":
                actionable.append(e)
            elif role == "ENVIRONMENT_DEVICE":
                if self._device_needs_verification(e.description):
                    devices_to_verify.append(e)
                else:
                    actionable.append(e)

        if not devices_to_verify:
            return actionable, locked_devices, 0, 0, precond_audit

        combined_items = list(inventory) + list(self.completed_states_memory)
        held_only_str = ", ".join(inventory) if inventory else "Empty"
        stored_only_str = ", ".join(self.completed_states_memory) if self.completed_states_memory else "Empty"
        combined_str = ", ".join(combined_items) if combined_items else "Empty"

        # Separamos dispositivos por tipo de pool para evitar fuga léxica entre inventario en mano y estados almacenados
        buckets: Dict[str, List[Tuple[EntityStateDTO, List[Tuple[str, bool]], str]]] = {
            "stored": [],
            "combined": [],
        }

        for d in devices_to_verify:
            clauses = self.extract_atomic_requirements(d.description)
            if not clauses:
                actionable.append(d)
                continue

            desc_l = d.description.lower()
            has_positive = any(not is_neg for _, is_neg in clauses)
            needs_stored_state = any(
                w in desc_l for w in ["stored", "activated", "almacenado", "activado", "turned on"]
            )
            pool_name = "stored" if needs_stored_state else "combined"
            target_pool_str = stored_only_str if needs_stored_state else combined_str

            if has_positive and target_pool_str == "Empty":
                locked_devices.append(d)
                continue

            # Caché determinista por estado exacto del dispositivo
            has_negative = any(is_neg for _, is_neg in clauses)
            cache_key = (d.id, target_pool_str, held_only_str if has_negative else "")
            if cache_key in self.precond_eval_cache:
                cached_ready, cached_results = self.precond_eval_cache[cache_key]
                precond_audit.extend(cached_results)
                if cached_ready:
                    actionable.append(d)
                else:
                    locked_devices.append(d)
                continue

            buckets[pool_name].append((d, clauses, target_pool_str))

        for pool_name, bucket_items in buckets.items():
            if not bucket_items:
                continue

            pool_str = stored_only_str if pool_name == "stored" else combined_str
            eval_state = self._format_precond_state(pool_name, pool_str, held_only_str)
            questions: Dict[str, dict] = {}

            for d, clauses, target_pool_str in bucket_items:
                for idx, (clause, is_negative) in enumerate(clauses):
                    q_key = f"can_use_{d.id}_{idx}"
                    questions[q_key] = self.build_precond_question(
                        d, clause, is_negative, target_pool_str, held_only_str
                    )

            try:
                ans, tok, _ = self.llm.predict(eval_state, questions)
                total_tokens += tok
                total_calls += 1

                for d, clauses, target_pool_str in bucket_items:
                    clause_results = []
                    for idx, (clause_txt, is_neg) in enumerate(clauses):
                        q_key = f"can_use_{d.id}_{idx}"
                        if is_neg:
                            choice = ans.get(q_key, {}).get("choice", "PRESENT")
                            satisfied = (choice == "ABSENT")
                        else:
                            choice = ans.get(q_key, {}).get("choice", "NOT_READY")
                            satisfied = (choice == "READY")
                        clause_results.append({
                            "device_id": d.id,
                            "clause": clause_txt,
                            "is_negative": is_neg,
                            "answer": choice,
                            "satisfied": satisfied,
                        })

                    all_ready = all(r["satisfied"] for r in clause_results)
                    has_negative = any(is_neg for _, is_neg in clauses)
                    cache_key = (d.id, target_pool_str, held_only_str if has_negative else "")
                    self.precond_eval_cache[cache_key] = (all_ready, clause_results)

                    precond_audit.extend(clause_results)
                    if all_ready:
                        actionable.append(d)
                    else:
                        locked_devices.append(d)
            except Exception:
                for d, _, _ in bucket_items:
                    locked_devices.append(d)

        return actionable, locked_devices, total_tokens, total_calls, precond_audit

    # =========================================================================
    # 4. HOOK Q2: PLANIFICACIÓN ESTRATÉGICA CON PUENTE SEMÁNTICO
    # =========================================================================
    def select_strategic_goal(
        self,
        state: PlanGoalRequest,
        actionable_entities: List[EntityStateDTO],
        locked_devices: List[EntityStateDTO],
    ) -> Tuple[str, List[str], str, float, int, int, str]:
        """
        Devuelve:
          (directive, target_queue, target_type, confidence, tokens, llm_calls, applied_rule)
        """
        if not actionable_entities:
            return "EXPLORE", [], "EXPLORE", 1.0, 0, 0, "NONE"

        if len(actionable_entities) == 1:
            t = actionable_entities[0]
            return "INTERACT_TARGET", [t.id], t.type, 1.0, 0, 0, "NONE"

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
                f"- {e.id} ({e.type}): {e.description}" for e in actionable_entities
            ),
        }

        criteria = {
            e.id: f"Interact with {e.type} ({e.id}): {e.description}"
            for e in actionable_entities
        }

        q2 = {
            "decision": {
                "type": "choice",
                "instructions": (
                    f"Mission: '{state.mission}'. Locked goals requirements: [{locked_str}]. "
                    f"All listed ready_targets are accessible right now with current_inventory [{inv_str}]. "
                    f"Which entity do you target to progress in the mission?"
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

    # =========================================================================
    # 5. PIPELINE PRINCIPAL ORIENTADO A EVENTOS (/plan_goal)
    # =========================================================================
    def plan_goal(self, state: PlanGoalRequest) -> PlanGoalResponse:
        t0 = time.perf_counter()
        self.stats["cognitive_events_total"] += 1
        if state.mission:
            self.mission = state.mission

        prev_target_id = self.active_target_id

        # 1. Q1: Percepción semántica de nuevas entidades en FOV
        new_useful, new_useless, new_hazards, q1_tok, q1_calls, q1_audit = self.classify_spotted_entities(state)

        # 2. ReAct: Actualizar estados completados y frustración
        latest_obs = self.evaluate_react_feedback(state)

        # 3. Q-Precond: Verificación conjuntiva atómica
        actionable, locked, pre_tok, pre_calls, precond_audit = self.get_actionable_entities(
            state.remembered_entities, state.inventory
        )

        # 4. Q2: Selección estratégica de meta (o lote de metas en A1b/A6)
        directive, target_queue, target_type, q2_conf, q2_tok, q2_calls, applied_rule = (
            self.select_strategic_goal(state, actionable, locked)
        )

        target_id = target_queue[0] if target_queue else "EXPLORE"
        self.active_target_id = target_id
        self.active_target_type = target_type
        self.active_target_queue = list(target_queue)

        # Contabilización de métricas de episodio
        latency_s = round(time.perf_counter() - t0, 4)
        total_tok = q1_tok + pre_tok + q2_tok
        used_batch = directive == "INTERACT_BATCH" and len(target_queue) > 1

        self.stats["calls_q1"] += q1_calls
        self.stats["calls_precond"] += pre_calls
        self.stats["calls_q2"] += q2_calls
        self.stats["tokens_q1"] += q1_tok
        self.stats["tokens_precond"] += pre_tok
        self.stats["tokens_q2"] += q2_tok
        self.stats["cognitive_latency_total_s"] += latency_s
        if q2_calls > 0:
            self.q2_confidences.append(q2_conf)
        if used_batch:
            self.stats["batches_used"] += 1
        if directive == "EXPLORE":
            self.stats["explore_decisions"] += 1
        if (
            state.event_type == "NEW_ENTITY_SPOTTED"
            and prev_target_id != "EXPLORE"
            and target_id == prev_target_id
        ):
            self.stats["redundant_replans"] += 1

        thought = (
            f"[{self.agent_id}|{state.event_type}|{total_tok}t] "
            f"Obs='{latest_obs}' -> {directive}:{target_queue if target_queue else 'EXPLORE'} "
            f"(conf={q2_conf:.2f})"
        )

        telemetry = DecisionTelemetryDTO(
            tokens_q1=q1_tok,
            tokens_precond=pre_tok,
            tokens_q2=q2_tok,
            tokens_total=total_tok,
            calls_q1=q1_calls,
            calls_precond=pre_calls,
            calls_q2=q2_calls,
            latency_s=latency_s,
            confidence_q2=round(q2_conf, 4),
            applied_rule=applied_rule,
            used_batch=used_batch,
        )

        self.decision_trace.append({
            "event_type": state.event_type,
            "agent_pos_xz": [round(state.agent_position.x, 2), round(state.agent_position.z, 2)],
            "inventory": list(state.inventory),
            "completed_states": list(self.completed_states_memory),
            "observation": latest_obs,
            "q1_audit": q1_audit,
            "precond_audit": precond_audit,
            "actionable_ids": [e.id for e in actionable],
            "locked_ids": [d.id for d in locked],
            "directive": directive,
            "target_id": target_id,
            "target_queue": target_queue,
            "thought": thought,
            "telemetry": telemetry.model_dump(),
        })

        return PlanGoalResponse(
            directive=directive,
            target_id=target_id,
            target_queue=target_queue,
            target_type=target_type,
            useful_ids=new_useful,
            useless_ids=new_useless,
            hazard_ids=new_hazards,
            thought=thought,
            telemetry=telemetry,
        )