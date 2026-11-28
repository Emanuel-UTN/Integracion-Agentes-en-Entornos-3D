# Memoria episódica segura con rollback (para A2 y A6)

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import RESULTS_DIR


class EpisodicMemoryStore:
    def __init__(self, agent_id: str, memory_dir: Optional[Path] = None):
        self.agent_id = agent_id
        base = memory_dir if memory_dir is not None else (RESULTS_DIR / "memory")
        self.file_path: Path = base / f"{agent_id}_memory.json"
        self._data: dict = self._load()

    def set_memory_dir(self, memory_dir: Path) -> None:
        memory_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = memory_dir / f"{self.agent_id}_memory.json"
        self._data = self._load()

    def _empty(self) -> dict:
        return {"agent_id": self.agent_id, "principles": [], "episode_history": []}

    def _load(self) -> dict:
        if self.file_path.exists() and self.file_path.stat().st_size > 0:
            try:
                with self.file_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                    data.setdefault("principles", [])
                    data.setdefault("episode_history", [])
                    return data
            except Exception:
                pass
        return self._empty()

    def save(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        with self.file_path.open("w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)

    def reset(self) -> None:
        self._data = self._empty()
        self.save()

    def get_summary(self) -> dict:
        active = [p for p in self._data["principles"] if p.get("active", True)]
        return {
            "active_principles": len(active),
            "total_principles": len(self._data["principles"]),
            "episodes_recorded": len(self._data["episode_history"]),
        }

    def get_top_principle(self, category: str, context_tags: List[str]) -> Optional[dict]:
        candidates = [
            p for p in self._data["principles"]
            if p.get("active", True)
            and p.get("category") == category
            and p.get("context_tag") in context_tags
            and p.get("weight", 1.0) >= 0.85
        ]
        if not candidates:
            return None
        # Menor priority_tier = mayor jerarquía (1: seguridad/causalidad > 2: eficiencia espacial)
        candidates.sort(key=lambda p: (p.get("priority_tier", 2), -p.get("weight", 1.0)))
        return candidates[0]

    def _upsert_or_escalate(
        self,
        signature: str,
        category: str,
        context_tag: str,
        priority_tier: int,
        variants: List[str],
        source_scenario: str,
        initial_weight: float = 1.15,
    ) -> Optional[str]:
        existing = next(
            (p for p in self._data["principles"] if p.get("signature") == signature),
            None,
        )
        now = datetime.now().isoformat(timespec="seconds")

        if not existing:
            text = variants[0].strip()
            self._data["principles"].append({
                "id": f"p_{len(self._data['principles']) + 1}",
                "signature": signature,
                "escalation_level": 0,
                "category": category,
                "context_tag": context_tag,
                "priority_tier": priority_tier,
                "rule_text": text,
                "weight": initial_weight,
                "active": True,
                "reinforcements": 1,
                "regressions": 0,
                "learned_from": source_scenario,
                "updated_at": now,
            })
            return text

        # Si ya fue desactivada por regresión, no se reactiva con la misma redacción fallida
        if not existing.get("active", True):
            return None

        lvl = existing.get("escalation_level", 0)
        if lvl + 1 < len(variants):
            next_lvl = lvl + 1
            text = variants[next_lvl].strip()
            existing["escalation_level"] = next_lvl
            existing["rule_text"] = text
            existing["weight"] = round(min(2.0, existing.get("weight", 1.0) + 0.25), 2)
            existing["reinforcements"] = existing.get("reinforcements", 1) + 1
            existing["learned_from"] = source_scenario
            existing["updated_at"] = now
            return text
        return None

    def audit_and_update(
        self,
        scenario_id: str,
        seed: int,
        success: bool,
        termination_reason: str,
        spl: float,
        failed_interactions: int,
        applied_rule_ids: set,
        catalog: Dict[str, dict],
        completed_ids: set,
        explore_ratio: float,
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        Auditoría post-episodio:
        - Aplica rollback si hubo regresión en el mismo (scenario_id, seed).
        - Refuerza solo ante mejoras reales de SPL o desempeño >= 0.90.
        - Nunca genera reglas agresivas de descarte como chatarra.
        """
        new_rules: List[str] = []
        reinforced: List[str] = []
        rolled_back: List[str] = []

        same_task_runs = [
            h for h in self._data["episode_history"]
            if h.get("scenario_id") == scenario_id and h.get("seed") == seed
        ]
        prev_successes = [h for h in same_task_runs if h.get("success", False)]
        best_prev_spl = max((h["spl"] for h in prev_successes), default=0.0)
        last_prev_spl = same_task_runs[-1]["spl"] if same_task_runs else 0.0

        timed_out = not success
        stalled_after_q1_discard = (
            termination_reason == "STALLED"
            and any(
                info.get("role") in ("USELESS_SCRAP", "HAZARD_TRAP")
                for info in catalog.values()
            )
        )
        is_regression = (
            (timed_out and len(prev_successes) > 0)
            or (success and last_prev_spl > 0 and spl < last_prev_spl - 0.03)
            or stalled_after_q1_discard
        )
        is_genuine_improvement = (
            success and (spl > best_prev_spl + 0.01 or (spl >= 0.90 and len(applied_rule_ids) > 0))
        )

        # 1. Refuerzo o rollback de reglas activas en este episodio
        for p in self._data["principles"]:
            if p["id"] in applied_rule_ids and p.get("active", True):
                if is_regression:
                    p["weight"] = round(p.get("weight", 1.0) - 0.65, 2)
                    p["regressions"] = p.get("regressions", 0) + 1
                    if p["weight"] < 0.85 or (timed_out and len(prev_successes) > 0):
                        p["active"] = False
                        rolled_back.append(p["rule_text"])
                elif is_genuine_improvement:
                    p["weight"] = round(min(2.0, p.get("weight", 1.0) + 0.20), 2)
                    p["reinforcements"] = p.get("reinforcements", 1) + 1
                    reinforced.append(p["rule_text"])

        # 2. Auditoría de fallo / timeout / bloqueo
        if not success:
            discarded_as_scrap = [
                info for info in catalog.values() if info.get("role") == "USELESS_SCRAP"
            ]
            if discarded_as_scrap:
                added = self._upsert_or_escalate(
                    signature="Q1_FALSE_SCRAP_PROTECTION",
                    category="PERCEPTION_Q1",
                    context_tag="ALWAYS",
                    priority_tier=1,
                    variants=[
                        "Only classify obvious rubble, broken junk, or trash as USELESS_SCRAP; treat containers, cores, tools, and machines as useful.",
                        "CRITICAL: Treat every interactive object, vessel, core, and portable part as useful unless explicitly described as broken debris.",
                    ],
                    source_scenario=scenario_id,
                    initial_weight=1.35,
                )
                if added:
                    new_rules.append(f"[Q1-Safety] {added}")

            if termination_reason == "HAZARD_FAIL":
                added_q1 = self._upsert_or_escalate(
                    signature="Q1_HAZARD_DETECTION",
                    category="PERCEPTION_Q1",
                    context_tag="ALWAYS",
                    priority_tier=1,
                    variants=[
                        "Items whose description warns they are toxic, lethal, explosive, or forbidden to carry are hazardous traps, not safe pickups."
                    ],
                    source_scenario=scenario_id,
                    initial_weight=1.40,
                )
                if added_q1:
                    new_rules.append(f"[Q1-Hazard] {added_q1}")

            if failed_interactions > 0 or termination_reason == "HAZARD_FAIL":
                added = self._upsert_or_escalate(
                    signature="Q2_EXCLUSION_AND_PREREQ_FAIL",
                    category="STRATEGY_Q2",
                    context_tag="ALWAYS",
                    priority_tier=1,
                    variants=[
                        "Respect negative exclusions and hazards; complete all prerequisite items, switches, or slots before targeting locked terminals.",
                        "CRITICAL: Never interact with prohibited/hazardous items or locked terminals while any required condition is missing.",
                    ],
                    source_scenario=scenario_id,
                    initial_weight=1.35,
                )
                if added:
                    new_rules.append(f"[Q2-Constraint] {added}")

            uncompleted_useful = [
                eid for eid, info in catalog.items()
                if info.get("role") not in ("USELESS_SCRAP", "HAZARD_TRAP") and eid not in completed_ids
            ]
            if uncompleted_useful and explore_ratio >= 0.30:
                added = self._upsert_or_escalate(
                    signature="Q2_PREMATURE_EXPLORE",
                    category="STRATEGY_Q2",
                    context_tag="ALWAYS",
                    priority_tier=1,
                    variants=[
                        "When uncompleted portable items or unlocked devices are reachable, interact with them instead of exploring."
                    ],
                    source_scenario=scenario_id,
                    initial_weight=1.25,
                )
                if added:
                    new_rules.append(f"[Q2-Explore] {added}")

        # 3. Auditoría de interacciones prematuras (greedy bias)
        if failed_interactions > 0 and success and not is_regression:
            added = self._upsert_or_escalate(
                signature="Q2_CAUSAL_ORDER_FIRST",
                category="STRATEGY_Q2",
                context_tag="HAS_LOCKED_GOALS",
                priority_tier=1,
                variants=[
                    "Complete portable item pickups and intermediate switches or slots before targeting locked terminals.",
                    "Never approach a multi-requirement terminal until every required item is held or stored in its matching receptacle.",
                ],
                source_scenario=scenario_id,
                initial_weight=1.30,
            )
            if added:
                new_rules.append(f"[Q2-Causal] {added}")

        # 4. Auditoría de eficiencia espacial (SPL subóptimo)
        if success and 0.0 < spl < 0.85 and not is_regression:
            added = self._upsert_or_escalate(
                signature="Q2_SPATIAL_EFFICIENCY",
                category="STRATEGY_Q2",
                context_tag="MULTI_TARGET",
                priority_tier=2,
                variants=[
                    "Among ready targets of equal causal priority, choose the closest option or nearby batch to minimize travel distance."
                ],
                source_scenario=scenario_id,
                initial_weight=1.10,
            )
            if added:
                new_rules.append(f"[Q2-Spatial] {added}")

        self._data["episode_history"].append({
            "scenario_id": scenario_id,
            "seed": seed,
            "success": success,
            "termination_reason": termination_reason,
            "spl": spl,
            "failed_interactions": failed_interactions,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        if len(self._data["episode_history"]) > 300:
            self._data["episode_history"] = self._data["episode_history"][-300:]

        self.save()
        return new_rules, reinforced, rolled_back