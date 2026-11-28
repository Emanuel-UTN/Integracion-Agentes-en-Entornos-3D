# Exportación atómica: JSONL + CSV para el paper + trazas JSON
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from config import CHANGELOG_FILE, RUNS_DIR

CSV_FIELDS = [
    "timestamp",
    "run_id",
    "phase",
    "agent_id",
    "scenario_id",
    "seed",
    "episode_index",
    "success",
    "termination_reason",
    "spl",
    "distance_traveled_m",
    "optimal_distance_m",
    "wall_time_s",
    "subgoals_completed",
    "subgoals_total",
    "subgoals_completed_ratio",
    "cognitive_events_total",
    "llm_calls_total",
    "calls_q1",
    "calls_precond",
    "calls_q2",
    "tokens_total",
    "tokens_q1",
    "tokens_precond",
    "tokens_q2",
    "cognitive_latency_total_s",
    "mean_q2_confidence",
    "failed_interactions_count",
    "q1_misclassifications",
    "redundant_replans",
    "batches_used",
]


def _sanitize_run_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", (raw or "").strip())
    return cleaned or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


class RunManager:
    """Gestiona carpetas inmutables por corrida experimental y el changelog global."""

    def __init__(self):
        self.run_id: Optional[str] = None
        self.phase: str = "dev"
        self.notes: str = ""
        self.run_dir: Optional[Path] = None
        self.traces_dir: Optional[Path] = None
        self.memory_dir: Optional[Path] = None
        self.csv_file: Optional[Path] = None
        self.jsonl_file: Optional[Path] = None

    def start_run(self, run_id: str, phase: str = "dev", notes: str = "", resume: bool = False) -> dict:
        base_id = _sanitize_run_id(run_id)
        candidate_dir = RUNS_DIR / base_id
        csv_candidate = candidate_dir / "benchmark_summary.csv"

        # Modo RESUME: reabre una corrida interrumpida y devuelve los episodios ya guardados
        if resume and candidate_dir.exists() and csv_candidate.exists():
            self.run_id = base_id
            self.phase = phase or "dev"
            self.notes = notes or ""
            self.run_dir = candidate_dir
            self.traces_dir = candidate_dir / "traces"
            self.memory_dir = candidate_dir / "memory"
            self.csv_file = csv_candidate
            self.jsonl_file = candidate_dir / "episodes_log.jsonl"

            for d in (self.run_dir, self.traces_dir, self.memory_dir):
                d.mkdir(parents=True, exist_ok=True)

            completed_keys: List[str] = []
            with self.csv_file.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    key = f"{row['agent_id']}|{row['scenario_id']}|{row['seed']}|{row['episode_index']}"
                    completed_keys.append(key)

            return {
                "run_id": self.run_id,
                "phase": self.phase,
                "notes": self.notes,
                "resumed": True,
                "completed_count": len(completed_keys),
                "completed_keys": completed_keys,
                "path": str(self.run_dir),
            }

        # Protección inmutable para corridas nuevas (nunca sobrescribir)
        if candidate_dir.exists() and csv_candidate.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_id = f"{base_id}_{stamp}"
            candidate_dir = RUNS_DIR / base_id

        self.run_id = base_id
        self.phase = phase or "dev"
        self.notes = notes or ""
        self.run_dir = candidate_dir
        self.traces_dir = candidate_dir / "traces"
        self.memory_dir = candidate_dir / "memory"
        self.csv_file = candidate_dir / "benchmark_summary.csv"
        self.jsonl_file = candidate_dir / "episodes_log.jsonl"

        for d in (self.run_dir, self.traces_dir, self.memory_dir):
            d.mkdir(parents=True, exist_ok=True)

        meta = {
            "run_id": self.run_id,
            "phase": self.phase,
            "notes": self.notes,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "path": str(self.run_dir),
        }
        with (self.run_dir / "run_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        self._append_changelog(meta)
        return {**meta, "resumed": False, "completed_count": 0, "completed_keys": []}

    def ensure_active_run(self) -> None:
        if self.run_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.start_run(f"auto_{stamp}", phase="dev", notes="Auto-created run")

    def _append_changelog(self, meta: dict) -> None:
        history = []
        if CHANGELOG_FILE.exists() and CHANGELOG_FILE.stat().st_size > 0:
            try:
                with CHANGELOG_FILE.open("r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                history = []
        history.append(meta)
        with CHANGELOG_FILE.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    def save_episode_results(self, summary_record: dict, decision_trace: List[dict]) -> str:
        self.ensure_active_run()

        record = dict(summary_record)
        record["run_id"] = self.run_id
        record["phase"] = self.phase
        record.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))

        with self.jsonl_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        write_header = not self.csv_file.exists() or self.csv_file.stat().st_size == 0
        with self.csv_file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(record)

        trace_name = (
            f"{record['agent_id']}_{record['scenario_id']}"
            f"_s{record['seed']}_e{record['episode_index']}.json"
        )
        trace_path = self.traces_dir / trace_name
        with trace_path.open("w", encoding="utf-8") as f:
            json.dump(
                {"summary": record, "decisions": decision_trace},
                f,
                indent=2,
                ensure_ascii=False,
            )

        return str(trace_path)