import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from config import RUNS_DIR


def load_run_rows(run_id: str):
    csv_path = RUNS_DIR / run_id / "benchmark_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No existe {csv_path}")
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["success"] = str(r["success"]).lower() == "true"
            for col in ("spl", "distance_traveled_m", "optimal_distance_m", "wall_time_s", "cognitive_latency_total_s", "mean_q2_confidence"):
                r[col] = float(r[col])
            for col in ("seed", "episode_index", "tokens_total", "llm_calls_total", "failed_interactions_count", "q1_misclassifications", "batches_used"):
                r[col] = int(r[col])
            rows.append(r)
    return rows


def aggregate_by_agent(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["agent_id"]].append(r)

    stats = {}
    for aid, items in sorted(grouped.items()):
        n = len(items)
        stats[aid] = {
            "runs": n,
            "success_rate": sum(1 for x in items if x["success"]) / n,
            "spl_mean": statistics.mean(x["spl"] for x in items),
            "tokens_mean": statistics.mean(x["tokens_total"] for x in items),
            "lat_mean": statistics.mean(x["cognitive_latency_total_s"] for x in items),
            "q1_err_sum": sum(x["q1_misclassifications"] for x in items),
            "fails_sum": sum(x["failed_interactions_count"] for x in items),
            "batches_sum": sum(x["batches_used"] for x in items),
        }
    return stats


def inspect_run(run_id: str):
    rows = load_run_rows(run_id)
    traces_dir = RUNS_DIR / run_id / "traces"
    agg = aggregate_by_agent(rows)

    print(f"\n==================== AUDITORÍA DE CORRIDA: {run_id} ({len(rows)} episodios) ====================")
    print(f"{'Agente':<7} {'N':>3} {'Éxito':>7} {'SPL':>7} {'Tokens':>8} {'Lat(s)':>7} {'Q1_Err':>6} {'Fails':>5} {'Batch':>5}")
    print("-" * 66)
    for aid, s in agg.items():
        print(
            f"{aid:<7} {s['runs']:>3} {s['success_rate']*100:>6.1f}% {s['spl_mean']:>7.3f} "
            f"{s['tokens_mean']:>8.1f} {s['lat_mean']:>7.2f} {s['q1_err_sum']:>6} {s['fails_sum']:>5} {s['batches_sum']:>5}"
        )

    failures = [r for r in rows if not r["success"]]
    print(f"\n--- Diagnóstico de Episodios Fallidos ({len(failures)}) ---")
    for r in failures:
        trace_name = f"{r['agent_id']}_{r['scenario_id']}_s{r['seed']}_e{r['episode_index']}.json"
        trace_path = traces_dir / trace_name
        print(
            f"\n[{r['agent_id']} | {r['scenario_id']} s{r['seed']} e{r['episode_index']}] "
            f"Motivo={r['termination_reason']} | Q1_Err={r['q1_misclassifications']} | Fails={r['failed_interactions_count']}"
        )
        if not trace_path.exists():
            continue
        with trace_path.open("r", encoding="utf-8") as f:
            trace = json.load(f).get("decisions", [])

        for step_idx, dec in enumerate(trace, 1):
            for q1 in dec.get("q1_audit", []):
                if not q1.get("correct", True):
                    print(f"   * Paso {step_idx} Q1 ERROR: {q1['id']} ({q1['type']}) -> pred={q1['predicted']} vs real={q1['ground_truth']}")
            for pr in dec.get("precond_audit", []):
                if not pr.get("satisfied", True):
                    print(f"   * Paso {step_idx} PRECOND FALSE: {pr['device_id']} | clause='{pr['clause']}' (neg={pr['is_negative']}) -> ans={pr['answer']}")
        if trace:
            last = trace[-1]
            print(
                f"   * Último evento: {last.get('event_type')} | inv={last.get('inventory')} | "
                f"actionable={last.get('actionable_ids')} | locked={last.get('locked_ids')} -> {last.get('directive')}:{last.get('target_id')}"
            )


def compare_runs(run_ids, export_md: bool):
    run_stats = {rid: aggregate_by_agent(load_run_rows(rid)) for rid in run_ids}
    all_agents = sorted({aid for st in run_stats.values() for aid in st.keys()})

    lines = [
        "# Evolución Experimental entre Rondas",
        "",
        "| Agente | Ronda | N | Tasa Éxito | SPL Medio | Tokens Medios | Latencia Cognitiva (s) | Err. Q1 | Fails | Batches |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for aid in all_agents:
        for rid in run_ids:
            s = run_stats[rid].get(aid)
            if not s:
                continue
            lines.append(
                f"| **{aid}** | `{rid}` | {s['runs']} | {s['success_rate']*100:.1f}% | "
                f"{s['spl_mean']:.3f} | {s['tokens_mean']:.1f} | {s['lat_mean']:.2f} | "
                f"{s['q1_err_sum']} | {s['fails_sum']} | {s['batches_sum']} |"
            )

    report = "\n".join(lines)
    print("\n" + report + "\n")

    if export_md:
        out_path = RUNS_DIR.parent / "evolution_report.md"
        out_path.write_text(report, encoding="utf-8")
        print(f"[OK] Reporte guardado en: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditoría y evolución de rondas Voyager")
    parser.add_argument("run_ids", nargs="+", help="Uno o más run_id dentro de results/runs/")
    parser.add_argument("--compare", action="store_true", help="Genera tabla comparativa entre múltiples rondas")
    parser.add_argument("--export-md", action="store_true", help="Exporta evolution_report.md")
    args = parser.parse_args()

    if args.compare or len(args.run_ids) > 1:
        compare_runs(args.run_ids, args.export_md)
    else:
        inspect_run(args.run_ids[0])