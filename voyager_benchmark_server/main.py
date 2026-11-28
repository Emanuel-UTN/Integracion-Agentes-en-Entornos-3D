# Servidor FastAPI (/start_episode, /plan_goal, /end_episode)
from contextlib import asynccontextmanager
from typing import Dict

import uvicorn
from fastapi import FastAPI, HTTPException

from agents import build_agent_registry
from agents.base_agent import BaseCognitiveAgent
from config import KEV_MODEL, KEV_URL, SERVER_HOST, SERVER_PORT
from inference import KevClient
from metrics_logger import RunManager
from schemas import (
    EndEpisodeRequest,
    PlanGoalRequest,
    PlanGoalResponse,
    StartEpisodeRequest,
    StartRunRequest,
)

llm_client = KevClient()
run_manager = RunManager()
agent_registry: Dict[str, BaseCognitiveAgent] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent_registry
    agent_registry = build_agent_registry(llm_client)
    print(f"\n[Voyager Benchmark Server] Listo | KEV={KEV_URL} ({KEV_MODEL})")
    print(f"[Agentes registrados] {', '.join(agent_registry.keys())}\n")
    yield


app = FastAPI(title="Voyager Experimental Suite (A0-A6)", lifespan=lifespan)


def _get_agent(agent_id: str) -> BaseCognitiveAgent:
    agent = agent_registry.get(agent_id)
    if not agent:
        raise HTTPException(
            status_code=400,
            detail=f"Agente desconocido '{agent_id}'. Disponibles: {list(agent_registry.keys())}",
        )
    return agent


@app.get("/agents")
async def list_agents():
    return {aid: {"description": ag.description} for aid, ag in agent_registry.items()}


@app.post("/start_run")
async def start_run(req: StartRunRequest):
    meta = run_manager.start_run(req.run_id, req.phase, req.notes, resume=req.resume)
    for agent in agent_registry.values():
        agent.set_memory_dir(run_manager.memory_dir)

    tag = "RESUMED RUN" if meta.get("resumed") else "NEW RUN"
    print(
        f"\n================ [{tag}] {meta['run_id']} ({meta['phase']}) ================\n"
        f"Already completed: {meta.get('completed_count', 0)} episodes\n"
        f"Output: {meta['path']}\n"
    )
    return meta


@app.post("/start_episode")
async def start_episode(req: StartEpisodeRequest):
    run_manager.ensure_active_run()
    agent = _get_agent(req.agent_id)
    agent.set_memory_dir(run_manager.memory_dir)
    info = agent.start_episode(req)
    print(
        f"[START|{run_manager.run_id}] Agent={req.agent_id} | Scenario={req.scenario_id} "
        f"| Seed={req.seed} | Ep={req.episode_index} | ResetMem={req.reset_long_term_memory}"
    )
    return info


@app.post("/plan_goal", response_model=PlanGoalResponse)
async def plan_goal(req: PlanGoalRequest):
    agent = _get_agent(req.agent_id)
    response = agent.plan_goal(req)
    print(f"  {response.thought}")
    return response


@app.post("/end_episode")
async def end_episode(req: EndEpisodeRequest):
    agent = _get_agent(req.agent_id)
    summary, trace, learning_info = agent.end_episode(req)
    trace_path = run_manager.save_episode_results(summary, trace)

    print(
        f"[END|{run_manager.run_id}] Agent={req.agent_id} | {req.scenario_id} s{req.seed} e{req.episode_index} | "
        f"Success={summary['success']} ({summary['termination_reason']}) | "
        f"SPL={summary['spl']:.4f} | Tokens={summary['tokens_total']} | "
        f"Calls={summary['llm_calls_total']} | Fails={summary['failed_interactions_count']}"
    )
    return {
        "status": "saved",
        "run_id": run_manager.run_id,
        "summary": summary,
        "learning": learning_info,
        "trace_file": trace_path,
    }


@app.post("/reset_memory/{agent_id}")
async def reset_memory(agent_id: str):
    agent = _get_agent(agent_id)
    agent.reset_long_term_memory()
    return {"status": "memory_cleared", "agent_id": agent_id}


if __name__ == "__main__":
    uvicorn.run("main:app", host=SERVER_HOST, port=SERVER_PORT, reload=False)