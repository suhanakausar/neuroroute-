from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import requests

from src.config import TIERS
from src.executor import ask
from src.mock_data import MockDataGenerator
from src.replay import ReplayStream, replay_files_exist
from src.router import DEFAULT_ROUTER_PATH, LearnedRouter, route


def create_stream():
    if replay_files_exist():
        return ReplayStream()
    return MockDataGenerator()


stream = create_stream()


@asynccontextmanager
async def lifespan(app: FastAPI):
    stream.start()
    try:
        yield
    finally:
        stream.stop()


app = FastAPI(title="NeuroRoute API", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SlaUpdate(BaseModel):
    sla: float = Field(..., ge=0.005, le=0.10)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)


@app.get("/metrics")
def get_metrics():
    return stream.metrics()


@app.get("/recent")
def get_recent():
    return stream.recent()


@app.post("/simulate/drift")
def simulate_drift():
    return stream.trigger_drift()


@app.post("/sla")
def update_sla(body: SlaUpdate):
    return stream.set_sla(body.sla)


@app.post("/reset")
def reset_state():
    return stream.reset()


@app.post("/query")
def run_live_query(body: QueryRequest):
    tau = stream.metrics().get("tau", 0.80)
    if isinstance(stream, ReplayStream):
        probs = stream.router_model.predict_proba(body.query)
        tier = route(probs, tau)
    elif os.path.exists(DEFAULT_ROUTER_PATH):
        router_model = LearnedRouter.load(DEFAULT_ROUTER_PATH)
        probs = router_model.predict_proba(body.query)
        tier = route(probs, tau)
    else:
        tier = "strong"

    model_name = TIERS[tier]
    try:
        result = ask(model_name, body.query)
    except requests.RequestException as exc:
        return JSONResponse(
            status_code=503,
            content={
                "error": f"Ollama is unreachable at localhost:11434 ({exc})",
                "tier": tier,
                "model": model_name,
            },
        )
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "error": f"Failed to run live query: {exc}",
                "tier": tier,
                "model": model_name,
            },
        )

    return {
        "answer": result["answer"],
        "tier": tier,
        "latency": result["latency"],
        "tokens": result["tokens"],
    }
