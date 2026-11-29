"""Standalone FastAPI ASGI server wrapping `EndpointHandler` for HF Custom Container Endpoints."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response, status

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from handler import EndpointHandler  # noqa: E402


def _resolve_model_dir() -> str:
    env_dir = (os.environ.get("HF_MODEL_DIR") or "").strip()
    if env_dir:
        return env_dir
    if Path("/repository/config.json").is_file():
        return "/repository"
    return str(_HERE)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    app_instance.state.ready = False
    app_instance.state.error = None
    app_instance.state.handler = None
    try:
        model_dir = _resolve_model_dir()
        app_instance.state.handler = EndpointHandler(model_dir)
        app_instance.state.ready = True
    except Exception as exc:  # pragma: no cover - surfaced via /health and startup logs
        app_instance.state.error = f"{type(exc).__name__}: {exc}"
        raise
    yield


app = FastAPI(title="Herb-150M Typed Decision Server", lifespan=lifespan)


def _get_ready_handler() -> EndpointHandler:
    if not getattr(app.state, "ready", False) or getattr(app.state, "handler", None) is None:
        detail = getattr(app.state, "error", None) or "Model is still initializing"
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
    return app.state.handler


def _invoke(payload: dict[str, Any], *, default_kind: str | None = None) -> dict[str, Any] | list[dict[str, Any]]:
    handler = _get_ready_handler()
    req = dict(payload)
    if default_kind is not None and "kind" not in req and "type" not in req:
        req["kind"] = default_kind
    try:
        return handler(req)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.get("/health")
def health(response: Response) -> dict[str, Any]:
    if not getattr(app.state, "ready", False) or getattr(app.state, "handler", None) is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        err = getattr(app.state, "error", None)
        return {"status": "error" if err else "loading", "detail": err}
    return {"status": "ok", "device": app.state.handler.device}


@app.post("/")
def predict(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/predict")
def v1_predict(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/systemone")
def v1_systemone(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/decide")
def v1_decide(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/choose")
def v1_choose(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload, default_kind="choice")


@app.post("/v1/verify")
def v1_verify(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload, default_kind="noul")


@app.post("/v1/score")
def v1_score(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload, default_kind="score")


@app.post("/v1/ask_many")
def v1_ask_many(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)


@app.post("/v1/decide_batch")
def v1_decide_batch(payload: dict[str, Any]) -> dict[str, Any] | list[dict[str, Any]]:
    return _invoke(payload)
