# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""FastAPI application for QueryRouter++.

REST API exposing routing, model listing, health check, and
explanation endpoints for multi-criteria LLM routing.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, NoReturn

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from queryrouter import __version__
from queryrouter.api.dependencies import get_router
from queryrouter.api.openai_compat import router as openai_router
from queryrouter.api.schemas import RoutingRequest, RoutingResponse
from queryrouter.core.router import STRATEGIES, Strategy

logger = logging.getLogger(__name__)

_INTERNAL_ERROR_DETAIL = "Internal server error"

app = FastAPI(
    title="QueryRouter++",
    description="Multi-criteria LLM routing API based on formalized query-model compatibility.",
    version=__version__,
    license_info={"name": "MIT"},
)


def _cors_settings() -> tuple[list[str], bool]:
    """Parse ``QUERYROUTER_CORS_ORIGINS`` (comma-separated, default ``*``).

    Starlette reflects any ``Origin`` when ``allow_origins=["*"]`` is combined
    with ``allow_credentials=True``. Credentials are enabled only when the
    configured list has no wildcard.
    """
    raw = os.getenv("QUERYROUTER_CORS_ORIGINS", "*")
    origins = [part.strip() for part in raw.split(",") if part.strip()]
    if not origins:
        origins = ["*"]
    allow_credentials = "*" not in origins
    return origins, allow_credentials


_cors_origins, _cors_allow_credentials = _cors_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount OpenAI-compatible proxy endpoints (/v1/chat/completions, /v1/models)
app.include_router(openai_router)

# Router factory is shared via api.dependencies to avoid duplication.


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats with their string form so the value is valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 422 for invalid bodies, even when they echo NaN or Infinity back.

    Python's JSON parser accepts ``NaN`` / ``Infinity`` / ``1e999``. FastAPI's default
    handler echoes the rejected input, and serializing a non-finite float raises,
    so a request that should be a 422 turned into a 500.
    """
    return JSONResponse(
        status_code=422,
        content={"detail": _json_safe(jsonable_encoder(exc.errors()))},
    )


def _requested_strategy(request: RoutingRequest) -> Strategy:
    """Read ``context["strategy"]``; unknown values fall back to ``direct``.

    Unknown names already routed like ``direct``. Normalizing them here also
    keeps user input from growing the per-strategy router cache without bound.

    Surrounding whitespace and ASCII case used to miss the allow-list, so
    ``" cascade "`` / ``"CASCADE"`` silently selected direct routing.
    """
    requested = (request.context or {}).get("strategy", "direct")
    if isinstance(requested, str):
        requested = requested.strip().lower()
    for strategy in STRATEGIES:
        if requested == strategy:
            return strategy
    return "direct"


def _reraise_as_http(exc: Exception) -> NoReturn:
    """Map domain errors to 4xx and hide unexpected exception details.

    ``except Exception`` used to re-emit ``str(e)`` as a 500 body, leaking
    internal paths. ``HTTPException`` is re-raised so explicit client errors
    stay intact; ``ValueError`` is treated as a 400 domain/validation error.
    """
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.exception("Unhandled error while processing request")
    raise HTTPException(status_code=500, detail=_INTERNAL_ERROR_DETAIL) from exc


@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint.

    Returns:
        Dictionary with status "ok" and version info.
    """
    return {"status": "ok", "version": __version__}


@app.get("/models")
def list_models() -> dict[str, list[dict[str, Any]]]:
    """List all available models with their profiles.

    Returns:
        Dictionary with "models" key containing list of model profile dicts.
    """
    router = get_router()
    models = router.registry.get_all()
    return {
        "models": [
            {
                "model_id": m.model_id,
                "name": m.name,
                "provider": m.provider,
                "cost_input_per_1m": m.cost_input_per_1m,
                "cost_output_per_1m": m.cost_output_per_1m,
                "context_window_k": m.context_window_k,
                "latency_ms": m.latency_ms,
                "benchmarks": m.benchmarks,
                "eco_confidence": m.eco_confidence,
            }
            for m in models
        ]
    }


@app.post("/route", response_model=RoutingResponse)
def route_query(request: RoutingRequest) -> RoutingResponse:
    """Route a query to the optimal LLM.

    Args:
        request: RoutingRequest with query and user preferences.

    Returns:
        RoutingResponse with recommended model and score breakdown.

    Raises:
        HTTPException: If routing fails.
    """
    try:
        router = get_router(_requested_strategy(request))
        return router.route(request)
    except Exception as e:
        _reraise_as_http(e)


@app.post("/explain")
def explain_routing(request: RoutingRequest) -> dict[str, str]:
    """Generate a human-readable explanation of the routing decision.

    Args:
        request: RoutingRequest to explain.

    Returns:
        Dictionary with "explanation" key.

    Raises:
        HTTPException: If explanation generation fails.
    """
    try:
        router = get_router(_requested_strategy(request))
        explanation = router.explain(request)
        return {"explanation": explanation}
    except Exception as e:
        _reraise_as_http(e)


def _bind_host() -> str:
    """Read ``QUERYROUTER_HOST``, falling back when the value is blank."""
    host = os.getenv("QUERYROUTER_HOST", "127.0.0.1").strip()
    return host or "127.0.0.1"


def _bind_port() -> int:
    """Read ``QUERYROUTER_PORT`` as a TCP port, falling back to 8000.

    ``int(os.getenv(...))`` used to crash the process on ``QUERYROUTER_PORT=``
    (empty), ``abc``, or ``8000.0``. Out-of-range values are also ignored.
    """
    raw = os.getenv("QUERYROUTER_PORT", "8000").strip()
    try:
        port = int(raw)
    except (TypeError, ValueError):
        return 8000
    if not 1 <= port <= 65535:
        return 8000
    return port


def main() -> None:
    """Run the API with uvicorn (entry point of the ``queryrouter`` script).

    Host and port are read from ``QUERYROUTER_HOST`` and ``QUERYROUTER_PORT``
    (see ``.env.example``), defaulting to ``127.0.0.1:8000``.
    """
    uvicorn.run(app, host=_bind_host(), port=_bind_port())
