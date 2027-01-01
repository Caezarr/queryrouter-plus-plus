# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""OpenAI-compatible proxy for QueryRouter++.

Exposes /v1/chat/completions and /v1/models so that QueryRouter++ can be
used as a drop-in replacement for any OpenAI-compatible client (LibreChat,
Open WebUI, etc.).

The proxy:
  1. Reads the user's routing preference from the request.
  2. Routes the query to the optimal model via QueryRouter.
  3. Forwards the full chat request to the chosen provider's API.
  4. Streams the response back to the caller.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from queryrouter.api.dependencies import get_router
from queryrouter.api.presets import PresetConfig, PresetManager, list_presets, resolve_mode
from queryrouter.api.schemas import RoutingRequest, UserPreferences
from queryrouter.data.loaders import ModelProfile

router = APIRouter(prefix="/v1")

# ---------------------------------------------------------------------------
# Provider configuration
# ---------------------------------------------------------------------------

# Map provider name → (base_url, api_key_env_var)
PROVIDER_CONFIG: dict[str, tuple[str, str]] = {
    "OpenAI": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    # Anthropic does not offer an OpenAI-compatible endpoint natively.
    # Users must set QUERYROUTER_ANTHROPIC_BASE_URL to an OpenAI-compatible
    # proxy (e.g. LiteLLM) or leave empty to disable direct Anthropic routing.
    "Anthropic": ("", "ANTHROPIC_API_KEY"),
    "Google": ("https://generativelanguage.googleapis.com/v1beta/openai", "GOOGLE_API_KEY"),
    "DeepSeek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "Meta": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "Mistral AI": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "Alibaba": ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
}


def _provider_env_name(provider: str) -> str:
    """Env-var-safe provider name: "Mistral AI" -> "MISTRAL_AI"."""
    return re.sub(r"[^A-Z0-9]+", "_", provider.upper()).strip("_")


def _normalize_provider_url(url: str) -> str:
    """Strip padding, drop trailing slashes, and require http(s) with a host.

    Env overrides used to be forwarded as-is, so ``file://``, ``ftp://``, a
    missing host, or a trailing slash could produce an unexpected upstream
    URL. Invalid values are treated as missing so the proxy returns 503
    instead of calling an unsafe scheme.
    """
    url = url.strip().rstrip("/")
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return url


# Override base URLs via env vars (e.g. QUERYROUTER_OPENAI_BASE_URL,
# QUERYROUTER_MISTRAL_AI_BASE_URL)
def _get_provider_url(provider: str) -> str:
    env_key = f"QUERYROUTER_{_provider_env_name(provider)}_BASE_URL"
    default_url, _ = PROVIDER_CONFIG.get(provider, ("", ""))
    return _normalize_provider_url(os.getenv(env_key, default_url))


def _get_provider_key(provider: str) -> str:
    _, env_key = PROVIDER_CONFIG.get(provider, ("", ""))
    return os.getenv(env_key, "").strip()


# Extra numeric fields that are not declared on ChatCompletionRequest but are
# forwarded upstream. Field constraints on temperature/top_p do not cover them.
_FINITE_EXTRA_KEYS: tuple[str, ...] = (
    "presence_penalty",
    "frequency_penalty",
    "n",
    "seed",
    "top_logprobs",
    "max_completion_tokens",
)

# ---------------------------------------------------------------------------
# Request / response schemas (OpenAI-compatible subset)
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: str | list[Any] | None = None
    name: str | None = None
    # Tool-calling turns: dropping these makes the upstream reject the
    # conversation ("tool" messages must answer a prior tool_call id).
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "queryrouter-auto"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    stream: bool = False
    # QueryRouter++ custom fields
    routing_preference: str | None = Field(
        default=None,
        description="Routing preference: performance, cost, cost_performance, ecology, balanced",
    )

    model_config = {"extra": "allow"}

    @field_validator("temperature", "top_p", mode="before")
    @classmethod
    def sampling_params_must_be_finite(cls, value: object) -> object:
        """NaN/Infinity pass unconstrained floats and would be forwarded as invalid JSON."""
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value

    @model_validator(mode="after")
    def extra_numeric_params_must_be_finite(self) -> ChatCompletionRequest:
        """Passthrough extras (presence_penalty, n, …) skip field constraints."""
        extra = self.model_extra or {}
        for key in _FINITE_EXTRA_KEYS:
            value = extra.get(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, int | float) and not math.isfinite(float(value)):
                raise ValueError(f"{key} must be a finite number")
        return self


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_query(messages: list[ChatMessage]) -> str:
    """Extract the routing query from the last user message."""
    for msg in reversed(messages):
        if msg.role == "user" and msg.content:
            if isinstance(msg.content, str):
                if msg.content.strip():
                    return msg.content
                continue
            # Vision / multipart: take the first non-empty text block. A text
            # part without a string "text" (malformed client payload) is
            # skipped instead of raising KeyError -> 500.
            if isinstance(msg.content, list):
                for part in msg.content:
                    if not isinstance(part, dict) or part.get("type") != "text":
                        continue
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        return text
    return ""


def _normalize_preference(value: str) -> str:
    """Strip padding so MODE_TO_PRESET keys match LibreChat / client aliases."""
    return value.strip()


# Canonical preference string for each MODE_TO_PRESET alias. cost_performance
# must stay distinct from cost even though both resolve to the économique preset.
_PRESET_ID_TO_PREFERENCE: dict[str, str] = {
    "eco": "ecology",
    "performance": "performance",
    "economique": "cost",
    "equilibre": "balanced",
}


def _preference_for_mode_alias(alias: str) -> str:
    """Return the metadata preference string for a MODE_TO_PRESET key."""
    if alias in ("cost_performance", "cost-performance"):
        return "cost_performance"
    preset_id = PresetManager.MODE_TO_PRESET[alias]
    return _PRESET_ID_TO_PREFERENCE.get(preset_id, "balanced")


def _resolve_from_model_alias(model: str) -> tuple[PresetConfig, str] | None:
    """Resolve ``model`` via MODE_TO_PRESET, including ``queryrouter-`` prefixes.

    Substring matching used to skip the alias table, so ``mode-eco`` / ``eco``
    fell through to balanced, and ``queryrouter-economique`` matched the
    ``eco`` catch-all before the ``economique`` check.
    """
    key = model.strip().lower()
    candidates = [key]
    if key.startswith("queryrouter-"):
        candidates.append(key.removeprefix("queryrouter-"))
    for candidate in candidates:
        if candidate in PresetManager.MODE_TO_PRESET:
            return resolve_mode(candidate), _preference_for_mode_alias(candidate)
    return None


def _resolve_mode_and_preference(request: ChatCompletionRequest) -> tuple[PresetConfig, str]:
    """Resolve mode from request and return preset config + preference string.

    Supports LibreChat 4-modes preset names (mode-ecologique, mode-performance, etc.)
    as well as legacy preference names.

    Returns:
        Tuple of (PresetConfig, preference_string)
    """
    # 1. Explicit routing_preference field (highest priority for backward compatibility)
    if request.routing_preference:
        pref = _normalize_preference(request.routing_preference)
        if pref:
            preset = resolve_mode(pref)
            return preset, pref

    # 2. From extra body / modelKwargs (LibreChat sends custom params here)
    extra = request.model_extra or {}
    if "routing_preference" in extra:
        pref = _normalize_preference(str(extra["routing_preference"]))
        if pref:
            preset = resolve_mode(pref)
            return preset, pref
    model_kwargs = extra.get("modelKwargs", {})
    if isinstance(model_kwargs, dict) and "routing_preference" in model_kwargs:
        pref = _normalize_preference(str(model_kwargs["routing_preference"]))
        if pref:
            preset = resolve_mode(pref)
            return preset, pref

    # 3. Exact MODE_TO_PRESET aliases (mode-eco, eco, queryrouter-economique, …)
    aliased = _resolve_from_model_alias(request.model)
    if aliased is not None:
        return aliased

    # 4. Substring fallback for undocumented / compound model names
    model = request.model.strip().lower()

    # Check for exact/specific patterns first to avoid false matches
    if "cost_performance" in model or "cost-performance" in model:
        preset = resolve_mode("economique")
        return preset, "cost_performance"
    if "economique" in model:
        # Must run before the ``eco`` catch-all: "economique" contains "eco".
        preset = resolve_mode("economique")
        return preset, "cost"
    if (
        "ecology" in model
        or "ecologique" in model
        or (model.startswith("queryrouter-") and "eco" in model)
    ):
        preset = resolve_mode("eco")
        return preset, "ecology"
    if "performance" in model or "perf" in model:
        preset = resolve_mode("performance")
        return preset, "performance"
    if "cheap" in model or "cost" in model:
        preset = resolve_mode("economique")
        return preset, "cost"
    if "equilibre" in model or "balanced" in model or "auto" in model:
        preset = resolve_mode("equilibre")
        return preset, "balanced"

    # Default to equilibre/balanced
    preset = resolve_mode("equilibre")
    return preset, "balanced"


def _resolve_preference(request: ChatCompletionRequest) -> str:
    """Resolve routing preference from request.

    Wrapper around _resolve_mode_and_preference that returns only the preference string.
    Used by tests and legacy code.
    """
    _, preference = _resolve_mode_and_preference(request)
    return preference


# Standard OpenAI chat parameters forwarded verbatim when the client sends them.
# QueryRouter-only fields (routing_preference, modelKwargs) are never forwarded.
_PASSTHROUGH_PARAMS: tuple[str, ...] = (
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "n",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "user",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "max_completion_tokens",
    "stream_options",
)


def _build_upstream_body(
    request: ChatCompletionRequest,
    model_id: str,
) -> dict[str, Any]:
    """Build the request body for the upstream provider."""
    body: dict[str, Any] = {
        "model": model_id,
        "messages": [m.model_dump(exclude_none=True) for m in request.messages],
        "stream": request.stream,
    }
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.max_tokens is not None:
        body["max_tokens"] = request.max_tokens
    extra = request.model_extra or {}
    for key in _PASSTHROUGH_PARAMS:
        if extra.get(key) is not None:
            body[key] = extra[key]
    return body


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/models")
def list_models() -> dict[str, Any]:
    """OpenAI-compatible model listing.

    Returns the 4 LibreChat preset modes instead of actual models,
    for the simplified 4-modes integration.
    """
    presets = list_presets()
    now = int(time.time())

    # Map preset IDs to LibreChat mode names
    mode_names = {
        "eco": "mode-ecologique",
        "performance": "mode-performance",
        "economique": "mode-economique",
        "equilibre": "mode-equilibre",
    }

    data = []
    for preset in presets:
        preset_id = preset["id"]
        mode_name = mode_names.get(preset_id, f"mode-{preset_id}")
        data.append(
            {
                "id": mode_name,
                "object": "model",
                "created": now,
                "owned_by": "queryrouter",
                "queryrouter": {
                    "name": preset["name"],
                    "description": preset["description"],
                    "icon": preset["icon"],
                },
            }
        )

    return {
        "object": "list",
        "data": data,
    }


@router.post("/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> Any:
    """OpenAI-compatible chat completions with intelligent routing.

    Accepts standard OpenAI chat format. Routes to the best model based
    on the user's mode/preset, then proxies the request to the provider.

    Supports LibreChat 4-modes preset names (mode-ecologique, mode-performance, etc.)
    """
    qr = get_router()

    # --- Resolve mode and preset ---
    preset, preference = _resolve_mode_and_preference(request)
    query_text = _extract_query(request.messages)

    if not query_text:
        raise HTTPException(status_code=400, detail="No user message found")

    # Build routing request with preset configuration
    # The preset's own weights and allowed_models override the generic PRESET_WEIGHTS.
    routing_req = RoutingRequest(
        query=query_text,
        preferences=UserPreferences(
            optimize_for="custom",
            weights=preset.weights,  # Use preset's custom weights
            allowed_models=preset.allowed_models,  # Use preset's allowed models
        ),
        context={
            "preset_id": preset.name.lower().replace(" ", "_"),
            "preset_name": preset.name,
            "preset_icon": preset.icon,
        },
    )

    # Route with preset-specific strategy and cascade threshold
    router = get_router(preset.strategy, preset.cascade_threshold)
    routing_resp = router.route(routing_req)
    chosen_id = routing_resp.recommended_model

    if chosen_id == "none":
        raise HTTPException(status_code=503, detail="No model satisfies the given constraints")

    # --- Resolve provider ---
    model_profile: ModelProfile = qr.registry.get_by_id(chosen_id)
    provider = model_profile.provider
    base_url = _get_provider_url(provider)
    api_key = _get_provider_key(provider)

    if not base_url or not api_key:
        raise HTTPException(
            status_code=503,
            detail=f"Provider '{provider}' not configured. Set the API key and base URL.",
        )

    # --- Proxy ---
    upstream_body = _build_upstream_body(request, chosen_id)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    url = f"{base_url.rstrip('/')}/chat/completions"

    if request.stream:
        return StreamingResponse(
            _stream_proxy(
                url,
                headers,
                upstream_body,
                chosen_id,
                preset,
                routing_resp,
                model_profile.name,
                provider,
                preference,
                [{"model_id": s.model_id, "score": s.score} for s in routing_resp.scores[:3]],
            ),
            media_type="text/event-stream",
        )

    # Non-streaming
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            resp = await client.post(url, json=upstream_body, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=_upstream_error_status(exc),
                detail=_upstream_error_message(provider, exc),
            ) from exc
        if resp.status_code != 200:
            raise HTTPException(status_code=_client_status(resp.status_code), detail=resp.text)
        try:
            data = resp.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            # A 200 with an HTML error page or a truncated body is an upstream
            # fault, not a QueryRouter crash: answer 502 like an unreachable one.
            raise HTTPException(
                status_code=502,
                detail=f"Provider '{provider}' returned an invalid JSON response",
            )
        if _is_error_payload(data):
            # LiteLLM and some proxies answer HTTP 200 with an OpenAI error
            # object. Returning that as success hid the failure from clients.
            # Empty ``choices: []`` is the same failure as a missing choices key.
            raise HTTPException(
                status_code=_error_payload_status(data["error"]),
                detail=_error_payload_message(provider, data["error"]),
            )
        # Inject routing metadata with preset info
        data["queryrouter"] = {
            "mode": preset.name.lower().replace(" ", "_"),
            "mode_name": preset.name,
            "mode_icon": preset.icon,
            "model_used": chosen_id,
            "model_display_name": model_profile.name,
            "provider": provider,
            "preference": preference,
            "explanation": routing_resp.explanation,
            "scores": [{"model_id": s.model_id, "score": s.score} for s in routing_resp.scores[:3]],
        }
        return data


def _client_status(upstream_status: int) -> int:
    """Map an upstream provider status to the status QueryRouter answers.

    A 401/403 from the provider means QueryRouter's own provider key is
    missing, revoked or under-scoped. Passing it through tells the client its
    credentials are wrong when they are not, so answer 502 (bad gateway).

    A 500 from the provider used to be forwarded as-is, which looks like
    QueryRouter itself crashed. Other 5xx stay as gateway failures except
    503/504, which still describe overload and timeout accurately.
    """
    if upstream_status in (401, 403):
        return 502
    if 500 <= upstream_status <= 599 and upstream_status not in (503, 504):
        return 502
    return upstream_status


def _is_error_payload(data: dict[str, Any]) -> bool:
    """True when a JSON body is an upstream error, not a chat completion.

    OpenAI error objects omit ``choices``. Some proxies still include
    ``"choices": []``, which used to be treated as a successful completion.
    """
    if data.get("error") is None:
        return False
    choices = data.get("choices")
    return choices is None or choices == []


def _error_payload_status(error: object) -> int:
    """Map a JSON error payload (HTTP 200 with ``error``) to a client status."""
    if isinstance(error, dict):
        code = error.get("code")
        if isinstance(code, int):
            return _client_status(code)
        if isinstance(code, str) and code.isdigit():
            return _client_status(int(code))
    return 502


def _error_payload_message(provider: str, error: object) -> str:
    """Human-readable detail for a JSON error payload from the provider."""
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            return message
    if isinstance(error, str) and error.strip():
        return error
    return f"Provider '{provider}' returned an error"


def _upstream_error_status(exc: BaseException) -> int:
    """Map an httpx failure to the HTTP status QueryRouter answers.

    Timeouts are 504 Gateway Timeout; other transport failures stay 502.
    """
    if isinstance(exc, httpx.TimeoutException):
        return 504
    return 502


def _upstream_error_message(provider: str, exc: BaseException) -> str:
    """Human-readable proxy error for an httpx transport failure."""
    kind = type(exc).__name__
    if isinstance(exc, httpx.TimeoutException):
        return f"Provider '{provider}' timed out: {kind}"
    return f"Provider '{provider}' unreachable: {kind}"


def _sse_error(message: str, code: int) -> str:
    """Format an OpenAI-style error as one SSE event."""
    return f"data: {json.dumps({'error': {'message': message, 'code': code}})}\n\n"


def _sse_data_payload(line: str) -> str | None:
    """Return the payload of a ``data:`` SSE line, or None if it is not one.

    The spec allows an optional space after the colon. Some providers emit
    ``data:{...}`` without that space, which used to skip metadata injection
    because the matcher required ``data: ``.
    """
    if not line.startswith("data:"):
        return None
    return line[5:].lstrip()


async def _stream_proxy(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    chosen_id: str,
    preset: PresetConfig,
    routing_resp: Any,
    model_display_name: str,
    provider: str,
    preference: str,
    scores: list[dict[str, Any]],
) -> Any:
    """Stream SSE events from upstream, injecting routing info in the first chunk.

    The injected ``queryrouter`` block carries the same fields as the
    non-streaming response.
    """
    first = True
    try:
        async with (
            httpx.AsyncClient(timeout=120.0) as client,
            client.stream("POST", url, json=body, headers=headers) as resp,
        ):
            if resp.status_code != 200:
                error_body = await resp.aread()
                yield _sse_error(
                    error_body.decode(errors="replace"), _client_status(resp.status_code)
                )
                return

            async for line in resp.aiter_lines():
                if not line:
                    yield "\n"
                    continue

                payload = _sse_data_payload(line)
                if payload is not None and payload != "[DONE]":
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        chunk = None
                    else:
                        # Error objects can arrive after a successful first
                        # chunk. Checking only ``first`` used to forward them
                        # as completion data (and still emit ``[DONE]``).
                        if isinstance(chunk, dict) and _is_error_payload(chunk):
                            yield _sse_error(
                                _error_payload_message(provider, chunk["error"]),
                                _error_payload_status(chunk["error"]),
                            )
                            return
                        # Only object payloads can carry the injected metadata.
                        # Arrays, null, or primitives must be forwarded as-is;
                        # assigning chunk["queryrouter"] would TypeError the
                        # generator and drop the rest of the stream.
                        if first and isinstance(chunk, dict):
                            first = False
                            chunk["queryrouter"] = {
                                "mode": preset.name.lower().replace(" ", "_"),
                                "mode_name": preset.name,
                                "mode_icon": preset.icon,
                                "model_used": chosen_id,
                                "model_display_name": model_display_name,
                                "provider": provider,
                                "preference": preference,
                                "explanation": routing_resp.explanation,
                                "scores": scores,
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                            continue
                    if first:
                        first = False

                if line.startswith("data:"):
                    yield f"{line}\n\n"
                else:
                    yield f"{line}\n"
    except httpx.HTTPError as exc:
        # The 200 + SSE headers are already sent, so an HTTP status is no
        # longer possible: report the failure as an OpenAI-style error event
        # instead of dropping the connection mid-stream.
        yield _sse_error(
            _upstream_error_message(provider, exc),
            _upstream_error_status(exc),
        )
