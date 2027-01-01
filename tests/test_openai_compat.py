# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""Tests for the OpenAI-compatible proxy endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from queryrouter._paths import DEFAULT_DATA_DIR
from queryrouter.api.main import app
from queryrouter.api.openai_compat import (
    PROVIDER_CONFIG,
    ChatCompletionRequest,
    ChatMessage,
    _build_upstream_body,
    _extract_query,
    _get_provider_key,
    _get_provider_url,
    _provider_env_name,
    _resolve_mode_and_preference,
    _resolve_preference,
)
from queryrouter.data.loaders import ModelRegistry

client = TestClient(app)


class TestListModels:
    def test_returns_models(self) -> None:
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert len(data["data"]) > 0

    def test_includes_preset_models(self) -> None:
        response = client.get("/v1/models")
        ids = [m["id"] for m in response.json()["data"]]
        assert "mode-ecologique" in ids
        assert "mode-performance" in ids
        assert "mode-economique" in ids
        assert "mode-equilibre" in ids

    def test_includes_real_models(self) -> None:
        response = client.get("/v1/models")
        data = response.json()["data"]
        # Should return the 4 LibreChat mode presets
        assert len(data) == 4
        assert all(m["id"].startswith("mode-") for m in data)


class TestExtractQuery:
    def test_last_user_message(self) -> None:
        messages = [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="First question"),
            ChatMessage(role="assistant", content="Answer"),
            ChatMessage(role="user", content="Second question"),
        ]
        assert _extract_query(messages) == "Second question"

    def test_no_user_message(self) -> None:
        messages = [ChatMessage(role="system", content="System prompt")]
        assert _extract_query(messages) == ""

    def test_multipart_content(self) -> None:
        messages = [
            ChatMessage(
                role="user",
                content=[
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                    {"type": "text", "text": "What is this?"},
                ],
            ),
        ]
        assert _extract_query(messages) == "What is this?"

    def test_text_part_without_text_is_skipped(self) -> None:
        messages = [
            ChatMessage(
                role="user",
                content=[
                    {"type": "text"},
                    {"type": "text", "text": None},
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "Real question"},
                ],
            ),
        ]
        assert _extract_query(messages) == "Real question"

    def test_blank_last_message_falls_back_to_previous_user_message(self) -> None:
        messages = [
            ChatMessage(role="user", content="Earlier question"),
            ChatMessage(role="assistant", content="Answer"),
            ChatMessage(role="user", content="   "),
        ]
        assert _extract_query(messages) == "Earlier question"

    def test_only_malformed_parts_returns_empty(self) -> None:
        messages = [ChatMessage(role="user", content=[{"type": "text"}])]
        assert _extract_query(messages) == ""


class TestResolvePreference:
    def test_explicit_field(self) -> None:
        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            routing_preference="cost",
        )
        assert _resolve_preference(req) == "cost"

    def test_padded_ecology_preference_is_not_balanced(self) -> None:
        """Surrounding whitespace used to miss MODE_TO_PRESET and fall back to équilibré."""
        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            routing_preference=" ecology ",
        )
        preset, pref = _resolve_mode_and_preference(req)
        assert pref == "ecology"
        assert preset.weights["w_ecology"] > 0.5

    def test_padded_preference_in_model_kwargs(self) -> None:
        req = ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "modelKwargs": {"routing_preference": " cost "},
            }
        )
        preset, pref = _resolve_mode_and_preference(req)
        assert pref == "cost"
        assert preset.weights["w_cost"] > 0.5

    def test_from_model_name(self) -> None:
        req = ChatCompletionRequest(
            model="queryrouter-ecology",
            messages=[ChatMessage(role="user", content="hi")],
        )
        assert _resolve_preference(req) == "ecology"

    def test_cost_performance_from_model(self) -> None:
        req = ChatCompletionRequest(
            model="queryrouter-cost_performance",
            messages=[ChatMessage(role="user", content="hi")],
        )
        assert _resolve_preference(req) == "cost_performance"

    def test_defaults_to_balanced(self) -> None:
        req = ChatCompletionRequest(
            model="queryrouter-auto",
            messages=[ChatMessage(role="user", content="hi")],
        )
        assert _resolve_preference(req) == "balanced"

    def test_explicit_ecology_uses_same_preset_as_ecology_model_name(self) -> None:
        """routing_preference=ecology must not silently fall back to balanced."""
        from_field = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            routing_preference="ecology",
        )
        from_model = ChatCompletionRequest(
            model="queryrouter-ecology",
            messages=[ChatMessage(role="user", content="hi")],
        )
        preset_field, pref_field = _resolve_mode_and_preference(from_field)
        preset_model, pref_model = _resolve_mode_and_preference(from_model)
        assert pref_field == pref_model == "ecology"
        assert preset_field.weights == preset_model.weights
        assert preset_field.weights["w_ecology"] > 0.5

    def test_explicit_cost_performance_uses_economique_preset(self) -> None:
        from_field = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            routing_preference="cost_performance",
        )
        from_model = ChatCompletionRequest(
            model="queryrouter-cost_performance",
            messages=[ChatMessage(role="user", content="hi")],
        )
        preset_field, pref_field = _resolve_mode_and_preference(from_field)
        preset_model, pref_model = _resolve_mode_and_preference(from_model)
        assert pref_field == pref_model == "cost_performance"
        assert preset_field.weights == preset_model.weights
        assert preset_field.weights["w_cost"] > 0.5

    @pytest.mark.parametrize("model", ["mode-eco", "eco", " mode-eco "])
    def test_mode_eco_alias_uses_ecology_preset_not_balanced(self, model: str) -> None:
        """MODE_TO_PRESET maps mode-eco/eco to ecology, but the model-name path
        never consulted that table, so these aliases silently used équilibré.
        """
        req = ChatCompletionRequest(
            model=model,
            messages=[ChatMessage(role="user", content="hi")],
        )
        preset, pref = _resolve_mode_and_preference(req)
        assert pref == "ecology"
        assert preset.weights["w_ecology"] > 0.5

    def test_queryrouter_economique_is_not_ecology(self) -> None:
        """``queryrouter-`` + substring ``eco`` used to match before ``economique``."""
        req = ChatCompletionRequest(
            model="queryrouter-economique",
            messages=[ChatMessage(role="user", content="hi")],
        )
        preset, pref = _resolve_mode_and_preference(req)
        assert pref == "cost"
        assert preset.weights["w_cost"] > 0.5
        eco = ChatCompletionRequest(
            model="queryrouter-eco",
            messages=[ChatMessage(role="user", content="hi")],
        )
        eco_preset, eco_pref = _resolve_mode_and_preference(eco)
        assert eco_pref == "ecology"
        assert eco_preset.weights["w_ecology"] > 0.5


class TestChatCompletionRequestValidation:
    """NaN/Inf sampling params and non-positive max_tokens used to be forwarded upstream."""

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, 2.01])
    def test_invalid_temperature_rejected(self, value: float) -> None:
        with pytest.raises(ValidationError, match="temperature"):
            ChatCompletionRequest(
                messages=[ChatMessage(role="user", content="hi")],
                temperature=value,
            )

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
    def test_invalid_top_p_rejected(self, value: float) -> None:
        with pytest.raises(ValidationError, match="top_p"):
            ChatCompletionRequest(
                messages=[ChatMessage(role="user", content="hi")],
                top_p=value,
            )

    @pytest.mark.parametrize("value", [0, -1])
    def test_non_positive_max_tokens_rejected(self, value: int) -> None:
        with pytest.raises(ValidationError, match="max_tokens"):
            ChatCompletionRequest(
                messages=[ChatMessage(role="user", content="hi")],
                max_tokens=value,
            )

    @pytest.mark.parametrize(
        "key,value",
        [
            ("presence_penalty", float("nan")),
            ("frequency_penalty", float("inf")),
            ("n", float("nan")),
            ("seed", float("inf")),
            ("top_logprobs", float("-inf")),
            ("max_completion_tokens", float("nan")),
        ],
    )
    def test_non_finite_extra_numeric_params_rejected(self, key: str, value: float) -> None:
        with pytest.raises(ValidationError, match=key):
            ChatCompletionRequest.model_validate(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    key: value,
                }
            )

    def test_finite_extra_numeric_params_accepted(self) -> None:
        req = ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "presence_penalty": 0.5,
                "frequency_penalty": 0.0,
                "n": 1,
                "seed": 7,
            }
        )
        body = _build_upstream_body(req, "gpt-test")
        assert body["presence_penalty"] == 0.5
        assert body["frequency_penalty"] == 0.0
        assert body["n"] == 1
        assert body["seed"] == 7

    def test_nan_presence_penalty_returns_422(self) -> None:
        body = (
            '{"model": "queryrouter-auto", "messages": [{"role": "user", "content": "hi"}],'
            ' "presence_penalty": NaN}'
        )
        response = client.post(
            "/v1/chat/completions",
            content=body,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422

    def test_valid_sampling_params_accepted(self) -> None:
        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            temperature=0.7,
            top_p=1.0,
            max_tokens=16,
        )
        assert req.temperature == 0.7
        assert req.top_p == 1.0
        assert req.max_tokens == 16

    def test_nan_temperature_returns_422(self) -> None:
        body = (
            '{"model": "queryrouter-auto", "messages": [{"role": "user", "content": "hi"}],'
            ' "temperature": NaN}'
        )
        response = client.post(
            "/v1/chat/completions",
            content=body,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422

    def test_temperature_above_two_returns_422(self) -> None:
        """OpenAI documents temperature in [0, 2]; ge=0 used to forward 2.5 upstream."""
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 2.5,
            },
        )
        assert response.status_code == 422

    def test_temperature_two_is_accepted(self) -> None:
        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="hi")],
            temperature=2.0,
        )
        assert req.temperature == 2.0


class TestChatCompletionsRouting:
    """Test that the endpoint routes correctly (without hitting upstream)."""

    def test_no_provider_returns_503(self) -> None:
        """Without API keys configured, proxy should fail with 503."""
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 503

    def test_empty_messages_returns_400(self) -> None:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "system", "content": "System only"}],
            },
        )
        assert response.status_code == 400

    def test_empty_messages_array_returns_422(self) -> None:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [],
            },
        )
        assert response.status_code == 422

    def test_upstream_timeout_returns_504(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _configure_all_providers(monkeypatch)

        async def _timeout(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
            raise httpx.ReadTimeout("timed out")

        monkeypatch.setattr(httpx.AsyncClient, "post", _timeout)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 504
        detail = response.json()["detail"]
        assert "timed out" in detail
        assert "ReadTimeout" in detail

    def test_unreachable_upstream_returns_502(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _configure_all_providers(monkeypatch)

        async def _unreachable(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
            raise httpx.ConnectError("unreachable")

        monkeypatch.setattr(httpx.AsyncClient, "post", _unreachable)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 502
        assert "unreachable" in response.json()["detail"]

    def test_non_json_upstream_body_returns_502(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _configure_all_providers(monkeypatch)

        async def _html_page(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(200, text="<html>Bad gateway</html>")

        monkeypatch.setattr(httpx.AsyncClient, "post", _html_page)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 502
        assert "invalid JSON" in response.json()["detail"]

    def test_malformed_text_part_returns_400(self) -> None:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": [{"type": "text"}]}],
            },
        )
        assert response.status_code == 400

    @pytest.mark.parametrize("upstream_status", [401, 403])
    def test_upstream_auth_error_returns_502(
        self, monkeypatch: pytest.MonkeyPatch, upstream_status: int
    ) -> None:
        _configure_all_providers(monkeypatch)

        async def _denied(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(upstream_status, text="invalid api key")

        monkeypatch.setattr(httpx.AsyncClient, "post", _denied)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 502

    def test_upstream_500_returns_502(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _configure_all_providers(monkeypatch)

        async def _crash(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(500, text="internal error")

        monkeypatch.setattr(httpx.AsyncClient, "post", _crash)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 502

    def test_upstream_503_status_is_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _configure_all_providers(monkeypatch)

        async def _overloaded(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(503, text="overloaded")

        monkeypatch.setattr(httpx.AsyncClient, "post", _overloaded)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 503

    def test_json_error_object_on_http_200_returns_502(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure_all_providers(monkeypatch)

        async def _error_json(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(
                200,
                json={"error": {"message": "model overloaded", "code": 500}},
            )

        monkeypatch.setattr(httpx.AsyncClient, "post", _error_json)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 502
        assert "model overloaded" in response.json()["detail"]

    def test_json_error_string_on_http_200_returns_502(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure_all_providers(monkeypatch)

        async def _error_str(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(200, json={"error": "upstream exploded"})

        monkeypatch.setattr(httpx.AsyncClient, "post", _error_str)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 502
        assert "upstream exploded" in response.json()["detail"]

    def test_json_error_object_with_empty_choices_returns_502(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Some proxies send ``{"error": ..., "choices": []}`` on HTTP 200."""
        _configure_all_providers(monkeypatch)

        async def _error_empty_choices(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> httpx.Response:
            return httpx.Response(
                200,
                json={"error": {"message": "no capacity", "code": 500}, "choices": []},
            )

        monkeypatch.setattr(httpx.AsyncClient, "post", _error_empty_choices)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 502
        assert "no capacity" in response.json()["detail"]
        assert "queryrouter" not in response.json()

    def test_upstream_rate_limit_status_is_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _configure_all_providers(monkeypatch)

        async def _limited(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> httpx.Response:
            return httpx.Response(429, text="rate limited")

        monkeypatch.setattr(httpx.AsyncClient, "post", _limited)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 429

    def test_upstream_timeout_while_streaming_sends_504_error_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure_all_providers(monkeypatch)

        @asynccontextmanager
        async def _timeout_stream(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[httpx.Response]:
            raise httpx.ConnectTimeout("timed out")
            yield  # pragma: no cover

        monkeypatch.setattr(httpx.AsyncClient, "stream", _timeout_stream)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        event = json.loads(response.text.strip().removeprefix("data: "))
        assert event["error"]["code"] == 504
        assert "timed out" in event["error"]["message"]

    def test_mid_stream_timeout_sends_504_after_partial_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure_all_providers(monkeypatch)

        class _PartialThenTimeout:
            status_code = 200

            async def aiter_lines(self) -> AsyncIterator[str]:
                yield 'data: {"id": "chunk-1"}'
                raise httpx.ReadTimeout("timed out")

        @asynccontextmanager
        async def _partial_stream(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[Any]:
            yield _PartialThenTimeout()

        monkeypatch.setattr(httpx.AsyncClient, "stream", _partial_stream)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        assert 'data: {"id": "chunk-1"}' in response.text or '"id": "chunk-1"' in response.text
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1]["error"]["code"] == 504

    def test_unreachable_upstream_while_streaming_sends_error_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure_all_providers(monkeypatch)

        @asynccontextmanager
        async def _unreachable_stream(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[httpx.Response]:
            raise httpx.ConnectError("unreachable")
            yield  # pragma: no cover

        monkeypatch.setattr(httpx.AsyncClient, "stream", _unreachable_stream)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        event = json.loads(response.text.strip().removeprefix("data: "))
        assert event["error"]["code"] == 502
        assert "unreachable" in event["error"]["message"]

    def test_first_sse_error_object_is_not_treated_as_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure_all_providers(monkeypatch)

        @asynccontextmanager
        async def _error_stream(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[httpx.Response]:
            request = httpx.Request("POST", "http://upstream.invalid/v1/chat/completions")
            yield httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"error": {"message": "boom", "code": 500}}\n\ndata: [DONE]\n\n',
            )

        monkeypatch.setattr(httpx.AsyncClient, "stream", _error_stream)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        event = json.loads(response.text.strip().splitlines()[0].removeprefix("data: "))
        assert event["error"]["code"] == 502
        assert "boom" in event["error"]["message"]
        assert "queryrouter" not in event
        assert "data: [DONE]" not in response.text

    def test_first_sse_error_object_with_empty_choices_is_not_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _configure_all_providers(monkeypatch)

        @asynccontextmanager
        async def _error_empty_choices_stream(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[httpx.Response]:
            request = httpx.Request("POST", "http://upstream.invalid/v1/chat/completions")
            yield httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"error": {"message": "boom", "code": 500}, "choices": []}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )

        monkeypatch.setattr(httpx.AsyncClient, "stream", _error_empty_choices_stream)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        event = json.loads(response.text.strip().splitlines()[0].removeprefix("data: "))
        assert event["error"]["code"] == 502
        assert "boom" in event["error"]["message"]
        assert "queryrouter" not in event
        assert "data: [DONE]" not in response.text

    def test_later_sse_error_object_is_not_treated_as_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An error payload after the first chunk used to be forwarded as data."""
        _configure_all_providers(monkeypatch)

        @asynccontextmanager
        async def _mid_stream_error(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[httpx.Response]:
            request = httpx.Request("POST", "http://upstream.invalid/v1/chat/completions")
            yield httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"id": "chunk-1"}\n\n'
                    b'data: {"error": {"message": "mid-stream boom", "code": 500},'
                    b' "choices": []}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )

        monkeypatch.setattr(httpx.AsyncClient, "stream", _mid_stream_error)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[0]["id"] == "chunk-1"
        assert "queryrouter" in events[0]
        assert events[-1]["error"]["code"] == 502
        assert "mid-stream boom" in events[-1]["error"]["message"]
        assert "data: [DONE]" not in response.text

    def test_unspaced_first_sse_data_line_gets_routing_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Some providers emit ``data:{...}``; requiring ``data: `` skipped injection."""
        _configure_all_providers(monkeypatch)

        @asynccontextmanager
        async def _unspaced_stream(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[httpx.Response]:
            request = httpx.Request("POST", "http://upstream.invalid/v1/chat/completions")
            yield httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=b'data:{"id": "chunk-1"}\n\ndata: [DONE]\n\n',
            )

        monkeypatch.setattr(httpx.AsyncClient, "stream", _unspaced_stream)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert events[0]["id"] == "chunk-1"
        assert "queryrouter" in events[0]
        assert "data: [DONE]" in response.text

    def test_non_object_first_sse_chunk_is_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A JSON array/null first chunk must not TypeError the SSE generator."""
        _configure_all_providers(monkeypatch)

        @asynccontextmanager
        async def _array_stream(
            self: httpx.AsyncClient, *args: Any, **kwargs: Any
        ) -> AsyncIterator[httpx.Response]:
            request = httpx.Request("POST", "http://upstream.invalid/v1/chat/completions")
            yield httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=b"data: []\n\ndata: [DONE]\n\n",
            )

        monkeypatch.setattr(httpx.AsyncClient, "stream", _array_stream)
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "queryrouter-auto",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert response.status_code == 200
        assert "data: []" in response.text
        assert "data: [DONE]" in response.text


def _configure_all_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every provider a key and an unroutable base URL."""
    for provider, (_, key_env) in PROVIDER_CONFIG.items():
        monkeypatch.setenv(key_env, "test-key")
        monkeypatch.setenv(
            f"QUERYROUTER_{_provider_env_name(provider)}_BASE_URL",
            "http://upstream.invalid/v1",
        )


class TestBuildUpstreamBody:
    def test_forwards_standard_openai_params(self) -> None:
        req = ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["END"],
                "seed": 7,
                "tool_choice": "auto",
                "tools": [{"type": "function", "function": {"name": "weather"}}],
                "response_format": {"type": "json_object"},
                "routing_preference": "cost",
                "modelKwargs": {"routing_preference": "cost"},
            }
        )
        body = _build_upstream_body(req, "gpt-test")
        assert body["model"] == "gpt-test"
        assert body["stop"] == ["END"]
        assert body["seed"] == 7
        assert body["tool_choice"] == "auto"
        assert body["tools"][0]["function"]["name"] == "weather"
        assert body["response_format"] == {"type": "json_object"}
        assert "routing_preference" not in body
        assert "modelKwargs" not in body

    def test_keeps_tool_call_fields_on_messages(self) -> None:
        req = ChatCompletionRequest.model_validate(
            {
                "messages": [
                    {"role": "user", "content": "Weather in Lille?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "weather", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
                ]
            }
        )
        messages = _build_upstream_body(req, "gpt-test")["messages"]
        assert messages[1]["tool_calls"][0]["id"] == "call_1"
        assert "content" not in messages[1]
        assert messages[2]["tool_call_id"] == "call_1"


class TestProviderConfig:
    """Every provider in the model data must be reachable through the proxy."""

    def test_every_data_provider_has_proxy_config(self) -> None:
        providers = ModelRegistry(DEFAULT_DATA_DIR).list_providers()
        missing = [p for p in providers if p not in PROVIDER_CONFIG]
        assert missing == []

    def test_mistral_resolves_url_and_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
        assert _get_provider_url("Mistral AI") == "https://api.mistral.ai/v1"
        assert _get_provider_key("Mistral AI") == "test-key"

    def test_base_url_override_uses_env_safe_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert _provider_env_name("Mistral AI") == "MISTRAL_AI"
        monkeypatch.setenv("QUERYROUTER_MISTRAL_AI_BASE_URL", "http://proxy.local/v1")
        assert _get_provider_url("Mistral AI") == "http://proxy.local/v1"

    def test_trailing_slash_on_base_url_is_stripped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QUERYROUTER_OPENAI_BASE_URL", "https://proxy.local/v1/")
        assert _get_provider_url("OpenAI") == "https://proxy.local/v1"

    @pytest.mark.parametrize(
        "url",
        [
            "ftp://evil.example/v1",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "ws://proxy.local/v1",
            "not-a-url",
            "https://",
        ],
    )
    def test_invalid_base_url_scheme_is_treated_as_missing(
        self, monkeypatch: pytest.MonkeyPatch, url: str
    ) -> None:
        monkeypatch.setenv("QUERYROUTER_OPENAI_BASE_URL", url)
        assert _get_provider_url("OpenAI") == ""

    def test_whitespace_url_and_key_are_treated_as_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QUERYROUTER_OPENAI_BASE_URL", "   ")
        monkeypatch.setenv("OPENAI_API_KEY", "  \t")
        assert _get_provider_url("OpenAI") == ""
        assert _get_provider_key("OpenAI") == ""
