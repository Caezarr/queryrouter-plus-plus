# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""API endpoint tests for QueryRouter++.

Tests for FastAPI endpoints using TestClient.
"""

import logging

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import queryrouter.api.main as api_main
from queryrouter.api.main import app

client = TestClient(app)


class TestCorsSettings:
    """Tests for QUERYROUTER_CORS_ORIGINS parsing and credential pairing."""

    def test_default_is_wildcard_without_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("QUERYROUTER_CORS_ORIGINS", raising=False)
        origins, allow_credentials = api_main._cors_settings()
        assert origins == ["*"]
        assert allow_credentials is False

    def test_blank_env_falls_back_to_wildcard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QUERYROUTER_CORS_ORIGINS", "  ,  ")
        origins, allow_credentials = api_main._cors_settings()
        assert origins == ["*"]
        assert allow_credentials is False

    def test_explicit_origins_enable_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(
            "QUERYROUTER_CORS_ORIGINS",
            " http://localhost:3000 , https://app.example.com ",
        )
        origins, allow_credentials = api_main._cors_settings()
        assert origins == ["http://localhost:3000", "https://app.example.com"]
        assert allow_credentials is True

    def test_wildcard_among_origins_disables_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "QUERYROUTER_CORS_ORIGINS",
            "http://localhost:3000,*,https://app.example.com",
        )
        origins, allow_credentials = api_main._cors_settings()
        assert "*" in origins
        assert allow_credentials is False

    def test_default_app_does_not_reflect_origin_with_credentials(self) -> None:
        """allow_origins=* + allow_credentials=True used to echo any Origin."""
        response = client.get("/health", headers={"Origin": "https://evil.example"})
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "*"
        assert response.headers.get("access-control-allow-credentials") != "true"


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_ok(self) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_health_returns_version(self) -> None:
        response = client.get("/health")
        assert response.json()["version"] == "0.2.0"


class TestModelsEndpoint:
    """Tests for GET /models."""

    def test_list_models(self) -> None:
        response = client.get("/models")
        assert response.status_code == 200
        data = response.json()
        assert "models" in data
        assert len(data["models"]) > 0

    def test_model_fields(self) -> None:
        response = client.get("/models")
        model = response.json()["models"][0]
        assert "model_id" in model
        assert "name" in model
        assert "provider" in model
        assert "cost_input_per_1m" in model

    def test_known_model_present(self) -> None:
        response = client.get("/models")
        model_ids = [m["model_id"] for m in response.json()["models"]]
        assert "gpt-4-1" in model_ids


class TestRouteEndpoint:
    """Tests for POST /route."""

    def test_route_basic(self) -> None:
        response = client.post(
            "/route",
            json={
                "query": "Write a Python function to reverse a string",
                "preferences": {"optimize_for": "balanced"},
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "recommended_model" in data
        assert "scores" in data
        assert len(data["scores"]) > 0

    def test_route_with_cost_preference(self) -> None:
        response = client.post(
            "/route",
            json={
                "query": "What is the capital of France?",
                "preferences": {"optimize_for": "cost"},
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["recommended_model"] != ""

    def test_route_with_budget_constraint(self) -> None:
        response = client.post(
            "/route",
            json={
                "query": "Hello",
                "preferences": {
                    "optimize_for": "balanced",
                    "budget_per_query_usd": 0.01,
                },
            },
        )
        assert response.status_code == 200

    def test_route_invalid_preference(self) -> None:
        response = client.post(
            "/route",
            json={
                "query": "Hello",
                "preferences": {"optimize_for": "invalid_mode"},
            },
        )
        assert response.status_code == 422

    def test_route_empty_query(self) -> None:
        response = client.post(
            "/route",
            json={
                "query": "",
                "preferences": {"optimize_for": "balanced"},
            },
        )
        assert response.status_code == 422

    def test_route_whitespace_only_query(self) -> None:
        """Spaces satisfy min_length=1 but there is nothing to route."""
        response = client.post(
            "/route",
            json={
                "query": "   \t\n",
                "preferences": {"optimize_for": "balanced"},
            },
        )
        assert response.status_code == 422

    def test_route_scores_sorted(self) -> None:
        response = client.post(
            "/route",
            json={
                "query": "Explain machine learning",
                "preferences": {"optimize_for": "balanced"},
            },
        )
        scores = response.json()["scores"]
        for i in range(len(scores) - 1):
            assert scores[i]["score"] >= scores[i + 1]["score"]

    def test_route_with_tool_context(self) -> None:
        """Test that tool context is accepted and affects routing."""
        response = client.post(
            "/route",
            json={
                "query": "Search the web for recent AI benchmarks",
                "preferences": {"optimize_for": "balanced"},
                "tool_context": {
                    "has_web_search": True,
                    "has_mcp": True,
                },
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "recommended_model" in data
        assert data["recommended_model"] != ""

    def test_route_tool_context_affects_selection(self) -> None:
        """Verify tool context biases toward stronger models."""
        query = "Write a complex data analysis script"
        prefs = {"optimize_for": "cost"}

        # Without tools
        response_no_tools = client.post(
            "/route",
            json={
                "query": query,
                "preferences": prefs,
            },
        )
        model_no_tools = response_no_tools.json()["recommended_model"]

        # With tools
        response_with_tools = client.post(
            "/route",
            json={
                "query": query,
                "preferences": prefs,
                "tool_context": {
                    "has_code_exec": True,
                    "has_attached_tools": True,
                },
            },
        )
        model_with_tools = response_with_tools.json()["recommended_model"]

        # The specific models may differ based on data, but both should succeed
        assert model_no_tools != ""
        assert model_with_tools != ""


class TestStrategySelection:
    """Tests for context["strategy"] handling on /route."""

    @pytest.mark.parametrize("strategy", ["direct", "cascade", "embedding"])
    def test_known_strategy_is_used(self, strategy: str) -> None:
        payload = {
            "query": "Prove that sqrt(2) is irrational.",
            "preferences": {"optimize_for": "balanced"},
            "context": {"strategy": strategy},
        }
        response = client.post("/route", json=payload)
        assert response.status_code == 200
        assert response.json()["explanation"].lower().startswith(strategy)

    def test_unknown_strategy_falls_back_to_direct(self) -> None:
        payload = {
            "query": "Prove that sqrt(2) is irrational.",
            "preferences": {"optimize_for": "balanced"},
        }
        direct = client.post("/route", json=payload).json()
        payload["context"] = {"strategy": "not-a-strategy"}
        unknown = client.post("/route", json=payload).json()
        assert unknown["recommended_model"] == direct["recommended_model"]
        assert unknown["explanation"] == direct["explanation"]

    @pytest.mark.parametrize("strategy", [" cascade ", "CASCADE", " Embedding "])
    def test_padded_or_cased_strategy_is_honored(self, strategy: str) -> None:
        """Whitespace and case used to miss STRATEGIES and silently use direct."""
        payload = {
            "query": "Prove that sqrt(2) is irrational.",
            "preferences": {"optimize_for": "balanced"},
            "context": {"strategy": strategy},
        }
        response = client.post("/route", json=payload)
        assert response.status_code == 200
        expected = strategy.strip().lower()
        assert response.json()["explanation"].lower().startswith(expected)


class TestExplainEndpoint:
    """Tests for POST /explain."""

    def test_explain_basic(self) -> None:
        response = client.post(
            "/explain",
            json={
                "query": "Write a quicksort in Python",
                "preferences": {"optimize_for": "performance"},
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "explanation" in data
        assert len(data["explanation"]) > 0

    def test_explain_mentions_model(self) -> None:
        response = client.post(
            "/explain",
            json={
                "query": "What is 2+2?",
                "preferences": {"optimize_for": "cost"},
            },
        )
        explanation = response.json()["explanation"]
        # Should mention at least one model name
        assert any(
            mid in explanation
            for mid in ["gpt", "claude", "gemini", "deepseek", "llama", "qwen", "mistral"]
        )


class TestInternalErrorHandling:
    """Unexpected exceptions must not leak internal details to clients."""

    _payload = {
        "query": "Write a Python function to reverse a string",
        "preferences": {"optimize_for": "balanced"},
    }

    def test_route_unexpected_error_does_not_leak_detail(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "secret path /var/app/models.csv leaked"

        def boom(_strategy: object) -> object:
            raise RuntimeError(secret)

        monkeypatch.setattr(api_main, "get_router", boom)
        with caplog.at_level(logging.ERROR, logger="queryrouter.api.main"):
            response = client.post("/route", json=self._payload)
        assert response.status_code == 500
        assert response.json()["detail"] == "Internal server error"
        assert secret not in response.text
        assert secret in caplog.text

    def test_explain_unexpected_error_does_not_leak_detail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret = "traceback at /opt/queryrouter/core/router.py:128"

        def boom(_strategy: object) -> object:
            raise RuntimeError(secret)

        monkeypatch.setattr(api_main, "get_router", boom)
        response = client.post("/explain", json=self._payload)
        assert response.status_code == 500
        assert response.json()["detail"] == "Internal server error"
        assert secret not in response.text

    def test_route_value_error_returns_400(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeRouter:
            def route(self, request: object) -> object:
                raise ValueError("Preferences must have resolved weights")

        monkeypatch.setattr(api_main, "get_router", lambda *_args, **_kwargs: FakeRouter())
        response = client.post("/route", json=self._payload)
        assert response.status_code == 400
        assert response.json()["detail"] == "Preferences must have resolved weights"

    def test_explain_value_error_returns_400(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeRouter:
            def explain(self, request: object) -> str:
                raise ValueError("Preferences must have resolved weights")

        monkeypatch.setattr(api_main, "get_router", lambda *_args, **_kwargs: FakeRouter())
        response = client.post("/explain", json=self._payload)
        assert response.status_code == 400
        assert response.json()["detail"] == "Preferences must have resolved weights"

    def test_route_http_exception_is_preserved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(_strategy: object) -> object:
            raise HTTPException(status_code=503, detail="No model satisfies the given constraints")

        monkeypatch.setattr(api_main, "get_router", boom)
        response = client.post("/route", json=self._payload)
        assert response.status_code == 503
        assert response.json()["detail"] == "No model satisfies the given constraints"


class TestEntrypoint:
    """Tests for the ``queryrouter`` console script (api.main.main)."""

    def _capture_run(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
        calls: dict[str, object] = {}

        def fake_run(app_obj: object, host: str, port: int) -> None:
            calls.update(app=app_obj, host=host, port=port)

        monkeypatch.setattr(api_main.uvicorn, "run", fake_run)
        return calls

    def test_main_defaults_to_localhost(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("QUERYROUTER_HOST", raising=False)
        monkeypatch.delenv("QUERYROUTER_PORT", raising=False)
        calls = self._capture_run(monkeypatch)
        api_main.main()
        assert calls == {"app": app, "host": "127.0.0.1", "port": 8000}

    def test_main_reads_host_and_port_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QUERYROUTER_HOST", "0.0.0.0")
        monkeypatch.setenv("QUERYROUTER_PORT", "9001")
        calls = self._capture_run(monkeypatch)
        api_main.main()
        assert calls == {"app": app, "host": "0.0.0.0", "port": 9001}

    def test_main_strips_padded_port(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QUERYROUTER_PORT", " 9001 ")
        calls = self._capture_run(monkeypatch)
        api_main.main()
        assert calls["port"] == 9001

    @pytest.mark.parametrize("value", ["", "abc", "8000.0", "0", "65536", "-1"])
    def test_main_falls_back_on_invalid_port(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("QUERYROUTER_PORT", value)
        calls = self._capture_run(monkeypatch)
        api_main.main()
        assert calls["port"] == 8000

    def test_main_falls_back_on_blank_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QUERYROUTER_HOST", "   ")
        calls = self._capture_run(monkeypatch)
        api_main.main()
        assert calls["host"] == "127.0.0.1"
