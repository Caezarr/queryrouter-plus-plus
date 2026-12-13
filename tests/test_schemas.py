# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""Validation tests for UserPreferences custom weights."""

import math

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from queryrouter.api.main import app
from queryrouter.api.schemas import WEIGHT_KEYS, RoutingRequest, UserPreferences

client = TestClient(app)


def _weights(**overrides: float) -> dict[str, float]:
    weights = {"w_performance": 0.25, "w_cost": 0.25, "w_latency": 0.25, "w_ecology": 0.25}
    weights.update(overrides)
    return weights


class TestCustomWeights:
    """UserPreferences(optimize_for="custom") weight validation."""

    def test_valid_custom_weights(self) -> None:
        prefs = UserPreferences(optimize_for="custom", weights=_weights())
        assert prefs.weights is not None
        assert set(prefs.weights) == set(WEIGHT_KEYS)

    def test_single_axis_weight_of_one_is_valid(self) -> None:
        weights = _weights(w_performance=1.0, w_cost=0.0, w_latency=0.0, w_ecology=0.0)
        prefs = UserPreferences(optimize_for="custom", weights=weights)
        assert prefs.weights == weights

    def test_missing_weights_rejected(self) -> None:
        with pytest.raises(ValidationError, match="weights are required"):
            UserPreferences(optimize_for="custom")

    def test_missing_key_rejected(self) -> None:
        weights = _weights()
        del weights["w_ecology"]
        with pytest.raises(ValidationError, match="Missing weight keys"):
            UserPreferences(optimize_for="custom", weights=weights)

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Unknown weight keys"):
            UserPreferences(optimize_for="custom", weights=_weights(w_speed=0.0))

    def test_negative_weight_rejected_even_if_sum_is_one(self) -> None:
        weights = _weights(w_performance=1.0, w_cost=-0.5, w_latency=0.5, w_ecology=0.0)
        with pytest.raises(ValidationError, match="w_cost must be a finite number"):
            UserPreferences(optimize_for="custom", weights=weights)

    def test_weight_above_one_rejected(self) -> None:
        weights = _weights(w_performance=2.0, w_cost=-1.0, w_latency=0.0, w_ecology=0.0)
        with pytest.raises(ValidationError, match="w_performance must be a finite number"):
            UserPreferences(optimize_for="custom", weights=weights)

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_non_finite_weight_rejected(self, value: float) -> None:
        weights = _weights(w_performance=value, w_cost=0.0, w_latency=0.0, w_ecology=0.0)
        with pytest.raises(ValidationError, match="must be a finite number"):
            UserPreferences(optimize_for="custom", weights=weights)

    def test_sum_not_one_rejected(self) -> None:
        with pytest.raises(ValidationError, match="must sum to 1.0"):
            UserPreferences(optimize_for="custom", weights=_weights(w_ecology=0.5))

    def test_preset_ignores_supplied_weights(self) -> None:
        prefs = UserPreferences(optimize_for="cost", weights=_weights(w_speed=9.0))
        assert prefs.weights is not None
        assert prefs.weights["w_cost"] == 0.7
        assert "w_speed" not in prefs.weights


class TestQueryAndBudgetValidation:
    """Blank queries and non-finite budgets are client errors, not silent routes."""

    def test_whitespace_only_query_rejected(self) -> None:
        with pytest.raises(ValidationError, match="blank"):
            RoutingRequest(query="   ", preferences=UserPreferences(optimize_for="balanced"))

    def test_padded_query_is_kept(self) -> None:
        request = RoutingRequest(
            query="  Hello  ",
            preferences=UserPreferences(optimize_for="balanced"),
        )
        assert request.query == "  Hello  "

    @pytest.mark.parametrize("value", [math.inf, -math.inf])
    def test_non_finite_budget_rejected(self, value: float) -> None:
        with pytest.raises(ValidationError, match="finite"):
            UserPreferences(optimize_for="balanced", budget_per_query_usd=value)


class TestRouteRejectsBadWeights:
    """Bad custom weights are a 422 client error, not a 500 from score validation."""

    @pytest.mark.parametrize(
        "weights_json",
        [
            '{"w_performance": NaN, "w_cost": 0, "w_latency": 0, "w_ecology": 0}',
            '{"w_performance": 1e999, "w_cost": 0, "w_latency": 0, "w_ecology": 0}',
            '{"w_performance": 2, "w_cost": -1, "w_latency": 0, "w_ecology": 0}',
            '{"w_performance": 1, "w_cost": 0, "w_latency": 0, "w_ecology": 0, "w_x": 0}',
        ],
    )
    def test_route_returns_422(self, weights_json: str) -> None:
        body = (
            '{"query": "Write a Python function to sort a list", '
            '"preferences": {"optimize_for": "custom", "weights": ' + weights_json + "}}"
        )
        response = client.post("/route", content=body, headers={"content-type": "application/json"})
        assert response.status_code == 422

    def test_infinite_budget_returns_422(self) -> None:
        body = (
            '{"query": "Hello", "preferences": '
            '{"optimize_for": "balanced", "budget_per_query_usd": Infinity}}'
        )
        response = client.post("/route", content=body, headers={"content-type": "application/json"})
        assert response.status_code == 422

    def test_route_accepts_valid_custom_weights(self) -> None:
        response = client.post(
            "/route",
            json={
                "query": "Write a Python function to sort a list",
                "preferences": {
                    "optimize_for": "custom",
                    "weights": _weights(
                        w_performance=0.7, w_cost=0.1, w_latency=0.1, w_ecology=0.1
                    ),
                },
            },
        )
        assert response.status_code == 200
        assert all(0.0 <= s["score"] <= 1.0 for s in response.json()["scores"])
