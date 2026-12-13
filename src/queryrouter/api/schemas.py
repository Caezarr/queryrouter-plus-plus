# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""Pydantic v2 request/response schemas for the QueryRouter++ API.

Defines UserPreferences, RoutingRequest, ModelScore, and
RoutingResponse models with full validation.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# -- Preset weight vectors for optimize_for modes --

PRESET_WEIGHTS: dict[str, dict[str, float]] = {
    "performance": {
        "w_performance": 0.7,
        "w_cost": 0.1,
        "w_latency": 0.1,
        "w_ecology": 0.1,
    },
    "cost": {
        "w_performance": 0.1,
        "w_cost": 0.7,
        "w_latency": 0.1,
        "w_ecology": 0.1,
    },
    "cost_performance": {
        "w_performance": 0.4,
        "w_cost": 0.4,
        "w_latency": 0.1,
        "w_ecology": 0.1,
    },
    "ecology": {
        "w_performance": 0.1,
        "w_cost": 0.1,
        "w_latency": 0.1,
        "w_ecology": 0.7,
    },
    "balanced": {
        "w_performance": 0.25,
        "w_cost": 0.25,
        "w_latency": 0.25,
        "w_ecology": 0.25,
    },
}

WEIGHT_KEYS: list[str] = ["w_performance", "w_cost", "w_latency", "w_ecology"]


class UserPreferences(BaseModel):
    """User preferences controlling multi-criteria LLM routing.

    Defines the optimization objective (preset or custom weights), hard
    constraints (budget, latency), and model filtering rules.

    When ``optimize_for`` is set to a preset value (e.g. ``"performance"``),
    the corresponding weight vector is auto-assigned. Use ``"custom"`` and
    provide explicit ``weights`` for fine-grained control.

    Attributes:
        optimize_for: Optimization preset or "custom" for manual weights.
        weights: Weight vector {w_performance, w_cost, w_latency, w_ecology}.
            Auto-populated for presets; required for "custom".
        budget_per_query_usd: Max cost in USD per query (hard filter). None = no limit.
        max_latency_ms: Max latency in ms (hard filter). None = no limit.
        eco_mode: Reserved. Accepted for compatibility; routing ignores it today.
        allowed_models: Whitelist of model_ids. None = all eligible.
        excluded_models: Blacklist of model_ids. None = no exclusions.

    Example:
        >>> prefs = UserPreferences(optimize_for="cost", budget_per_query_usd=0.01)
        >>> prefs.weights
        {'w_performance': 0.1, 'w_cost': 0.7, 'w_latency': 0.1, 'w_ecology': 0.1}
    """

    optimize_for: Literal[
        "performance", "cost", "cost_performance", "ecology", "balanced", "custom"
    ]
    weights: dict[str, float] | None = Field(
        default=None,
        description=(
            "Weight vector {w_performance, w_cost, w_latency, w_ecology}. "
            "Each weight must be in [0, 1] and the sum must equal 1."
        ),
    )
    budget_per_query_usd: float | None = Field(
        default=None,
        gt=0,
        description="Maximum USD cost per query. Models exceeding this are excluded.",
    )

    @field_validator("budget_per_query_usd", mode="before")
    @classmethod
    def budget_must_be_finite(cls, value: object) -> object:
        """Reject Infinity: ``gt=0`` is true for +inf, so it skipped the hard filter."""
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("budget_per_query_usd must be a finite number")
        return value

    max_latency_ms: int | None = Field(
        default=None,
        gt=0,
        description="Maximum acceptable inference latency in milliseconds.",
    )
    eco_mode: bool = Field(
        default=False,
        description="Reserved: accepted but ignored by routing. Use optimize_for=ecology.",
    )
    allowed_models: list[str] | None = Field(
        default=None,
        description="If set, only these model_ids are considered.",
    )
    excluded_models: list[str] | None = Field(
        default=None,
        description="Model_ids to exclude from routing.",
    )

    @model_validator(mode="after")
    def resolve_weights(self) -> UserPreferences:
        """Resolve weights from preset or validate custom weights.

        For preset modes, auto-assigns the corresponding weight vector.
        For custom mode, validates that weights are provided, contain exactly
        the four axis keys, are finite values in [0, 1], and sum to 1.0.

        Returns:
            The validated UserPreferences instance.

        Raises:
            ValueError: If custom weights are missing, have wrong or unknown
                keys, are non-finite or outside [0, 1], or don't sum to 1.
        """
        if self.optimize_for == "custom":
            if self.weights is None:
                raise ValueError("weights are required when optimize_for='custom'")
            missing = set(WEIGHT_KEYS) - set(self.weights.keys())
            if missing:
                raise ValueError(f"Missing weight keys: {sorted(missing)}")
            unknown = set(self.weights.keys()) - set(WEIGHT_KEYS)
            if unknown:
                raise ValueError(f"Unknown weight keys: {sorted(unknown)} (expected {WEIGHT_KEYS})")
            for key in WEIGHT_KEYS:
                value = self.weights[key]
                # NaN slips through the sum check (abs(nan - 1) > eps is False) and
                # negative weights can still sum to 1, so check each axis on its own.
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError(f"{key} must be a finite number in [0, 1], got {value!r}")
            weight_sum = sum(self.weights[k] for k in WEIGHT_KEYS)
            if abs(weight_sum - 1.0) > 1e-6:
                raise ValueError(f"Weights must sum to 1.0, got {weight_sum:.6f}")
        else:
            self.weights = PRESET_WEIGHTS[self.optimize_for].copy()
        return self

    def get_weight(self, axis: str) -> float:
        """Get the weight for a specific optimization axis.

        Args:
            axis: One of "performance", "cost", "latency", "ecology".

        Returns:
            The weight value for that axis.

        Raises:
            KeyError: If the axis is not recognized.
        """
        key = f"w_{axis}"
        if self.weights is None or key not in self.weights:
            raise KeyError(f"Unknown weight axis: {axis}")
        return self.weights[key]


class ToolContext(BaseModel):
    """Active tool surfaces for the current request.

    When tools are active, the router shifts weight toward performance
    because tool-augmented queries typically require stronger models.

    Attributes:
        has_web_search: Web search tool is available.
        has_file_search: File/document search is available.
        has_code_exec: Code interpreter / sandbox is available.
        has_artifacts: Artifact generation mode is active.
        has_attached_tools: One or more plugins/tools attached to the conversation.
        has_mcp: An MCP server is connected.
        has_agent: Request targets a persisted agent.
    """

    has_web_search: bool = False
    has_file_search: bool = False
    has_code_exec: bool = False
    has_artifacts: bool = False
    has_attached_tools: bool = False
    has_mcp: bool = False
    has_agent: bool = False


class RoutingRequest(BaseModel):
    """Request body for the /route endpoint.

    Attributes:
        query: The user's raw query string to route.
        preferences: User preferences controlling model selection.
        tool_context: Optional active tool surfaces. When present, routing
            shifts toward higher-performance models.
        context: Optional metadata (e.g. conversation_id, domain hints).
    """

    query: str = Field(
        ...,
        min_length=1,
        description="The query to route to the optimal LLM.",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        """min_length=1 still accepts whitespace-only strings, which have no content to route."""
        if not value.strip():
            raise ValueError("query must not be blank")
        return value

    preferences: UserPreferences = Field(
        ...,
        description="User preferences for routing optimization.",
    )
    tool_context: ToolContext | None = Field(
        default=None,
        description="Active tool surfaces. Triggers a performance weight boost when set.",
    )
    context: dict[str, str] | None = Field(
        default=None,
        description="Optional context metadata (conversation_id, domain, etc.).",
    )


class ModelScore(BaseModel):
    """Score breakdown for a single model in a routing decision.

    Attributes:
        model_id: Unique model identifier.
        score: Overall composite score S(q, m, w) in [0, 1].
        breakdown: Per-axis scores {performance, cost, latency, ecology}.
    """

    model_id: str = Field(..., description="Unique model identifier.")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Composite score in [0, 1].",
    )
    breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Per-axis score breakdown.",
    )


class RoutingResponse(BaseModel):
    """Response body for the /route endpoint.

    Attributes:
        recommended_model: The model_id selected by the router.
        scores: Scored list of all eligible models, sorted descending.
        explanation: Human-readable explanation of the routing decision.
        estimated_cost_usd: Estimated cost in USD for this query on the selected model.
        estimated_latency_ms: Estimated latency in ms for the selected model.
    """

    recommended_model: str = Field(
        ...,
        description="The model_id of the recommended LLM.",
    )
    scores: list[ModelScore] = Field(
        default_factory=list,
        description="All evaluated models with scores, sorted by score descending.",
    )
    explanation: str = Field(
        default="",
        description="Human-readable explanation of the routing decision.",
    )
    estimated_cost_usd: float = Field(
        default=0.0,
        ge=0.0,
        description="Estimated cost in USD for this query.",
    )
    estimated_latency_ms: int = Field(
        default=0,
        ge=0,
        description="Estimated inference latency in milliseconds.",
    )
