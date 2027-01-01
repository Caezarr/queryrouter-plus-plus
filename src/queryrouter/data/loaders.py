# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""CSV loaders for the model matrices.

Reads the benchmark, cost and ecological CSV matrices from ``data_models/`` and
merges them into one ``ModelProfile`` per model.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelProfile:
    """Unified profile for a single LLM, combining benchmark, cost, and eco data.

    Represents psi(m) in the formal framework -- the complete characterization
    of a model's capabilities, pricing, and environmental footprint.

    Attributes:
        model_id: Unique identifier (e.g. "gpt-4o", "claude-3-5-sonnet").
        name: Human-readable model name with version info.
        provider: Organization providing the model (e.g. "OpenAI", "Anthropic").
        benchmarks: Mapping of benchmark name to score in [0, 1].
        cost_input_per_1m: Price in USD per 1M input tokens.
        cost_output_per_1m: Price in USD per 1M output tokens.
        context_window_k: Maximum context window in thousands of tokens.
        latency_ms: Average inference latency in milliseconds (None if unknown).
        params_billions: Number of parameters in billions (None if undisclosed).
        training_co2_tons: Estimated training CO2 emissions in metric tons (None if unknown).
        inference_co2_per_1m_grams: CO2 grams per 1M tokens at inference (None if unknown).
        hardware_type: Training/inference hardware (e.g. "NVIDIA H100").
        eco_confidence: Confidence level for ecological data ("HIGH", "MEDIUM", "LOW").
        chatbot_arena_elo: Chatbot Arena Elo rating (None if not available).
    """

    model_id: str
    name: str
    provider: str
    benchmarks: dict[str, float] = field(default_factory=dict)
    cost_input_per_1m: float = 0.0
    cost_output_per_1m: float = 0.0
    context_window_k: int = 0
    latency_ms: int | None = None
    params_billions: float | None = None
    training_co2_tons: float | None = None
    inference_co2_per_1m_grams: float | None = None
    hardware_type: str = ""
    eco_confidence: str = "LOW"
    chatbot_arena_elo: int | None = None


def _cell(row: dict[str, str | None], key: str, default: str = "") -> str:
    """Return a CSV cell as a string, treating missing/None values as ``default``.

    ``csv.DictReader`` sets omitted fields on a short row to ``None``. Calling
    ``.strip()`` or ``_parse_float`` on that ``None`` used to crash the registry
    load and prevent the API from starting.
    """
    value = row.get(key, default)
    return default if value is None else value


def _parse_float(value: str | None) -> float | None:
    """Parse a CSV cell as float, returning None for empty, N/A or non-finite values.

    ``inf`` / ``-inf`` / ``1e999`` are rejected like ``nan``: a single infinite
    value would turn every min-max normalized score into NaN.

    Args:
        value: Raw string from CSV cell, or ``None`` from a ragged DictReader row.

    Returns:
        Parsed float or None if the value is empty or non-numeric.
    """
    if value is None:
        return None
    value = value.strip()
    if not value or value.upper() == "N/A":
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except ValueError:
        return None


def _parse_int(value: str | None) -> int | None:
    """Parse a CSV cell as integer, returning None for empty or N/A values.

    Args:
        value: Raw string from CSV cell.

    Returns:
        Parsed int or None if the value is empty or non-numeric.
    """
    f = _parse_float(value)
    return int(f) if f is not None else None


class ModelRegistry:
    """Load and merge benchmark, cost, and ecological CSVs into ModelProfile objects.

    The registry reads three CSV files produced by the data-collector agent and
    merges them on ``model_id`` into a unified collection of :class:`ModelProfile`
    instances.

    Attributes:
        models: Mapping of model_id to its ModelProfile.

    Example:
        >>> registry = ModelRegistry(data_dir=Path("workspace/data"))
        >>> profile = registry.get("gpt-4o")
        >>> profile.cost_input_per_1m
        2.5
    """

    BENCHMARK_COLUMNS: list[str] = [
        "mmlu_score",
        "humaneval_score",
        "gsm8k_score",
        "math_score",
        "gpqa_diamond_score",
    ]

    def __init__(self, data_dir: Path) -> None:
        """Initialize the registry by loading and merging all data files.

        Args:
            data_dir: Path to the directory containing the CSV data files.

        Raises:
            FileNotFoundError: If any required CSV file is missing.
        """
        self.data_dir = data_dir
        self.models: dict[str, ModelProfile] = {}
        self._load_benchmarks()
        self._load_costs()
        self._load_eco()

    def _read_csv(self, filename: str) -> list[dict[str, str | None]]:
        """Read a CSV file, skipping comment lines starting with '#'.

        Args:
            filename: Name of the CSV file within data_dir.

        Returns:
            List of row dictionaries keyed by column header.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Required data file not found: {filepath}")

        rows: list[dict[str, str | None]] = []
        with open(filepath, encoding="utf-8") as f:
            # Skip comment lines at the top
            lines = [line for line in f if not line.startswith("#")]
        reader = csv.DictReader(lines)
        for row in reader:
            rows.append(row)
        return rows

    def _load_benchmarks(self) -> None:
        """Load models_benchmark_matrix.csv and populate model profiles."""
        rows = self._read_csv("models_benchmark_matrix.csv")
        for row in rows:
            model_id = _cell(row, "model_id").strip()
            if not model_id:
                continue
            benchmarks: dict[str, float] = {}
            for col in self.BENCHMARK_COLUMNS:
                val = _parse_float(_cell(row, col))
                if val is not None:
                    benchmarks[col.replace("_score", "")] = val

            elo = _parse_int(_cell(row, "chatbot_arena_elo"))

            self.models[model_id] = ModelProfile(
                model_id=model_id,
                name=_cell(row, "model_name").strip(),
                provider=_cell(row, "provider").strip(),
                benchmarks=benchmarks,
                chatbot_arena_elo=elo,
            )

    def _load_costs(self) -> None:
        """Load models_cost_matrix.csv and merge cost data into existing profiles."""
        rows = self._read_csv("models_cost_matrix.csv")
        for row in rows:
            model_id = _cell(row, "model_id").strip()
            if not model_id:
                continue
            profile = self.models.get(model_id)
            if profile is None:
                continue
            profile.cost_input_per_1m = (
                _parse_float(_cell(row, "input_price_per_1m_tokens_usd")) or 0.0
            )
            profile.cost_output_per_1m = (
                _parse_float(_cell(row, "output_price_per_1m_tokens_usd")) or 0.0
            )
            profile.context_window_k = _parse_int(_cell(row, "context_window_k")) or 0
            profile.latency_ms = _parse_int(_cell(row, "avg_latency_ms"))

    def _load_eco(self) -> None:
        """Load models_eco_matrix.csv and merge ecological data into existing profiles."""
        rows = self._read_csv("models_eco_matrix.csv")
        for row in rows:
            model_id = _cell(row, "model_id").strip()
            if not model_id:
                continue
            profile = self.models.get(model_id)
            if profile is None:
                continue
            profile.params_billions = _parse_float(_cell(row, "estimated_params_billions"))
            profile.training_co2_tons = _parse_float(_cell(row, "training_co2_tons"))
            profile.inference_co2_per_1m_grams = _parse_float(
                _cell(row, "inference_co2_per_1m_tokens_grams")
            )
            profile.hardware_type = _cell(row, "hardware_type").strip()
            profile.eco_confidence = _cell(row, "confidence_level", "LOW").strip()

    def get(self, model_id: str) -> ModelProfile:
        """Retrieve a model profile by its identifier.

        Args:
            model_id: The unique model identifier.

        Returns:
            The corresponding ModelProfile.

        Raises:
            KeyError: If the model_id is not in the registry.
        """
        if model_id not in self.models:
            raise KeyError(f"Model '{model_id}' not found in registry")
        return self.models[model_id]

    def list_model_ids(self) -> list[str]:
        """Return all registered model identifiers.

        Returns:
            Sorted list of model_id strings.
        """
        return sorted(self.models.keys())

    def list_providers(self) -> list[str]:
        """Return distinct provider names.

        Returns:
            Sorted list of unique provider strings.
        """
        return sorted({p.provider for p in self.models.values()})
