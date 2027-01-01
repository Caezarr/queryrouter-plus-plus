# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""Preset configuration loader for QueryRouter++.

Loads presets from YAML config and provides preset resolution for LibreChat integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from queryrouter._paths import DEFAULT_PRESETS_PATH
from queryrouter.api.schemas import WEIGHT_KEYS


@dataclass
class PresetConfig:
    """Configuration for a single preset/mode.

    Attributes:
        name: Display name for the preset.
        description: Human-readable description.
        icon: Emoji/icon for display.
        allowed_models: List of model IDs allowed, or None for all.
        weights: Weight vector (w_performance, w_cost, w_latency, w_ecology).
        strategy: Routing strategy.
        cascade_threshold: Threshold for cascade strategy.
    """

    name: str
    description: str
    icon: str = ""
    allowed_models: list[str] | None = None
    weights: dict[str, float] = field(default_factory=dict)
    strategy: Literal["direct", "cascade", "embedding"] = "direct"
    cascade_threshold: float = 0.6

    def __post_init__(self) -> None:
        """Set default weights if not provided."""
        if not self.weights:
            self.weights = {
                "w_performance": 0.25,
                "w_cost": 0.25,
                "w_latency": 0.25,
                "w_ecology": 0.25,
            }


class PresetManager:
    """Manages preset configurations from YAML file.

    Loads presets from config/presets.yaml and provides lookup by preset ID.
    Maps LibreChat mode names to preset configurations.

    Attributes:
        presets: Mapping of preset_id to PresetConfig.
        config_path: Path to the presets YAML file.
    """

    # Mapping from LibreChat model names to preset IDs
    MODE_TO_PRESET: dict[str, str] = {
        "mode-ecologique": "eco",
        "mode-eco": "eco",
        "eco": "eco",
        # Documented ChatCompletionRequest.routing_preference values.
        "ecology": "eco",
        "mode-performance": "performance",
        "performance": "performance",
        "perf": "performance",
        "mode-economique": "economique",
        "economique": "economique",
        "cheap": "economique",
        "cost": "economique",
        "cost_performance": "economique",
        "cost-performance": "economique",
        "mode-equilibre": "equilibre",
        "equilibre": "equilibre",
        "balanced": "equilibre",
        "default": "equilibre",
    }

    def __init__(self, config_path: Path | None = None) -> None:
        """Initialize the preset manager.

        Args:
            config_path: Path to presets.yaml. If None, uses default location.
        """
        if config_path is None:
            config_path = DEFAULT_PRESETS_PATH

        self.config_path = config_path
        self.presets: dict[str, PresetConfig] = {}
        self._load_presets()

    def _load_presets(self) -> None:
        """Load presets from YAML file."""
        if not self.config_path.exists():
            # Use default presets if file doesn't exist
            self._load_defaults()
            return

        try:
            with open(self.config_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)

            if not isinstance(data, dict):
                self._load_defaults()
                return

            presets_data = data.get("presets", {})
            if not isinstance(presets_data, dict):
                self._load_defaults()
                return

            loaded: dict[str, PresetConfig] = {}
            for preset_id, config in presets_data.items():
                if not isinstance(config, dict):
                    # Skip a single malformed entry instead of discarding the file.
                    continue
                key = str(preset_id)
                loaded[key] = PresetConfig(
                    name=_validated_text(config.get("name"), default=key),
                    description=_validated_text(config.get("description")),
                    icon=_validated_text(config.get("icon")),
                    allowed_models=_validated_allowed_models(config.get("allowed_models")),
                    weights=_validated_weights(config.get("weights", {})),
                    strategy=_validated_strategy(config.get("strategy", "direct")),
                    cascade_threshold=_validated_threshold(config.get("cascade_threshold", 0.6)),
                )
            if not loaded:
                self._load_defaults()
                return
            self.presets = loaded
        except Exception as e:
            # Fallback to defaults on error
            print(f"Warning: Failed to load presets from {self.config_path}: {e}")
            self._load_defaults()

    def _load_defaults(self) -> None:
        """Load default presets if YAML file is missing or invalid."""
        self.presets = {
            "eco": PresetConfig(
                name="Mode Écologique",
                description="Privilégie l'empreinte carbone",
                icon="🌱",
                allowed_models=None,
                weights={
                    "w_performance": 0.15,
                    "w_cost": 0.10,
                    "w_latency": 0.10,
                    "w_ecology": 0.65,
                },
                strategy="direct",
            ),
            "performance": PresetConfig(
                name="Mode Performance",
                description="La meilleure qualité possible",
                icon="⚡",
                allowed_models=None,
                weights={
                    "w_performance": 0.85,
                    "w_cost": 0.05,
                    "w_latency": 0.05,
                    "w_ecology": 0.05,
                },
                strategy="direct",
            ),
            "economique": PresetConfig(
                name="Mode Économique",
                description="Le moins cher possible",
                icon="💰",
                allowed_models=None,
                weights={
                    "w_performance": 0.10,
                    "w_cost": 0.80,
                    "w_latency": 0.05,
                    "w_ecology": 0.05,
                },
                strategy="cascade",
                cascade_threshold=0.6,
            ),
            "equilibre": PresetConfig(
                name="Mode Équilibré",
                description="Bon rapport qualité/prix",
                icon="⚖️",
                allowed_models=None,
                weights={
                    "w_performance": 0.30,
                    "w_cost": 0.40,
                    "w_latency": 0.15,
                    "w_ecology": 0.15,
                },
                strategy="direct",
            ),
        }

    def get_preset(self, preset_id: str) -> PresetConfig | None:
        """Get a preset by its ID.

        Args:
            preset_id: The preset identifier (e.g., "eco", "performance").

        Returns:
            PresetConfig or None if not found.
        """
        return self.presets.get(preset_id)

    def resolve_mode(self, mode_name: str) -> PresetConfig:
        """Resolve a LibreChat mode name to a preset config.

        Args:
            mode_name: The mode/model name from LibreChat (e.g., "mode-ecologique").

        Returns:
            PresetConfig for the resolved preset, or default (equilibre) if unknown.
        """
        mode_lower = mode_name.strip().lower()
        preset_id = self.MODE_TO_PRESET.get(mode_lower, "equilibre")
        if not self.presets:
            self._load_defaults()
        fallback = self.presets.get("equilibre") or next(iter(self.presets.values()))
        return self.presets.get(preset_id, fallback)

    def list_presets(self) -> list[dict[str, Any]]:
        """List all available presets with their metadata.

        Returns:
            List of preset metadata dicts.
        """
        return [
            {
                "id": preset_id,
                "name": config.name,
                "description": config.description,
                "icon": config.icon,
                "strategy": config.strategy,
                "models_count": len(config.allowed_models) if config.allowed_models else None,
            }
            for preset_id, config in self.presets.items()
        ]


_VALID_STRATEGIES: frozenset[str] = frozenset({"direct", "cascade", "embedding"})
_DEFAULT_WEIGHTS: dict[str, float] = {
    "w_performance": 0.25,
    "w_cost": 0.25,
    "w_latency": 0.25,
    "w_ecology": 0.25,
}
_DEFAULT_CASCADE_THRESHOLD = 0.6


def _validated_text(raw: object, *, default: str = "") -> str:
    """Coerce YAML metadata to a string so ``name.lower()`` cannot 500 the proxy.

    ``name: null`` (or a list/bool) used to be stored as-is. ``PresetConfig`` is
    a dataclass, so the annotation is not enforced, and
    ``preset.name.lower()`` in ``/v1/chat/completions`` raised AttributeError.
    """
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, str | int | float):
        return default
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped if stripped else default
    return str(raw)


def _validated_strategy(raw: object) -> Literal["direct", "cascade", "embedding"]:
    """Unknown YAML strategies used to be stored as-is and silently routed as direct."""
    if isinstance(raw, str) and raw in _VALID_STRATEGIES:
        return raw  # type: ignore[return-value]
    return "direct"


def _validated_weights(raw: object) -> dict[str, float]:
    """Return a simplex weight vector, or defaults if the YAML block is unusable.

    Invalid weights previously reached ``UserPreferences(optimize_for="custom")``
    in the OpenAI proxy and 500'd every chat completion using that preset.
    """
    if not isinstance(raw, dict):
        return _DEFAULT_WEIGHTS.copy()
    try:
        weights = {key: float(raw[key]) for key in WEIGHT_KEYS}
    except (KeyError, TypeError, ValueError):
        return _DEFAULT_WEIGHTS.copy()
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in weights.values()):
        return _DEFAULT_WEIGHTS.copy()
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        return _DEFAULT_WEIGHTS.copy()
    return weights


def _validated_threshold(raw: object) -> float:
    """Coerce cascade_threshold to a finite number in [0.0, 1.0].

    Strings used to TypeError in route(). Values above 1.0 used to load as-is
    and then crash ``QueryRouter.__init__``, which requires the unit interval.
    """
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return _DEFAULT_CASCADE_THRESHOLD
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return _DEFAULT_CASCADE_THRESHOLD
    return value


def _validated_allowed_models(raw: object) -> list[str] | None:
    """Return a list of model ids, or None (no whitelist) if the YAML value is unusable.

    A scalar string such as ``allowed_models: gpt-4-1`` used to be stored as-is.
    ``UserPreferences`` then either 500'd (Pydantic v2 rejects str for list[str])
    or split the id into characters. Non-iterable values TypeError'd ``set()``.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        return [stripped] if stripped else None
    if isinstance(raw, list):
        ids = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
        if ids:
            return ids
        # Explicit empty list means "allow nothing"; a list of non-strings is junk.
        return [] if not raw else None
    return None


# Global preset manager instance
_preset_manager: PresetManager | None = None


def get_preset_manager() -> PresetManager:
    """Get or create the global preset manager instance."""
    global _preset_manager
    if _preset_manager is None:
        _preset_manager = PresetManager()
    return _preset_manager


def resolve_mode(mode_name: str) -> PresetConfig:
    """Convenience function to resolve a mode name to preset config."""
    return get_preset_manager().resolve_mode(mode_name)


def get_preset(preset_id: str) -> PresetConfig | None:
    """Convenience function to get a preset by ID."""
    return get_preset_manager().get_preset(preset_id)


def list_presets() -> list[dict[str, Any]]:
    """Convenience function to list all presets."""
    return get_preset_manager().list_presets()
