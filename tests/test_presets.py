# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""Non-regression tests: preset model ids must match the data matrices."""

from __future__ import annotations

from pathlib import Path

from queryrouter.api.presets import PresetManager
from queryrouter.api.schemas import RoutingRequest, UserPreferences
from queryrouter.core.router import QueryRouter
from queryrouter.data.loaders import ModelRegistry

_ROOT = Path(__file__).resolve().parent.parent
_PRESETS_PATH = _ROOT / "config" / "presets.yaml"
_DATA_DIR = _ROOT / "data_models"


def test_presets_yaml_is_loaded() -> None:
    """The real presets.yaml parses (no silent fallback to defaults)."""
    manager = PresetManager(config_path=_PRESETS_PATH)
    # The built-in fallback presets have no allowed_models: a list proves the file was read.
    assert manager.presets["eco"].allowed_models is not None


def test_documented_preference_names_map_to_librechat_presets() -> None:
    """OpenAI proxy field names (ecology, cost_performance) must not fall back to équilibré."""
    manager = PresetManager(config_path=_PRESETS_PATH)
    eco = manager.resolve_mode("ecology")
    cost_perf = manager.resolve_mode("cost_performance")
    assert eco.weights["w_ecology"] == manager.resolve_mode("eco").weights["w_ecology"]
    assert cost_perf.weights["w_cost"] == manager.resolve_mode("economique").weights["w_cost"]
    assert eco.weights["w_ecology"] > manager.resolve_mode("balanced").weights["w_ecology"]
    assert cost_perf.weights["w_cost"] > manager.resolve_mode("balanced").weights["w_cost"]


def test_padded_mode_names_resolve_like_canonical_aliases() -> None:
    manager = PresetManager(config_path=_PRESETS_PATH)
    assert manager.resolve_mode(" ecology ").weights == manager.resolve_mode("ecology").weights
    assert manager.resolve_mode(" cost ").weights == manager.resolve_mode("cost").weights


def test_preset_allowed_models_exist_in_matrices() -> None:
    """Unknown ids in allowed_models are silently dropped by the router."""
    known = set(ModelRegistry(data_dir=_DATA_DIR).models)
    manager = PresetManager(config_path=_PRESETS_PATH)
    unknown = {
        preset_id: sorted(set(preset.allowed_models) - known)
        for preset_id, preset in manager.presets.items()
        if preset.allowed_models is not None and set(preset.allowed_models) - known
    }
    assert not unknown, f"allowed_models ids missing from data_models/: {unknown}"


def _write_presets(path: Path, body: str) -> PresetManager:
    path.write_text(body, encoding="utf-8")
    return PresetManager(config_path=path)


def test_empty_presets_file_falls_back_to_defaults(tmp_path: Path) -> None:
    """A valid YAML with no presets used to IndexError in resolve_mode."""
    manager = _write_presets(tmp_path / "presets.yaml", "presets: {}\n")
    preset = manager.resolve_mode("balanced")
    assert preset.weights["w_performance"] > 0
    assert "equilibre" in manager.presets


def test_missing_presets_key_falls_back_to_defaults(tmp_path: Path) -> None:
    manager = _write_presets(tmp_path / "presets.yaml", "other: 1\n")
    assert manager.resolve_mode("eco").weights["w_ecology"] > 0.5


def test_invalid_strategy_falls_back_to_direct(tmp_path: Path) -> None:
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco:
    name: Eco
    strategy: not-a-strategy
    weights:
      w_performance: 0.15
      w_cost: 0.10
      w_latency: 0.10
      w_ecology: 0.65
""",
    )
    assert manager.presets["eco"].strategy == "direct"


def test_invalid_weights_are_replaced_with_simplex_defaults(tmp_path: Path) -> None:
    """Malformed weights used to 500 /v1/chat/completions when building UserPreferences."""
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco:
    name: Eco
    weights:
      w_performance: 2
      w_cost: -1
      w_latency: 0
      w_ecology: 0
""",
    )
    weights = manager.presets["eco"].weights
    prefs = UserPreferences(optimize_for="custom", weights=weights)
    assert prefs.weights is not None
    assert abs(sum(prefs.weights.values()) - 1.0) < 1e-6


def test_non_dict_preset_entry_is_skipped(tmp_path: Path) -> None:
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco: "oops"
  equilibre:
    name: Balanced
    weights:
      w_performance: 0.30
      w_cost: 0.40
      w_latency: 0.15
      w_ecology: 0.15
""",
    )
    assert "eco" not in manager.presets
    assert manager.presets["equilibre"].name == "Balanced"


def test_scalar_allowed_models_is_coerced_to_a_one_id_list(tmp_path: Path) -> None:
    """A YAML string used to 500 UserPreferences or split the id into characters."""
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco:
    name: Eco
    allowed_models: gpt-4-1
    weights:
      w_performance: 0.15
      w_cost: 0.10
      w_latency: 0.10
      w_ecology: 0.65
""",
    )
    allowed = manager.presets["eco"].allowed_models
    assert allowed == ["gpt-4-1"]
    prefs = UserPreferences(
        optimize_for="custom",
        weights=manager.presets["eco"].weights,
        allowed_models=allowed,
    )
    assert prefs.allowed_models == ["gpt-4-1"]


def test_non_list_allowed_models_are_ignored(tmp_path: Path) -> None:
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco:
    name: Eco
    allowed_models: 123
    weights:
      w_performance: 0.15
      w_cost: 0.10
      w_latency: 0.10
      w_ecology: 0.65
""",
    )
    assert manager.presets["eco"].allowed_models is None


def test_mixed_allowed_models_keep_only_non_empty_strings(tmp_path: Path) -> None:
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco:
    name: Eco
    allowed_models:
      - gpt-4-1
      - 42
      - ""
      - "  deepseek-v3  "
    weights:
      w_performance: 0.15
      w_cost: 0.10
      w_latency: 0.10
      w_ecology: 0.65
""",
    )
    assert manager.presets["eco"].allowed_models == ["gpt-4-1", "deepseek-v3"]


def test_invalid_cascade_threshold_does_not_crash_routing(tmp_path: Path) -> None:
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  economique:
    name: Cheap
    strategy: cascade
    cascade_threshold: not-a-number
    weights:
      w_performance: 0.10
      w_cost: 0.80
      w_latency: 0.05
      w_ecology: 0.05
""",
    )
    threshold = manager.presets["economique"].cascade_threshold
    assert isinstance(threshold, float)
    router = QueryRouter(strategy="cascade", data_dir=_DATA_DIR, cascade_threshold=threshold)
    response = router.route(
        RoutingRequest(query="Hello there", preferences=UserPreferences(optimize_for="cost"))
    )
    assert response.recommended_model != ""


def test_null_preset_name_falls_back_to_id(tmp_path: Path) -> None:
    """``name: null`` used to AttributeError on ``preset.name.lower()`` in the proxy."""
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco:
    name: null
    description: null
    icon: [1, 2]
    weights:
      w_performance: 0.15
      w_cost: 0.10
      w_latency: 0.10
      w_ecology: 0.65
""",
    )
    preset = manager.presets["eco"]
    assert preset.name == "eco"
    assert preset.description == ""
    assert preset.icon == ""
    assert preset.name.lower().replace(" ", "_") == "eco"


def test_non_string_preset_name_is_stringified(tmp_path: Path) -> None:
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  eco:
    name: 42
    description: true
    icon: 0
    weights:
      w_performance: 0.15
      w_cost: 0.10
      w_latency: 0.10
      w_ecology: 0.65
""",
    )
    preset = manager.presets["eco"]
    assert preset.name == "42"
    assert isinstance(preset.name, str)
    assert preset.description == ""
    assert preset.icon == "0"
    assert preset.name.lower() == "42"


def test_cascade_threshold_above_one_is_sanitized(tmp_path: Path) -> None:
    """Values > 1 used to load as-is, then QueryRouter.__init__ raised ValueError."""
    manager = _write_presets(
        tmp_path / "presets.yaml",
        """
presets:
  economique:
    name: Cheap
    strategy: cascade
    cascade_threshold: 1.5
    weights:
      w_performance: 0.10
      w_cost: 0.80
      w_latency: 0.05
      w_ecology: 0.05
""",
    )
    threshold = manager.presets["economique"].cascade_threshold
    assert 0.0 <= threshold <= 1.0
    router = QueryRouter(strategy="cascade", data_dir=_DATA_DIR, cascade_threshold=threshold)
    response = router.route(
        RoutingRequest(query="Hello there", preferences=UserPreferences(optimize_for="cost"))
    )
    assert response.recommended_model != ""
