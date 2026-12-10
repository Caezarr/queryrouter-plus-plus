# MIT License
# Copyright (c) 2026 QueryRouter++ Team

"""Non-regression tests: preset model ids must match the data matrices."""

from __future__ import annotations

from pathlib import Path

from queryrouter.api.presets import PresetManager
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
