# Changelog

All notable changes to QueryRouter++ are documented here.

## [Unreleased]

### Changed
- **Package layout**: code moved from symlinked top-level `api/`, `core/`, `data/`, `training/` into `src/queryrouter/`; `queryrouter.training` is now `queryrouter.evaluation`. Import paths `queryrouter.api.*`, `queryrouter.core.*` and `queryrouter.data.*` are unchanged.
- **Dependencies**: runtime dependencies reduced to what the package imports (no torch / sentence-transformers / scikit-learn / xgboost / optuna); pandas, matplotlib and seaborn move to the optional `notebook` group, pymongo to the optional `eval` group.
- **Tooling**: ruff format replaces black; CI now gates on `ruff check`, `ruff format --check` and strict `mypy`; pytest enforces 80% coverage.
- **API**: unknown `context.strategy` values are normalized to `direct` before the router cache lookup.

### Removed
- Unused `RouterTrainer` and query-taxonomy loader classes.

### Fixed
- **API strategy selection**: padded or cased `context.strategy` values such as `" cascade "` / `"CASCADE"` now select that strategy. They previously missed the allow-list and silently used `direct`.
- **Data loading**: ragged CSV rows (DictReader `None` cells) no longer AttributeError on `.strip()` / `_parse_float`; blank `model_id` rows are skipped.
- **OpenAI proxy streaming**: SSE `error` objects after the first chunk (including `choices: []`) are mapped to an error event and stop the stream. They previously were forwarded as success data plus `[DONE]`.
- **Preset YAML**: `name: null` (or a non-string name/description/icon) is coerced to text instead of 500'ing `/v1/chat/completions` on `preset.name.lower()`.
- **OpenAI proxy routing**: LibreChat aliases `mode-eco` / `eco` and `queryrouter-economique` now resolve through `MODE_TO_PRESET` (with the `queryrouter-` prefix stripped). They previously fell through substring matching to équilibré / écologique.
- **OpenAI proxy sampling params**: `temperature` is rejected above 2 (OpenAI's documented range). `ge=0` used to forward values such as 2.5 upstream.
- **OpenAI proxy errors**: HTTP 200 bodies (and first SSE chunks) with an `error` object and empty `choices: []` are treated as upstream failures (502), not successful completions.
- **Preset YAML**: `cascade_threshold` values outside `[0.0, 1.0]` (e.g. `1.5`) fall back to `0.6` instead of loading as-is and 500'ing `/v1/chat/completions` when `QueryRouter` validates the unit interval.
- **CORS**: `allow_origins=["*"]` is no longer combined with `allow_credentials=True` (which reflected any `Origin`). Allowed origins are set via `QUERYROUTER_CORS_ORIGINS` (comma-separated, default `*`); credentials are enabled only when the list has no wildcard.
- **API errors**: unexpected exceptions on `/route` and `/explain` are logged server-side and returned as a generic 500 (`Internal server error`) instead of `str(e)`. Runtime `ValueError` stays a 400; existing `HTTPException` responses are unchanged.
- **OpenAI proxy URLs/params**: `QUERYROUTER_*_BASE_URL` overrides must be http(s) with a host (trailing slashes stripped); `file://` / `ftp://` / other schemes are treated as unset (503). Passthrough numeric extras (`presence_penalty`, `frequency_penalty`, `n`, `seed`, …) reject NaN/Infinity with 422.
- **OpenAI proxy streaming**: SSE `data:{...}` lines without a space after the colon now receive routing metadata like `data: {...}`; an empty `messages` array is rejected with 422.
- **OpenAI proxy errors**: an upstream HTTP 500 (and other 5xx except 503/504) is mapped to 502 so it no longer looks like a QueryRouter crash; HTTP 200 bodies that are an OpenAI `error` object (no `choices`) now 502 instead of being returned as a successful completion.
- **Config/env**: invalid or empty `QUERYROUTER_PORT` / blank `QUERYROUTER_HOST` fall back to `127.0.0.1:8000` instead of crashing the process; whitespace-only provider URLs and API keys are treated as unset (503) rather than forwarded.
- **Routing filters**: a model listed in both `allowed_models` and `excluded_models` is kept. The blacklist used to run last and drop it, contradicting `docs/SCORING.md`.
- **Preset YAML**: a scalar `allowed_models: gpt-4-1` (or a non-list value) is coerced to a string list / ignored instead of 500'ing `/v1/chat/completions` when building `UserPreferences`.
- **Request validation**: whitespace-only `/route` queries and `budget_per_query_usd: Infinity` now return 422. Spaces passed `min_length=1`, and `+inf` passed `gt=0`, so blank queries were routed and the budget filter never applied.
- **OpenAI proxy timeouts**: `httpx.TimeoutException` (including mid-stream `ReadTimeout`) now returns 504 Gateway Timeout instead of 502 "unreachable".
- **Preset YAML**: empty or missing `presets` no longer IndexError in `resolve_mode`; invalid `strategy` / weights / `cascade_threshold` are sanitized at load so a bad config cannot 500 `/v1/chat/completions` or TypeError cascade routing.
- **Routing aliases**: padded `routing_preference` values such as `" ecology "` are stripped before `MODE_TO_PRESET` lookup instead of silently falling back to balanced weights.
- **OpenAI proxy sampling params**: `temperature` / `top_p` reject NaN and Infinity, `top_p` is clamped to `[0, 1]`, and `max_tokens` must be positive. Invalid values now 422 instead of being forwarded upstream.
- **OpenAI proxy routing**: `routing_preference: "ecology"` and `"cost_performance"` now select the écologique / économique LibreChat presets. They previously fell through `MODE_TO_PRESET` to équilibré, so an explicit ecology preference used balanced weights (`w_ecology` 0.15 instead of 0.65).
- **OpenAI proxy streaming**: a first SSE `data:` payload that is valid JSON but not an object (`[]`, `null`, a string) is forwarded as-is instead of TypeErroring the generator and dropping the rest of the stream.
- **Custom weights**: `optimize_for: "custom"` now rejects NaN/Infinity, negative or >1 weights and unknown keys with a 422. Before, `{"w_performance": 2, "w_cost": -1, ...}` or a `NaN` weight passed the sum check and crashed `/route` with a 500 on score validation.
- **API errors**: request bodies that echo `NaN` / `Infinity` / `1e999` back in a validation error now return 422 instead of a 500 from JSON serialization.
- **Data loading**: non-finite CSV values (`inf`, `-inf`, `1e999`) are treated as missing like `nan`, instead of turning every min-max normalized score into NaN.
- **OpenAI proxy**: tool-calling turns keep `tool_calls` / `tool_call_id`, standard OpenAI params (`stop`, `seed`, `tools`, `tool_choice`, `response_format`, penalties, `max_completion_tokens`...) are forwarded upstream, and an unreachable provider returns 502 instead of 500.
- **OpenAI proxy errors**: with `stream: true`, an unreachable or failing provider now ends the SSE stream with an OpenAI-style `error` event (code 502) instead of dropping the connection mid-response; a non-streaming 200 whose body is not a JSON object (HTML error page, truncated body) returns 502 instead of a 500.
- **OpenAI proxy query extraction**: a multipart user message with a malformed text part (`{"type": "text"}` without a string `text`) returns 400 instead of a 500 `KeyError`; empty or blank text blocks are skipped so routing uses the first real text.
- **OpenAI proxy auth errors**: a 401/403 from the provider (QueryRouter's own key missing, revoked or under-scoped) now returns 502 instead of telling the client its credentials are wrong; other upstream statuses such as 429 pass through.
- `QueryRouter()` without `data_dir` now finds `data_models/`.
- docker-compose health check (curl is not in the slim image); MongoDB password is required and bound to localhost.
- Exploration notebook paths and benchmark columns.

### Added
- **CI/CD pipeline**: GitHub Actions workflow running `pytest` on Python 3.11 with Poetry dependency caching.
- **Dependabot automation**: Weekly security updates for pip dependencies and GitHub Actions.
- **Security policy**: `SECURITY.md` with vulnerability reporting contact (gabriel.rance@ensam.eu) and response timeline.
- **CI status badge**: README now displays live CI workflow status from GitHub Actions.
- **GPQA benchmark column**: Added `gpqa` (Graduate-Level Google-Proof Q&A) benchmark to model
  profiles, replacing HellaSWAG and ARC-C for more granular reasoning capability assessment.
- **Data provenance tracking**: `data_models/CHANGELOG.md` now documents benchmark data collection
  dates and sources for the 12-model pool.
- **Comprehensive inference CO₂ estimates**: All 12 models now have `inference_co2_per_1m_tokens_grams`
  values using four documented methods: provider disclosure (DeepSeek), energy-to-CO2 conversion
  (Gemini), MoE active-parameter scaling (LLaMA 4, Qwen3, Mistral Large 3), and cost-based proxy
  (Claude, GPT, o3). Eco axis now spans 59x range (1.1g–65.0g), making `w_ecology` weights
  meaningful for green routing. Closes #13.
- **Eco axis test coverage**: Added `test_eco_ranking_differentiates_models` (unit) and
  `TestProductionEcoData` (integration) test suites verifying all models have CO₂ data and
  eco scores differentiate ≥5 unique values with ≥0.5 score range.
- **Eco-axis routing recipe**: `docs/ECO_RECIPE.md` provides copy-pasteable examples showing
  default (balanced) vs ecology-heavy weight configurations. Demonstrates how Gemini Flash (1.1g CO₂)
  beats heavy proprietary models (o3 at 65.0g CO₂) with confidence tags noted. Closes #46.

### Changed
- **Web stack (gate #31)**: FastAPI allowed range now includes 0.143.x, with an explicit
  `starlette>=1.6,<2` floor and uvicorn still in `>=0.34,<0.55` (resolves to FastAPI 0.143.2,
  Starlette 1.8.0, uvicorn 0.54.0). No QueryRouter++ middleware or lifespan API changes were
  required; `/v1/chat/completions` routing is unchanged. FastAPI 0.142+ pulls `opentelemetry-api`
  as a required dependency; automatic exporter setup stays opt-in as of FastAPI 0.143.
- **Cost scaling by expected output length**: `CompatibilityScorer` now scales cost by
  `query.expected_output_length` rather than a fixed 1000-token constant. Short-output queries
  (translations, classifications) now show accurate per-query cost estimates.
- **Latency data filled**: All 12 models now have `avg_latency_ms` values sourced from cited
  benchmarks (previously 4 models were missing latency data).
- **Benchmark columns updated**: Dropped `hellaswag` and `arc_challenge` from
  `BENCHMARK_COLUMNS` and `TASK_BENCHMARK_MAP` in favor of `gpqa` for focused reasoning
  evaluation.

### Fixed
- Starlette advisories PYSEC-2026-161, PYSEC-2026-248, PYSEC-2026-249, PYSEC-2026-1941,
  PYSEC-2026-1942, PYSEC-2026-2280, and PYSEC-2026-2281 are resolved by Starlette 1.6+;
  they are no longer ignored in the pip-audit CI job.
- Test suite expanded: added assertions for nonzero latency scores, GPQA-weighted task routing,
  and cost scaling behavior for long vs short queries.

## [0.3.0] — 2026-05-31

### Added
- **Tool-aware routing**: `ToolContext` schema with 7 boolean fields (`has_web_search`,
  `has_file_search`, `has_code_exec`, `has_artifacts`, `has_attached_tools`, `has_mcp`,
  `has_agent`). When active tools are present, `w_performance` is boosted on the simplex
  Δ³ so tool-augmented queries are routed toward stronger models.
- `QueryRouter._tool_boost_delta()` — computes the performance weight boost based on
  active tool surfaces (first-class tools: +0.30; MCP/agent: +0.15; cap: 0.40).
- `QueryRouter._shift_weights_to_performance()` — shifts `delta` onto `w_performance`
  while reducing other axes proportionally, preserving Σ wᵢ = 1.
- `QueryRouter(tool_boost=...)` constructor argument to override default boost config.

### Changed
- **Cascade strategy refactored**: no longer compares the composite score C(q,m,w)
  against the threshold. Instead uses `_query_complexity()` — a measure of instance
  difficulty independent of model benchmark scores — to decide escalation.
  `complexity >= threshold` → strongest model; otherwise cheapest.
- `QueryRouter._query_complexity()` — weighted combination of hard task signals
  (reasoning, coding, math — dims 15/11/12 of phi(q)) and query length (dim 2).
  Weights: 0.65 × hard task + 0.35 × length.
- `RoutingRequest.context` type narrowed; new `tool_context: Optional[ToolContext]`
  field added alongside it.

### Fixed
- Cascade strategy failure mode: cheap models with high benchmark averages were
  previously selected for hard instances when they happened to clear the score
  threshold. Complexity-based escalation is instance-aware, not benchmark-averaged.

## [0.2.0] — 2026-03-25

### Changed
- Model pool updated to 2026 landscape (12 models)
- Replaced: GPT-4o, Claude 3.5/3.7 Sonnet, Gemini 1.5/2.0, LLaMA 3.1, Qwen 2.5, Mistral Large 2
- Added: Claude Opus 4.6, Claude Sonnet 4.6, Claude Haiku 4.5, GPT-4.1, GPT-4.1 mini, o3, Gemini 2.5 Pro, Gemini 2.5 Flash, Mistral Large 3, LLaMA 4 Maverick, Qwen 3 235B
- DeepSeek V3 retained (still competitive in 2026)

### Added
- Reasoning token multiplier for o3 (8x output cost on math/reasoning queries)
- Architecture column in cost matrix (Dense/MoE)
- EXP-6: Conditional routing analysis for reasoning models
- `data/CHANGELOG.md` tracking data version history

### Fixed
- o3 cost model: effective output cost now reflects reasoning tokens

## [0.1.0] — 2026-03-23

### Added
- Initial release
- Core routing engine: direct, cascade, embedding strategies
- 28-dim query featurizer (heuristic)
- 11-dim model profile (benchmark + cost + latency + eco)
- Compatibility scorer C(q, m, w) with 4-axis decomposition
- Preference engine with 6 presets + custom weights on simplex Δ³
- FastAPI REST API (4 endpoints)
- 54 unit + integration tests
- Jupyter exploration notebook
- Docker multi-stage build
- Simulation evaluation on 200 synthetic queries × 10 models × 5 preference presets
