# `src/lib/learnharness_config.py`

Generator of LearnHarness's model configuration: its custom provider is pi-host's completion gateway.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/model_provider_store.py`](model_provider_store.py.md)
- [`src/lib/ollama_models.py`](ollama_models.py.md)
- [`src/lib/pi_host.py`](pi_host.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)
- [`src/lib/postgres_data_store.py`](postgres_data_store.py.md)
- [`src/lib/postgres_pool.py`](postgres_pool.py.md)
- [`src/lib/user_settings.py`](user_settings.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ASSUMED_CONTEXT`](#interface-ASSUMED_CONTEXT) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:66` |
| [`ASSUMED_MAX_TOKENS`](#interface-ASSUMED_MAX_TOKENS) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:67` |
| [`CUSTOM_AUTH_BINDING`](#interface-CUSTOM_AUTH_BINDING) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:60` |
| [`CUSTOM_PROVIDER`](#interface-CUSTOM_PROVIDER) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:59` |
| [`ConfigUnavailable`](#interface-ConfigUnavailable) | class | ×0 | ×0 | gigachad's catalog cannot be read whole: nothing is written, the last configuration stays. | `src/lib/learnharness_config.py:76-77` |
| [`DATABASE_WAIT_SECONDS`](#interface-DATABASE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:69` |
| [`DEFAULT_LEARNHARNESS_HOME`](#interface-DEFAULT_LEARNHARNESS_HOME) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:58` |
| [`SETTINGS_VERSION`](#interface-SETTINGS_VERSION) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:61` |
| [`ServedModel`](#interface-ServedModel) | class | ×0 | ×0 | One gateway model as LearnHarness describes it, by its gateway id. `None` limits are unknown. | `src/lib/learnharness_config.py:86-103` |
| [`TIER_DEFAULTS`](#interface-TIER_DEFAULTS) | constant | ×0 | ×0 |  | `src/lib/learnharness_config.py:63` |
| [`binding_id`](#interface-binding_id) | function | ×0 | ×0 | The stored custom endpoint binding id, a new one when there is none. | `src/lib/learnharness_config.py:178-184` |
| [`binding_record`](#interface-binding_record) | function | ×0 | ×0 | The `auth.json` value enabling the endpoint. Without `fileKeyBaseUrl` LearnHarness takes the key from its env. | `src/lib/learnharness_config.py:204-206` |
| [`catalog_model_ids`](#interface-catalog_model_ids) | function | ×0 | ×0 | Every model gigachad's selector offers, in its order, as gateway ids: each provider row's models, then Ollama's. | `src/lib/learnharness_config.py:106-110` |
| [`learnharness_home`](#interface-learnharness_home) | function | ×0 | ×0 | Holds LearnHarness's `data/` (`LH_DATA_DIR`) and `auth.json` (`LH_AUTH_FILE`). | `src/lib/learnharness_config.py:80-82` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `src/lib/learnharness_config.py:357-380` |
| [`merged_settings`](#interface-merged_settings) | function | ×0 | ×0 | *current* with gigachad's `customProvider` and seeded tiers. Pins (`overrides`) and every other key stay. | `src/lib/learnharness_config.py:187-201` |
| [`seeded_tiers`](#interface-seeded_tiers) | function | ×0 | ×0 | The `models` section with every chosen, served tier kept and every other one seeded. | `src/lib/learnharness_config.py:148-175` |
| [`served_catalog`](#interface-served_catalog) | function | ×0 | ×0 | Every model gigachad's selector offers *login* that the gateway serves, described, plus its defaults. | `src/lib/learnharness_config.py:336-354` |
| [`served_model`](#interface-served_model) | function | ×0 | ×0 | A gateway `/v1/models` row as LearnHarness describes it: vision from `input`, reasoning from `thinking_levels`. | `src/lib/learnharness_config.py:117-125` |
| [`write_config`](#interface-write_config) | function | ×0 | ×0 | Write LearnHarness's settings and auth binding under the home's lock. Idempotent. | `src/lib/learnharness_config.py:247-270` |

<a id="interface-ASSUMED_CONTEXT"></a>

**`ASSUMED_CONTEXT`** · `src/lib/learnharness_config.py:66` · constant · ×0 files · ×0 uses

```python
ASSUMED_CONTEXT
```

<a id="interface-ASSUMED_MAX_TOKENS"></a>

**`ASSUMED_MAX_TOKENS`** · `src/lib/learnharness_config.py:67` · constant · ×0 files · ×0 uses

```python
ASSUMED_MAX_TOKENS
```

<a id="interface-CUSTOM_AUTH_BINDING"></a>

**`CUSTOM_AUTH_BINDING`** · `src/lib/learnharness_config.py:60` · constant · ×0 files · ×0 uses

```python
CUSTOM_AUTH_BINDING
```

<a id="interface-CUSTOM_PROVIDER"></a>

**`CUSTOM_PROVIDER`** · `src/lib/learnharness_config.py:59` · constant · ×0 files · ×0 uses

```python
CUSTOM_PROVIDER
```

<a id="interface-ConfigUnavailable"></a>

**`ConfigUnavailable`** · `src/lib/learnharness_config.py:76-77` · class · ×0 files · ×0 uses

```python
class ConfigUnavailable(Exception)
```

gigachad's catalog cannot be read whole: nothing is written, the last configuration stays.

<a id="interface-DATABASE_WAIT_SECONDS"></a>

**`DATABASE_WAIT_SECONDS`** · `src/lib/learnharness_config.py:69` · constant · ×0 files · ×0 uses

```python
DATABASE_WAIT_SECONDS
```

<a id="interface-DEFAULT_LEARNHARNESS_HOME"></a>

**`DEFAULT_LEARNHARNESS_HOME`** · `src/lib/learnharness_config.py:58` · constant · ×0 files · ×0 uses

```python
DEFAULT_LEARNHARNESS_HOME
```

<a id="interface-SETTINGS_VERSION"></a>

**`SETTINGS_VERSION`** · `src/lib/learnharness_config.py:61` · constant · ×0 files · ×0 uses

```python
SETTINGS_VERSION
```

<a id="interface-ServedModel"></a>

**`ServedModel`** · `src/lib/learnharness_config.py:86-103` · class · ×0 files · ×0 uses

```python
class ServedModel
```

One gateway model as LearnHarness describes it, by its gateway id. `None` limits are unknown.

<a id="interface-TIER_DEFAULTS"></a>

**`TIER_DEFAULTS`** · `src/lib/learnharness_config.py:63` · constant · ×0 files · ×0 uses

```python
TIER_DEFAULTS
```

<a id="interface-binding_id"></a>

**`binding_id`** · `src/lib/learnharness_config.py:178-184` · function · ×0 files · ×0 uses

```python
def binding_id(settings: Mapping[str, Any]) -> str
```

The stored custom endpoint binding id, a new one when there is none.

<a id="interface-binding_record"></a>

**`binding_record`** · `src/lib/learnharness_config.py:204-206` · function · ×0 files · ×0 uses

```python
def binding_record(binding: str, base_url: str) -> str
```

The `auth.json` value enabling the endpoint. Without `fileKeyBaseUrl` LearnHarness takes the key from its env.

<a id="interface-catalog_model_ids"></a>

**`catalog_model_ids`** · `src/lib/learnharness_config.py:106-110` · function · ×0 files · ×0 uses

```python
def catalog_model_ids(providers: Mapping[str, Mapping[str, Any]], ollama_tags: Iterable[str]) -> list[str]
```

Every model gigachad's selector offers, in its order, as gateway ids: each provider row's models, then Ollama's.

<a id="interface-learnharness_home"></a>

**`learnharness_home`** · `src/lib/learnharness_config.py:80-82` · function · ×0 files · ×0 uses

```python
def learnharness_home() -> Path
```

Holds LearnHarness's `data/` (`LH_DATA_DIR`) and `auth.json` (`LH_AUTH_FILE`).

<a id="interface-main"></a>

**`main`** · `src/lib/learnharness_config.py:357-380` · function · ×0 files · ×0 uses

```python
def main(argv: list[str] | None = None) -> int
```

<a id="interface-merged_settings"></a>

**`merged_settings`** · `src/lib/learnharness_config.py:187-201` · function · ×0 files · ×0 uses

```python
def merged_settings(
    current: Mapping[str, Any], *, models: list[ServedModel], defaults: Mapping[str, str], base_url: str, binding: str
) -> dict[str, Any]
```

*current* with gigachad's `customProvider` and seeded tiers. Pins (`overrides`) and every other key stay.

<a id="interface-seeded_tiers"></a>

**`seeded_tiers`** · `src/lib/learnharness_config.py:148-175` · function · ×0 files · ×0 uses

```python
def seeded_tiers(current: object, models: list[ServedModel], defaults: Mapping[str, str]) -> dict[str, Any]
```

The `models` section with every chosen, served tier kept and every other one seeded.

A tier is empty when it has no model, or one the gateway does not serve: only the custom endpoint has a key. A tier
naming a stored selector keeps its pick and level under the gateway id. A reseeded tier drops its `thinkingLevel`,
the new model may not have it. Vision without an image model stays empty, LearnHarness then refuses only visual and
PDF jobs until the learner picks one. LearnHarness replaces the whole section on write.

<a id="interface-served_catalog"></a>

**`served_catalog`** · `src/lib/learnharness_config.py:336-354` · function · ×0 files · ×0 uses

```python
async def served_catalog(login: str) -> tuple[list[ServedModel], dict[str, str]]
```

Every model gigachad's selector offers *login* that the gateway serves, described, plus its defaults.

<a id="interface-served_model"></a>

**`served_model`** · `src/lib/learnharness_config.py:117-125` · function · ×0 files · ×0 uses

```python
def served_model(entry: dict[str, Any]) -> ServedModel
```

A gateway `/v1/models` row as LearnHarness describes it: vision from `input`, reasoning from `thinking_levels`.

<a id="interface-write_config"></a>

**`write_config`** · `src/lib/learnharness_config.py:247-270` · function · ×0 files · ×0 uses

```python
def write_config(models: list[ServedModel], defaults: Mapping[str, str], *, learnharness_dir: Path, base_url: str) -> None
```

Write LearnHarness's settings and auth binding under the home's lock. Idempotent.

An empty catalog raises before anything is written. A settings file LearnHarness rewrote meanwhile is merged again.
