# `src/lib/ollama_models.py`

Installed Ollama chat models, served to chats through Pi as the custom provider `ollama`.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/pi_models_json.py`](pi_models_json.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/models.py`](../backend/routes/models.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/learnharness_config.py`](learnharness_config.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PROVIDER_ID`](#interface-PROVIDER_ID) | constant | ×0 | ×0 |  | `src/lib/ollama_models.py:24` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/ollama_models.py:22` |
| [`sync_pi_provider`](#interface-sync_pi_provider) | function | ×0 | ×0 | Merge the installed chat models into Pi's provider `ollama` and return their tags, none when Ollama is not running. | `src/lib/ollama_models.py:84-110` |

<a id="interface-PROVIDER_ID"></a>

**`PROVIDER_ID`** · `src/lib/ollama_models.py:24` · constant · ×0 files · ×0 uses

```python
PROVIDER_ID
```

<a id="interface-log"></a>

**`log`** · `src/lib/ollama_models.py:22` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-sync_pi_provider"></a>

**`sync_pi_provider`** · `src/lib/ollama_models.py:84-110` · function · ×0 files · ×0 uses

```python
def sync_pi_provider() -> list[str]
```

Merge the installed chat models into Pi's provider `ollama` and return their tags, none when Ollama is not running.
