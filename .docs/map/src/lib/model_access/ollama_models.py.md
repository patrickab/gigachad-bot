# `src/lib/model_access/ollama_models.py`

Makes the installed Ollama chat models known to Pi, whose provider `ollama` then serves them to chats.

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/pi_models_json.py`](pi_models_json.py.md)

## Imported by

- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PROVIDER_ID`](#interface-PROVIDER_ID) | constant | ×0 | ×0 |  | `src/lib/model_access/ollama_models.py:16` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/model_access/ollama_models.py:14` |
| [`sync_pi_provider`](#interface-sync_pi_provider) | function | ×0 | ×0 | Bring Pi's provider `ollama` level with the installed chat models and return their tags, none when Ollama is not… | `src/lib/model_access/ollama_models.py:74-99` |

<a id="interface-PROVIDER_ID"></a>

**`PROVIDER_ID`** · `src/lib/model_access/ollama_models.py:16` · constant · ×0 files · ×0 uses

```python
PROVIDER_ID
```

<a id="interface-log"></a>

**`log`** · `src/lib/model_access/ollama_models.py:14` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-sync_pi_provider"></a>

**`sync_pi_provider`** · `src/lib/model_access/ollama_models.py:74-99` · function · ×0 files · ×0 uses

```python
def sync_pi_provider() -> list[str]
```

Bring Pi's provider `ollama` level with the installed chat models and return their tags, none when Ollama is not running.
