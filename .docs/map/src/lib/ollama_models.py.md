# `src/lib/ollama_models.py`

Makes the chat models installed in the local Ollama available to chats by registering them with Pi

Chats reach models through a completion gateway that lists the models Pi knows (the coding agent whose logins and model list the app uses). This file asks Ollama which models are installed and writes the chat-capable ones into Pi's model configuration as the provider `ollama`. The completion gateway reloads that file, so a newly pulled model appears after the next sync.

Consumes:
- Ollama's HTTP API at the configured base URL: `/api/tags` for the list, `/api/show` for capabilities and context window
- Pi's `models.json`, changed through the locked update in `pi_models_json`

Provides:
- A sync that returns the tags of the installed chat models, an empty list when Ollama is not running
- Pi entries with image input, reasoning and context window derived from what Ollama reports

Invariants:
- Ollama is never started from here
- Other providers in the file stay untouched, and an unchanged provider writes nothing

State:
- Model details cached in memory by digest for the life of the process, since a digest's details never change

Facts:
- The sync blocks its caller: `/api/models` waits for it, hence the 3 s timeout; backend start runs it in a worker thread and does not wait
- With Ollama down the previously written models stay in the file; a model whose `/api/show` fails is dropped from it until a later sync
- Models without the `completion` capability (embedding models) are left out
- Thinking `off` is mapped to `none` because Ollama thinks unless told not to and Pi sends nothing for `off`
- The dummy API key is needed: Pi lists a provider only with credentials

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/pi_models_json.py`](pi_models_json.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/models.py`](../backend/routes/models.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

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
