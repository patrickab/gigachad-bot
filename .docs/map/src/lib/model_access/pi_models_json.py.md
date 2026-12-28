# `src/lib/model_access/pi_models_json.py`

Safely edits the provider list in Pi's model configuration file, `models.json`

The file belongs to Pi, the coding agent the app builds on, and may hold the user's own settings. The app only needs to keep its Ollama entry there, so every change goes through one read-change-write that preserves the rest and refuses to touch a file it cannot understand.

Consumes:
- Pi's agent directory, `$PI_CODING_AGENT_DIR` or `~/.pi/agent`, resolved as Pi does

Provides:
- An update of the `providers` object that keeps every other key and reports whether the file was rewritten

Invariants:
- An unreadable or malformed file is never overwritten: the update raises `ModelsJsonError` instead

Facts:
- The file is replaced atomically, keeping its mode; a new one is owner-only
- The lock covers threads of one process only: two backend processes updating at once are not serialised
- A change function that returns None means nothing to write
- The gateway in genai-host reloads the file when it changes, so an update needs no restart

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)

## Imported by

- [`src/lib/model_access/ollama_models.py`](ollama_models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelsJsonError`](#interface-ModelsJsonError) | class | ×0 | ×0 | `models.json` cannot be read as Pi's config, or cannot be written. | `src/lib/model_access/pi_models_json.py:19-20` |
| [`models_json_path`](#interface-models_json_path) | function | ×0 | ×0 |  | `src/lib/model_access/pi_models_json.py:23-24` |
| [`update`](#interface-update) | function | ×0 | ×0 | Replace the file's providers with `change(providers)`, unless that is None. Returns whether the file was rewritten. | `src/lib/model_access/pi_models_json.py:35-55` |

<a id="interface-ModelsJsonError"></a>

**`ModelsJsonError`** · `src/lib/model_access/pi_models_json.py:19-20` · class · ×0 files · ×0 uses

```python
class ModelsJsonError(RuntimeError)
```

`models.json` cannot be read as Pi's config, or cannot be written.

<a id="interface-models_json_path"></a>

**`models_json_path`** · `src/lib/model_access/pi_models_json.py:23-24` · function · ×0 files · ×0 uses

```python
def models_json_path() -> Path
```

<a id="interface-update"></a>

**`update`** · `src/lib/model_access/pi_models_json.py:35-55` · function · ×0 files · ×0 uses

```python
def update(change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> bool
```

Replace the file's providers with `change(providers)`, unless that is None. Returns whether the file was rewritten.

A missing file holds no providers; an unreadable one stays as it is and raises `ModelsJsonError`.
