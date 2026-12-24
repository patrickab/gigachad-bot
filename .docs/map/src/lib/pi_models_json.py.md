# `src/lib/pi_models_json.py`

Safely edits the provider list in Pi's model configuration file, `models.json`

The file belongs to Pi, the coding agent the app builds on, and may hold the user's own settings. The app only needs to keep its Ollama entry there, so every change goes through one read-change-write that preserves the rest and refuses to touch a file it cannot understand.

Consumes:
- Pi's agent directory, `$PI_CODING_AGENT_DIR` or `~/.pi/agent`, resolved as Pi does

Provides:
- An update of the `providers` object that keeps every other key and reports whether the file was rewritten
- An atomic JSON write that keeps an existing file's mode and creates new files owner-only

Invariants:
- An unreadable or malformed file is never overwritten: the update raises `ModelsJsonError` instead

Facts:
- The lock covers threads of one process only: two backend processes updating at once are not serialised
- A change function that returns None means nothing to write
- The gateway in genai-host reloads the file when it changes, so an update needs no restart

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/lib/ollama_models.py`](ollama_models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelsJsonError`](#interface-ModelsJsonError) | class | ×0 | ×0 | `models.json` cannot be read as Pi's config (left untouched) or cannot be written. | `src/lib/pi_models_json.py:27-28` |
| [`agent_dir`](#interface-agent_dir) | function | ×0 | ×0 | Pi's agent dir, `$PI_CODING_AGENT_DIR` or `~/.pi/agent`. | `src/lib/pi_models_json.py:31-34` |
| [`lock`](#interface-lock) | constant | ×0 | ×0 |  | `src/lib/pi_models_json.py:24` |
| [`models_json_path`](#interface-models_json_path) | function | ×0 | ×0 |  | `src/lib/pi_models_json.py:37-38` |
| [`update`](#interface-update) | function | ×0 | ×0 | Replace the file's `providers` with `change(providers)` unless it returns None, True when the file was rewritten. | `src/lib/pi_models_json.py:49-70` |
| [`write_json`](#interface-write_json) | function | ×0 | ×0 | Replace *path* with *data* in one rename, keeping an existing file's mode (new files are owner-only). | `src/lib/pi_models_json.py:41-46` |

<a id="interface-ModelsJsonError"></a>

**`ModelsJsonError`** · `src/lib/pi_models_json.py:27-28` · class · ×0 files · ×0 uses

```python
class ModelsJsonError(RuntimeError)
```

`models.json` cannot be read as Pi's config (left untouched) or cannot be written.

<a id="interface-agent_dir"></a>

**`agent_dir`** · `src/lib/pi_models_json.py:31-34` · function · ×0 files · ×0 uses

```python
def agent_dir() -> Path
```

Pi's agent dir, `$PI_CODING_AGENT_DIR` or `~/.pi/agent`.

<a id="interface-lock"></a>

**`lock`** · `src/lib/pi_models_json.py:24` · constant · ×0 files · ×0 uses

```python
lock
```

<a id="interface-models_json_path"></a>

**`models_json_path`** · `src/lib/pi_models_json.py:37-38` · function · ×0 files · ×0 uses

```python
def models_json_path() -> Path
```

<a id="interface-update"></a>

**`update`** · `src/lib/pi_models_json.py:49-70` · function · ×0 files · ×0 uses

```python
def update(change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> bool
```

Replace the file's `providers` with `change(providers)` unless it returns None, True when the file was rewritten.

A missing file reads as no providers. Raises `ModelsJsonError` for a file Pi could not read either (never overwritten)
or a failed write.

<a id="interface-write_json"></a>

**`write_json`** · `src/lib/pi_models_json.py:41-46` · function · ×0 files · ×0 uses

```python
def write_json(path: Path, data: object) -> None
```

Replace *path* with *data* in one rename, keeping an existing file's mode (new files are owner-only).
