# `src/lib/plugin_runner.py`

Runs a plugin's server code in its project's own Python if it has one, and checks a plugin from the command line

A plugin adds a page or callable actions to one project, and its code needs that project's packages rather than the backend's. The plugin host therefore starts this script as a separate process with the interpreter of the project's `.venv`, or the backend's own when there is none, and exchanges calls and results over stdin and stdout. Plugin authors, agents included, run the same script by hand to verify a plugin before using it.

Consumes:
- The plugin folder: `server.py` with its actions, `page.tsx`, and `plugin.json` when checking
- `bun` on PATH to compile a React page

Provides:
- The module `gigachad_plugin` for plugin code: `action`, `changed`, `project` and `data`
- A JSON-lines protocol: `ready` or `failed` once loading ended, then one result or error per call id, plus `changed` messages, which plugin code can send even before `ready`
- Page compilation to one script, also used in-process by the backend worker that answers a page request
- Results converted to plain JSON, with NaN and infinities as null

Invariants:
- Standard library only and valid on Python 3.9: the project's interpreter executes this file
- The externals of a compiled page must match what the frontend provides in `src/frontend/features/plugins/hostApi.ts`

State:
- The plugin's own state lives in its `data/` folder, created on load

Facts:
- Stdin and stdout are swapped away before the plugin loads: its prints go to stderr and programs it starts cannot read or corrupt the protocol
- The script removes its own folder from the import path, since backend files such as `git.py` would shadow the project's packages
- At most 8 actions run at once, further calls wait
- When stdin closes it first finishes the calls it has read, then ends by a hard exit so that threads the plugin started cannot keep it alive
- Pages compile in production mode because the development JSX runtime is not among the externals

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/plugins.py`](plugins.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DATA_FOLDER`](#interface-DATA_FOLDER) | constant | ×1 | ×1 |  | `src/lib/plugin_runner.py:37` |
| [`PAGE_FILE`](#interface-PAGE_FILE) | constant | ×1 | ×2 |  | `src/lib/plugin_runner.py:36` |
| [`PageError`](#interface-PageError) | class | ×1 | ×1 | `page.tsx` does not compile; the message is the compiler's. | `src/lib/plugin_runner.py:44-45` |
| [`SERVER_FILE`](#interface-SERVER_FILE) | constant | ×1 | ×2 |  | `src/lib/plugin_runner.py:35` |
| [`compile_page`](#interface-compile_page) | function | ×1 | ×1 | *page* and what it imports as one CommonJS script that requires only `PAGE_EXTERNALS`. | `src/lib/plugin_runner.py:48-65` |
| [`COMPILE_TIMEOUT_SECONDS`](#interface-COMPILE_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/plugin_runner.py:39` |
| [`MAX_PARALLEL_CALLS`](#interface-MAX_PARALLEL_CALLS) | constant | ×0 | ×0 |  | `src/lib/plugin_runner.py:38` |
| [`PAGE_EXTERNALS`](#interface-PAGE_EXTERNALS) | constant | ×0 | ×0 |  | `src/lib/plugin_runner.py:41` |
| [`Plugin`](#interface-Plugin) | class | ×0 | ×0 | The loaded actions of one plugin. | `src/lib/plugin_runner.py:87-141` |
| [`check`](#interface-check) | function | ×0 | ×0 | Load the plugin like the app does and print what it offers, or the result of one action. | `src/lib/plugin_runner.py:188-202` |
| [`serve`](#interface-serve) | function | ×0 | ×0 | Answer calls from stdin until it closes, which it does when the backend ends. | `src/lib/plugin_runner.py:151-185` |
| [`to_json`](#interface-to_json) | function | ×0 | ×0 | *value* as JSON values: dataclasses, paths, dates, sets and numpy values converted, NaN and infinities null. | `src/lib/plugin_runner.py:68-84` |

<a id="interface-DATA_FOLDER"></a>

**`DATA_FOLDER`** · `src/lib/plugin_runner.py:37` · constant · ×1 files · ×1 uses

```python
DATA_FOLDER
```

<a id="interface-PAGE_FILE"></a>

**`PAGE_FILE`** · `src/lib/plugin_runner.py:36` · constant · ×1 files · ×2 uses

```python
PAGE_FILE
```

<a id="interface-PageError"></a>

**`PageError`** · `src/lib/plugin_runner.py:44-45` · class · ×1 files · ×1 uses

```python
class PageError(Exception)
```

`page.tsx` does not compile; the message is the compiler's.

<a id="interface-SERVER_FILE"></a>

**`SERVER_FILE`** · `src/lib/plugin_runner.py:35` · constant · ×1 files · ×2 uses

```python
SERVER_FILE
```

<a id="interface-compile_page"></a>

**`compile_page`** · `src/lib/plugin_runner.py:48-65` · function · ×1 files · ×1 uses

```python
def compile_page(page: Path) -> str
```

*page* and what it imports as one CommonJS script that requires only `PAGE_EXTERNALS`.

<a id="interface-COMPILE_TIMEOUT_SECONDS"></a>

**`COMPILE_TIMEOUT_SECONDS`** · `src/lib/plugin_runner.py:39` · constant · ×0 files · ×0 uses

```python
COMPILE_TIMEOUT_SECONDS
```

<a id="interface-MAX_PARALLEL_CALLS"></a>

**`MAX_PARALLEL_CALLS`** · `src/lib/plugin_runner.py:38` · constant · ×0 files · ×0 uses

```python
MAX_PARALLEL_CALLS
```

<a id="interface-PAGE_EXTERNALS"></a>

**`PAGE_EXTERNALS`** · `src/lib/plugin_runner.py:41` · constant · ×0 files · ×0 uses

```python
PAGE_EXTERNALS
```

<a id="interface-Plugin"></a>

**`Plugin`** · `src/lib/plugin_runner.py:87-141` · class · ×0 files · ×0 uses

```python
class Plugin
```

The loaded actions of one plugin.

<a id="interface-check"></a>

**`check`** · `src/lib/plugin_runner.py:188-202` · function · ×0 files · ×0 uses

```python
def check(folder: Path, project: Path | None, call: list[str] | None) -> None
```

Load the plugin like the app does and print what it offers, or the result of one action.

<a id="interface-serve"></a>

**`serve`** · `src/lib/plugin_runner.py:151-185` · function · ×0 files · ×0 uses

```python
def serve(folder: Path, project: Path | None) -> None
```

Answer calls from stdin until it closes, which it does when the backend ends.

<a id="interface-to_json"></a>

**`to_json`** · `src/lib/plugin_runner.py:68-84` · function · ×0 files · ×0 uses

```python
def to_json(value: object) -> object
```

*value* as JSON values: dataclasses, paths, dates, sets and numpy values converted, NaN and infinities null.
