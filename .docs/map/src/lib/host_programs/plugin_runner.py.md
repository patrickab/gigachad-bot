# `src/lib/host_programs/plugin_runner.py`

Runs one plugin's server code in its project's Python, and checks a plugin folder from the command line.
Entry: Command line for checking a gigachad plugin folder and calling its actions

A plugin is a small app of one project with a page (`page.tsx`) and backend actions (`server.py`). This script runs in the project's own interpreter, so the actions can use the project's packages and the plugin cannot bring down the backend process.

Consumes:
- A plugin folder: `plugin.json`, optionally `server.py` and `page.tsx`
- `bun` on PATH to compile the page

Provides:
- The `gigachad_plugin` module that `server.py` imports: action registration with watch patterns, change signal, project and data folder
- A JSON-lines protocol on stdin and stdout: readiness or load failure, change signals, and results or errors per call id
- A page bundled into one CommonJS script that requires only the host's externals
- A command-line check that loads the plugin, compiles the page and lists the actions, or runs one action

Invariants:
- Standard library only and Python 3.9+, because the project's interpreter runs it
- The page externals must match what the frontend's `features/plugins/hostApi.ts` provides

Facts:
- The script removes its own folder from `sys.path`, else the backend's `jupyter.py` or `plugins.py` would shadow project packages
- While serving, the plugin's prints and child processes go to stderr and its stdin is empty, so they cannot corrupt the protocol
- Up to eight calls run in parallel threads, so actions must tolerate concurrency
- The process exits hard when stdin closes, so threads the plugin started do not keep it alive
- The page is compiled with `NODE_ENV=production`, since the development JSX runtime is not among the externals

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imported by

- [`src/lib/host_programs/plugins.py`](plugins.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DATA_FOLDER`](#interface-DATA_FOLDER) | constant | ×1 | ×1 |  | `src/lib/host_programs/plugin_runner.py:31` |
| [`PAGE_FILE`](#interface-PAGE_FILE) | constant | ×1 | ×2 |  | `src/lib/host_programs/plugin_runner.py:30` |
| [`PageError`](#interface-PageError) | class | ×1 | ×1 | `page.tsx` does not compile. | `src/lib/host_programs/plugin_runner.py:38-39` |
| [`SERVER_FILE`](#interface-SERVER_FILE) | constant | ×1 | ×2 |  | `src/lib/host_programs/plugin_runner.py:29` |
| [`compile_page`](#interface-compile_page) | function | ×1 | ×1 | Bundle *page* and its imports into one CommonJS script that requires only `PAGE_EXTERNALS`. | `src/lib/host_programs/plugin_runner.py:42-59` |
| [`COMPILE_TIMEOUT_SECONDS`](#interface-COMPILE_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugin_runner.py:33` |
| [`MAX_PARALLEL_CALLS`](#interface-MAX_PARALLEL_CALLS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugin_runner.py:32` |
| [`PAGE_EXTERNALS`](#interface-PAGE_EXTERNALS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugin_runner.py:35` |
| [`Plugin`](#interface-Plugin) | class | ×0 | ×0 |  | `src/lib/host_programs/plugin_runner.py:81-133` |
| [`check`](#interface-check) | function | ×0 | ×0 | Load the plugin and print its actions after compiling the page, or the result of the action *call*. | `src/lib/host_programs/plugin_runner.py:179-193` |
| [`serve`](#interface-serve) | function | ×0 | ×0 | Answer calls as JSON lines on stdin and stdout until stdin closes, several in parallel. | `src/lib/host_programs/plugin_runner.py:142-176` |
| [`to_json`](#interface-to_json) | function | ×0 | ×0 | Convert *value* to JSON values; NaN and infinities become None, unknown types their `str`. | `src/lib/host_programs/plugin_runner.py:62-78` |

<a id="interface-DATA_FOLDER"></a>

**`DATA_FOLDER`** · `src/lib/host_programs/plugin_runner.py:31` · constant · ×1 files · ×1 uses

```python
DATA_FOLDER
```

<a id="interface-PAGE_FILE"></a>

**`PAGE_FILE`** · `src/lib/host_programs/plugin_runner.py:30` · constant · ×1 files · ×2 uses

```python
PAGE_FILE
```

<a id="interface-PageError"></a>

**`PageError`** · `src/lib/host_programs/plugin_runner.py:38-39` · class · ×1 files · ×1 uses

```python
class PageError(Exception)
```

`page.tsx` does not compile.

<a id="interface-SERVER_FILE"></a>

**`SERVER_FILE`** · `src/lib/host_programs/plugin_runner.py:29` · constant · ×1 files · ×2 uses

```python
SERVER_FILE
```

<a id="interface-compile_page"></a>

**`compile_page`** · `src/lib/host_programs/plugin_runner.py:42-59` · function · ×1 files · ×1 uses

```python
def compile_page(page: Path) -> str
```

Bundle *page* and its imports into one CommonJS script that requires only `PAGE_EXTERNALS`.

<a id="interface-COMPILE_TIMEOUT_SECONDS"></a>

**`COMPILE_TIMEOUT_SECONDS`** · `src/lib/host_programs/plugin_runner.py:33` · constant · ×0 files · ×0 uses

```python
COMPILE_TIMEOUT_SECONDS
```

<a id="interface-MAX_PARALLEL_CALLS"></a>

**`MAX_PARALLEL_CALLS`** · `src/lib/host_programs/plugin_runner.py:32` · constant · ×0 files · ×0 uses

```python
MAX_PARALLEL_CALLS
```

<a id="interface-PAGE_EXTERNALS"></a>

**`PAGE_EXTERNALS`** · `src/lib/host_programs/plugin_runner.py:35` · constant · ×0 files · ×0 uses

```python
PAGE_EXTERNALS
```

<a id="interface-Plugin"></a>

**`Plugin`** · `src/lib/host_programs/plugin_runner.py:81-133` · class · ×0 files · ×0 uses

```python
class Plugin
```

<a id="interface-check"></a>

**`check`** · `src/lib/host_programs/plugin_runner.py:179-193` · function · ×0 files · ×0 uses

```python
def check(folder: Path, project: Path | None, call: list[str] | None) -> None
```

Load the plugin and print its actions after compiling the page, or the result of the action *call*.

<a id="interface-serve"></a>

**`serve`** · `src/lib/host_programs/plugin_runner.py:142-176` · function · ×0 files · ×0 uses

```python
def serve(folder: Path, project: Path | None) -> None
```

Answer calls as JSON lines on stdin and stdout until stdin closes, several in parallel.

<a id="interface-to_json"></a>

**`to_json`** · `src/lib/host_programs/plugin_runner.py:62-78` · function · ×0 files · ×0 uses

```python
def to_json(value: object) -> object
```

Convert *value* to JSON values; NaN and infinities become None, unknown types their `str`.
