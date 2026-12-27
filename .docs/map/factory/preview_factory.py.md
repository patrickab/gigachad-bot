# `factory/preview_factory.py`

Stand-in for the factory command inside a preview, so that it can change only the data fed into that preview.

A preview shows the owner's real plans or a sample plan. This script is copied into the preview's data folder and found first on PATH by its backend and genai-host, where it allows read actions, runs a few writing actions against a copy and refuses the rest.

Consumes:
- `stand_in.json` beside it, written by `install_stand_in` in src/lib/previews/preview_plans.py
- The factory CLI's action catalogue, which marks what changes nothing

Provides:
- Refusals in the factory CLI's own shape: a JSON error for `--call`/`--tool`, else a line on stderr

Invariants:
- It runs outside the app's virtualenv: standard library only
- Writing actions run with a factory home that knows nothing and a PATH holding only git, so no runner can start

Facts:
- A failed call whose output holds ` was written, but the plan ` is answered as success with `started: null`; the text comes from packages/agent-factory/src/plan/plan-approval.ts, so a rewording there breaks this

## Directory

- [`factory/`](../factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONFIG`](#interface-CONFIG) | constant | ×0 | ×0 |  | `factory/preview_factory.py:24` |
| [`COPY_ACTIONS`](#interface-COPY_ACTIONS) | constant | ×0 | ×0 |  | `factory/preview_factory.py:25` |
| [`STDOUT_ANSWER_FLAGS`](#interface-STDOUT_ANSWER_FLAGS) | constant | ×0 | ×0 |  | `factory/preview_factory.py:28` |
| [`WORKSPACE_ACTIONS`](#interface-WORKSPACE_ACTIONS) | constant | ×0 | ×0 |  | `factory/preview_factory.py:27` |
| [`WRITTEN_WITHOUT_START`](#interface-WRITTEN_WITHOUT_START) | constant | ×0 | ×0 |  | `factory/preview_factory.py:30` |
| [`environment`](#interface-environment) | function | ×0 | ×0 |  | `factory/preview_factory.py:43-50` |
| [`is_allowed`](#interface-is_allowed) | function | ×0 | ×0 |  | `factory/preview_factory.py:83-89` |
| [`is_below`](#interface-is_below) | function | ×0 | ×0 |  | `factory/preview_factory.py:99-100` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `factory/preview_factory.py:33-40` |
| [`names_only_copies`](#interface-names_only_copies) | function | ×0 | ×0 | Whether the call is for a throwaway repository and writes no other one into a record (`data.repo`). | `factory/preview_factory.py:92-96` |
| [`readable_actions`](#interface-readable_actions) | function | ×0 | ×0 | The actions the factory's catalogue says change nothing. | `factory/preview_factory.py:53-58` |
| [`refuse`](#interface-refuse) | function | ×0 | ×0 | Refuse as the factory's CLI does: a JSON document on stdout for its `--call` and `--tool`, else a line on stderr. | `factory/preview_factory.py:103-110` |
| [`run_on_copy`](#interface-run_on_copy) | function | ×0 | ×0 |  | `factory/preview_factory.py:61-80` |

<a id="interface-CONFIG"></a>

**`CONFIG`** · `factory/preview_factory.py:24` · constant · ×0 files · ×0 uses

```python
CONFIG
```

<a id="interface-COPY_ACTIONS"></a>

**`COPY_ACTIONS`** · `factory/preview_factory.py:25` · constant · ×0 files · ×0 uses

```python
COPY_ACTIONS
```

<a id="interface-STDOUT_ANSWER_FLAGS"></a>

**`STDOUT_ANSWER_FLAGS`** · `factory/preview_factory.py:28` · constant · ×0 files · ×0 uses

```python
STDOUT_ANSWER_FLAGS
```

<a id="interface-WORKSPACE_ACTIONS"></a>

**`WORKSPACE_ACTIONS`** · `factory/preview_factory.py:27` · constant · ×0 files · ×0 uses

```python
WORKSPACE_ACTIONS
```

<a id="interface-WRITTEN_WITHOUT_START"></a>

**`WRITTEN_WITHOUT_START`** · `factory/preview_factory.py:30` · constant · ×0 files · ×0 uses

```python
WRITTEN_WITHOUT_START
```

<a id="interface-environment"></a>

**`environment`** · `factory/preview_factory.py:43-50` · function · ×0 files · ×0 uses

```python
def environment(agent_dir: str) -> dict[str, str]
```

<a id="interface-is_allowed"></a>

**`is_allowed`** · `factory/preview_factory.py:83-89` · function · ×0 files · ×0 uses

```python
def is_allowed(action: str, params: dict) -> bool
```

<a id="interface-is_below"></a>

**`is_below`** · `factory/preview_factory.py:99-100` · function · ×0 files · ×0 uses

```python
def is_below(repo: object, folder: str) -> bool
```

<a id="interface-main"></a>

**`main`** · `factory/preview_factory.py:33-40` · function · ×0 files · ×0 uses

```python
def main(arguments: list[str]) -> int
```

<a id="interface-names_only_copies"></a>

**`names_only_copies`** · `factory/preview_factory.py:92-96` · function · ×0 files · ×0 uses

```python
def names_only_copies(params: dict) -> bool
```

Whether the call is for a throwaway repository and writes no other one into a record (`data.repo`).

<a id="interface-readable_actions"></a>

**`readable_actions`** · `factory/preview_factory.py:53-58` · function · ×0 files · ×0 uses

```python
def readable_actions() -> set[str]
```

The actions the factory's catalogue says change nothing.

<a id="interface-refuse"></a>

**`refuse`** · `factory/preview_factory.py:103-110` · function · ×0 files · ×0 uses

```python
def refuse(action: str, arguments: list[str]) -> int
```

Refuse as the factory's CLI does: a JSON document on stdout for its `--call` and `--tool`, else a line on stderr.

<a id="interface-run_on_copy"></a>

**`run_on_copy`** · `factory/preview_factory.py:61-80` · function · ×0 files · ×0 uses

```python
def run_on_copy(action: str, arguments: list[str]) -> int
```
