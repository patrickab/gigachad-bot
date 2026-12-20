# `scripts/import_all_sessions.py`

One-time move of every old Pi and OMP session into a t3 engine thread, with the session's own timestamps.

## Directory

- [`scripts/`](../scripts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ENGINE_DB`](#interface-ENGINE_DB) | constant | ×0 | ×0 |  | `scripts/import_all_sessions.py:54` |
| [`ENGINE_PORT`](#interface-ENGINE_PORT) | constant | ×0 | ×0 |  | `scripts/import_all_sessions.py:56` |
| [`FACTORY_REGISTRY`](#interface-FACTORY_REGISTRY) | constant | ×0 | ×0 |  | `scripts/import_all_sessions.py:55` |
| [`dedupe`](#interface-dedupe) | function | ×0 | ×0 |  | `scripts/import_all_sessions.py:95-108` |
| [`engine_owned_files`](#interface-engine_owned_files) | function | ×0 | ×0 | Each session file an engine thread runs on, resolved, with the thread's id. | `scripts/import_all_sessions.py:64-73` |
| [`factory_sessions`](#interface-factory_sessions) | function | ×0 | ×0 | Each existing factory session file with its latest registry record (role, caller). | `scripts/import_all_sessions.py:135-152` |
| [`import_all`](#interface-import_all) | function | ×0 | ×0 |  | `scripts/import_all_sessions.py:111-132` |
| [`import_factory`](#interface-import_factory) | function | ×0 | ×0 |  | `scripts/import_all_sessions.py:155-176` |
| [`live_and_continued`](#interface-live_and_continued) | function | ×0 | ×0 | The engine's undeleted threads, and the threads with at least one run (continued in the engine). | `scripts/import_all_sessions.py:76-82` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `scripts/import_all_sessions.py:235-258` |
| [`recorded_imports`](#interface-recorded_imports) | function | ×0 | ×0 |  | `scripts/import_all_sessions.py:85-92` |
| [`set_times`](#interface-set_times) | function | ×0 | ×0 |  | `scripts/import_all_sessions.py:208-232` |

<a id="interface-ENGINE_DB"></a>

**`ENGINE_DB`** · `scripts/import_all_sessions.py:54` · constant · ×0 files · ×0 uses

```python
ENGINE_DB
```

<a id="interface-ENGINE_PORT"></a>

**`ENGINE_PORT`** · `scripts/import_all_sessions.py:56` · constant · ×0 files · ×0 uses

```python
ENGINE_PORT
```

<a id="interface-FACTORY_REGISTRY"></a>

**`FACTORY_REGISTRY`** · `scripts/import_all_sessions.py:55` · constant · ×0 files · ×0 uses

```python
FACTORY_REGISTRY
```

<a id="interface-dedupe"></a>

**`dedupe`** · `scripts/import_all_sessions.py:95-108` · function · ×0 files · ×0 uses

```python
async def dedupe(pool: ConnectionPool[Any], owners: ThreadOwners, user_id: UUID, db: Path, *, apply: bool) -> None
```

<a id="interface-engine_owned_files"></a>

**`engine_owned_files`** · `scripts/import_all_sessions.py:64-73` · function · ×0 files · ×0 uses

```python
def engine_owned_files(db: Path) -> dict[Path, str]
```

Each session file an engine thread runs on, resolved, with the thread's id.

<a id="interface-factory_sessions"></a>

**`factory_sessions`** · `scripts/import_all_sessions.py:135-152` · function · ×0 files · ×0 uses

```python
def factory_sessions(registry: Path) -> dict[Path, dict[str, Any]]
```

Each existing factory session file with its latest registry record (role, caller).

<a id="interface-import_all"></a>

**`import_all`** · `scripts/import_all_sessions.py:111-132` · function · ×0 files · ×0 uses

```python
async def import_all(pool: ConnectionPool[Any], owners: ThreadOwners, user_id: UUID, db: Path, *, apply: bool) -> None
```

<a id="interface-import_factory"></a>

**`import_factory`** · `scripts/import_all_sessions.py:155-176` · function · ×0 files · ×0 uses

```python
async def import_factory(owners: ThreadOwners, imports: ThreadImports, *, limit: int | None, apply: bool) -> None
```

<a id="interface-live_and_continued"></a>

**`live_and_continued`** · `scripts/import_all_sessions.py:76-82` · function · ×0 files · ×0 uses

```python
def live_and_continued(db: Path) -> tuple[set[str], set[str]]
```

The engine's undeleted threads, and the threads with at least one run (continued in the engine).

<a id="interface-main"></a>

**`main`** · `scripts/import_all_sessions.py:235-258` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-recorded_imports"></a>

**`recorded_imports`** · `scripts/import_all_sessions.py:85-92` · function · ×0 files · ×0 uses

```python
def recorded_imports(pool: ConnectionPool[Any], user_id: UUID) -> list[tuple[str, Path, bool]]
```

<a id="interface-set_times"></a>

**`set_times`** · `scripts/import_all_sessions.py:208-232` · function · ×0 files · ×0 uses

```python
def set_times(pool: ConnectionPool[Any], user_id: UUID, db: Path, *, apply: bool) -> None
```
