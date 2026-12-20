# `src/lib/factory_changes.py`

Notices that the factory's state changed on disk, for `WS /api/factory/changes` (contract pi-tab-threads).

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryChanges`](#interface-FactoryChanges) | class | ×1 | ×3 | The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop. | `src/lib/factory_changes.py:113-189` |
| [`BATCH_MS`](#interface-BATCH_MS) | constant | ×0 | ×0 |  | `src/lib/factory_changes.py:40` |
| [`FACTORY_ROOT`](#interface-FACTORY_ROOT) | constant | ×0 | ×0 |  | `src/lib/factory_changes.py:42` |
| [`MEMORY_STORE_ROOT`](#interface-MEMORY_STORE_ROOT) | constant | ×0 | ×0 |  | `src/lib/factory_changes.py:43` |
| [`RETRY_SECONDS`](#interface-RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_changes.py:38` |
| [`WINDOW_SECONDS`](#interface-WINDOW_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_changes.py:36` |
| [`WatchSet`](#interface-WatchSet) | class | ×0 | ×0 | Real paths of the folders to watch. | `src/lib/factory_changes.py:48-60` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/factory_changes.py:34` |
| [`scan`](#interface-scan) | function | ×0 | ×0 | The folders to watch now, as real paths; a missing root contributes none. | `src/lib/factory_changes.py:93-110` |

<a id="interface-FactoryChanges"></a>

**`FactoryChanges`** · `src/lib/factory_changes.py:113-189` · class · ×1 files · ×3 uses

```python
class FactoryChanges
```

The shared watch of the factory's state: `listen` registers a callback run once per notice on the event loop.

<a id="interface-BATCH_MS"></a>

**`BATCH_MS`** · `src/lib/factory_changes.py:40` · constant · ×0 files · ×0 uses

```python
BATCH_MS
```

<a id="interface-FACTORY_ROOT"></a>

**`FACTORY_ROOT`** · `src/lib/factory_changes.py:42` · constant · ×0 files · ×0 uses

```python
FACTORY_ROOT
```

<a id="interface-MEMORY_STORE_ROOT"></a>

**`MEMORY_STORE_ROOT`** · `src/lib/factory_changes.py:43` · constant · ×0 files · ×0 uses

```python
MEMORY_STORE_ROOT
```

<a id="interface-RETRY_SECONDS"></a>

**`RETRY_SECONDS`** · `src/lib/factory_changes.py:38` · constant · ×0 files · ×0 uses

```python
RETRY_SECONDS
```

<a id="interface-WINDOW_SECONDS"></a>

**`WINDOW_SECONDS`** · `src/lib/factory_changes.py:36` · constant · ×0 files · ×0 uses

```python
WINDOW_SECONDS
```

<a id="interface-WatchSet"></a>

**`WatchSet`** · `src/lib/factory_changes.py:48-60` · class · ×0 files · ×0 uses

```python
class WatchSet
```

Real paths of the folders to watch.

- `reported`: a change of a file in one of them is a notice
- `structure`: watched only to see a brainstorm log folder appear, their own changes are no notice

<a id="interface-log"></a>

**`log`** · `src/lib/factory_changes.py:34` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-scan"></a>

**`scan`** · `src/lib/factory_changes.py:93-110` · function · ×0 files · ×0 uses

```python
def scan(factory_root: Path, memory_store_root: Path) -> WatchSet
```

The folders to watch now, as real paths; a missing root contributes none.
