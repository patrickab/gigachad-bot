# `src/lib/preview_cleanup.py`

Live previews nobody uses end without anyone opening their thread: a background sweep stops the idle ones…

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Imported by

- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DATABASE_PREFIX`](#interface-DATABASE_PREFIX) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:38` |
| [`OpenWorkspace`](#interface-OpenWorkspace) | class | ×0 | ×0 | An entry of `workspaces.list`, of which only the id matters here. | `src/lib/preview_cleanup.py:41-44` |
| [`OpenWorkspaces`](#interface-OpenWorkspaces) | class | ×0 | ×0 | The factory's `workspaces.list` answer; ended workspaces are left out of it. | `src/lib/preview_cleanup.py:47-50` |
| [`SWEEP_SECONDS`](#interface-SWEEP_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:37` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/preview_cleanup.py:35` |
| [`start`](#interface-start) | function | ×0 | ×0 | Stop idle previews and sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime. | `src/lib/preview_cleanup.py:124-127` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/preview_cleanup.py:130-136` |
| [`sweep`](#interface-sweep) | function | ×0 | ×0 | Drop the live previews of ended workspaces; the number dropped. One that fails is left for the next sweep. | `src/lib/preview_cleanup.py:53-67` |

<a id="interface-DATABASE_PREFIX"></a>

**`DATABASE_PREFIX`** · `src/lib/preview_cleanup.py:38` · constant · ×0 files · ×0 uses

```python
DATABASE_PREFIX
```

<a id="interface-OpenWorkspace"></a>

**`OpenWorkspace`** · `src/lib/preview_cleanup.py:41-44` · class · ×0 files · ×0 uses

```python
class OpenWorkspace(BaseModel)
```

An entry of `workspaces.list`, of which only the id matters here.

<a id="interface-OpenWorkspaces"></a>

**`OpenWorkspaces`** · `src/lib/preview_cleanup.py:47-50` · class · ×0 files · ×0 uses

```python
class OpenWorkspaces(BaseModel)
```

The factory's `workspaces.list` answer; ended workspaces are left out of it.

<a id="interface-SWEEP_SECONDS"></a>

**`SWEEP_SECONDS`** · `src/lib/preview_cleanup.py:37` · constant · ×0 files · ×0 uses

```python
SWEEP_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/preview_cleanup.py:35` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/preview_cleanup.py:124-127` · function · ×0 files · ×0 uses

```python
def start() -> None
```

Stop idle previews and sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime.

<a id="interface-stop"></a>

**`stop`** · `src/lib/preview_cleanup.py:130-136` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-sweep"></a>

**`sweep`** · `src/lib/preview_cleanup.py:53-67` · function · ×0 files · ×0 uses

```python
async def sweep() -> int
```

Drop the live previews of ended workspaces; the number dropped. One that fails is left for the next sweep.
