# `src/lib/previews`

Runs extra copies of the app: previews of factory tasks and workspaces, and warm copies that agents claim.

Changes made by agents have to be tried in a running app without touching the user's own instance. Each copy gets processes on ports of its own with a separate database and data folder, and a background sweep ends the previews nobody uses.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`__init__.py`](previews/__init__.py.md)                   | ? |
| [`app_slots.py`](previews/app_slots.py.md)                 | A pool of warm running copies of the app whose code is switched to whichever agent's worktree claims one. |
| [`factory_preview.py`](previews/factory_preview.py.md)     | On-demand previews of a factory task's code and of the commit a wave's review looks at, on… |
| [`preview_cleanup.py`](previews/preview_cleanup.py.md)     | Background sweeps that stop idle previews and drop those of ended workspaces, removed tasks or old age. |
| [`preview_plans.py`](previews/preview_plans.py.md)         | Feed a running preview with the owner's present plans, so that the plan graph is judged in the real app. |
| [`preview_runtime.py`](previews/preview_runtime.py.md)     | The machinery every kind of preview runs on: processes on loopback ports with a database and a data folder of their own. |
| [`pyproject.toml`](previews/pyproject.toml.md)             | ? |
| [`workspace_preview.py`](previews/workspace_preview.py.md) | Runs live previews of the app out of factory workspaces, so a user or agent can see the changes there. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/factory_client/`](factory_client.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewError`](previews/preview_runtime.py.md#interface-PreviewError) | class | ×6 | ×6 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/previews/preview_runtime.py:101-102` |
| [`WorkspacePreview`](previews/workspace_preview.py.md#interface-WorkspacePreview) | class | ×2 | ×3 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/previews/workspace_preview.py:92-103` |
| [`NoFreePreviewPort`](previews/preview_runtime.py.md#interface-NoFreePreviewPort) | class | ×1 | ×1 | Every port of `PREVIEW_PORTS` is held or listened on. | `src/lib/previews/preview_runtime.py:105-106` |
| [`Preview`](previews/preview_runtime.py.md#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/previews/preview_runtime.py:123-128` |
| [`PreviewNotConfigured`](previews/preview_runtime.py.md#interface-PreviewNotConfigured) | class | ×1 | ×1 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/previews/preview_runtime.py:109-110` |
| [`get_preview`](previews/factory_preview.py.md#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/previews/factory_preview.py:162-171` |
| [`start_preview`](previews/factory_preview.py.md#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/previews/factory_preview.py:60-77` |
| [`stop_preview`](previews/preview_runtime.py.md#interface-stop_preview) | function | ×1 | ×1 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/previews/preview_runtime.py:433-442` |

**`PreviewError`** · `src/lib/previews/preview_runtime.py:101-102` · class · ×6 files · ×6 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

**`WorkspacePreview`** · `src/lib/previews/workspace_preview.py:92-103` · class · ×2 files · ×3 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

**`NoFreePreviewPort`** · `src/lib/previews/preview_runtime.py:105-106` · class · ×1 files · ×1 uses

```python
class NoFreePreviewPort(PreviewError)
```

Every port of `PREVIEW_PORTS` is held or listened on.

**`Preview`** · `src/lib/previews/preview_runtime.py:123-128` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

**`PreviewNotConfigured`** · `src/lib/previews/preview_runtime.py:109-110` · class · ×1 files · ×1 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

**`get_preview`** · `src/lib/previews/factory_preview.py:162-171` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

**`start_preview`** · `src/lib/previews/factory_preview.py:60-77` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
the database, a setup command or a process fails.

**`stop_preview`** · `src/lib/previews/preview_runtime.py:433-442` · function · ×1 files · ×1 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.
