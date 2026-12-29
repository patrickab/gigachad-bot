# `src/lib/previews`

Runs extra copies of the app: previews of factory tasks and workspaces, and warm copies that agents claim.

Changes made by agents have to be tried in a running app without touching the user's own instance. Each copy gets processes on ports of its own with a separate database and data folder, and a background sweep ends the previews nobody uses.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`__init__.py`](previews/__init__.py.md)                   | Empty file that makes the app previews folder a Python package. |
| [`app_slots.py`](previews/app_slots.py.md)                 | A pool of warm running copies of the app whose code is switched to whichever agent's worktree claims one. |
| [`factory_preview.py`](previews/factory_preview.py.md)     | Runs on-demand previews of a factory task's code and of the commit a wave's reviewer looks at. |
| [`preview_cleanup.py`](previews/preview_cleanup.py.md)     | Background sweeps that stop idle previews and drop those of ended workspaces, removed tasks or old age. |
| [`preview_plans.py`](previews/preview_plans.py.md)         | Fills a running preview with a safe copy of the owner's current plans for trying the plan views. |
| [`preview_runtime.py`](previews/preview_runtime.py.md)     | Starts and stops a preview's processes, ports, database and state, whatever kind of preview it is. |
| [`pyproject.toml`](previews/pyproject.toml.md)             | Manifest declaring the dependencies of the package that runs previews of the app. |
| [`workspace_preview.py`](previews/workspace_preview.py.md) | Runs live previews of the app out of factory workspaces, so a user or agent can see the changes there. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/factory_client/`](factory_client.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`factory/`](../../factory.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewError`](previews/preview_runtime.py.md#interface-PreviewError) | class | ×6 | ×6 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/previews/preview_runtime.py:78-79` |
| [`WorkspacePreview`](previews/workspace_preview.py.md#interface-WorkspacePreview) | class | ×2 | ×3 | A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`). | `src/lib/previews/workspace_preview.py:66-76` |
| [`COPY_ACTIONS`](previews/preview_plans.py.md#interface-COPY_ACTIONS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:41` |
| [`FACTORY_CLI`](previews/preview_plans.py.md#interface-FACTORY_CLI) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:37` |
| [`FedFolders`](previews/preview_plans.py.md#interface-FedFolders) | class | ×1 | ×2 | Where a preview keeps what it is fed. | `src/lib/previews/preview_plans.py:60-90` |
| [`NoFreePreviewPort`](previews/preview_runtime.py.md#interface-NoFreePreviewPort) | class | ×1 | ×1 | Every port of `PREVIEW_PORTS` is held or listened on. | `src/lib/previews/preview_runtime.py:82-83` |
| [`Preview`](previews/preview_runtime.py.md#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/previews/preview_runtime.py:100-105` |
| [`PreviewNotConfigured`](previews/preview_runtime.py.md#interface-PreviewNotConfigured) | class | ×1 | ×1 | The folder's `factory.yaml` has no `preview` section. | `src/lib/previews/preview_runtime.py:86-87` |
| [`StandInScope`](previews/preview_plans.py.md#interface-StandInScope) | class | ×1 | ×1 | What a stand-in shows and lets a preview change. | `src/lib/previews/preview_plans.py:94-121` |
| [`bun_program`](previews/preview_plans.py.md#interface-bun_program) | function | ×1 | ×1 | The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give. | `src/lib/previews/preview_plans.py:226-231` |
| [`get_preview`](previews/factory_preview.py.md#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/previews/factory_preview.py:146-153` |
| [`install_stand_in`](previews/preview_plans.py.md#interface-install_stand_in) | function | ×1 | ×1 | Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows. | `src/lib/previews/preview_plans.py:234-267` |
| [`remove_fed_data`](previews/preview_plans.py.md#interface-remove_fed_data) | function | ×1 | ×1 | Remove all a feeding wrote. | `src/lib/previews/preview_plans.py:176-184` |
| [`start_preview`](previews/factory_preview.py.md#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once. | `src/lib/previews/factory_preview.py:48-64` |
| [`stop_preview`](previews/preview_runtime.py.md#interface-stop_preview) | function | ×1 | ×1 | End the preview under state key *key* and remove its database and directory. Nothing to stop is fine. | `src/lib/previews/preview_runtime.py:398-415` |

**`PreviewError`** · `src/lib/previews/preview_runtime.py:78-79` · class · ×6 files · ×6 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

**`WorkspacePreview`** · `src/lib/previews/workspace_preview.py:66-76` · class · ×2 files · ×3 uses

```python
class WorkspacePreview(BaseModel)
```

A workspace's preview: where the browser frames it (`url`) and where a host process reaches it (`agent_url`).

**`COPY_ACTIONS`** · `src/lib/previews/preview_plans.py:41` · constant · ×1 files · ×1 uses

```python
COPY_ACTIONS
```

**`FACTORY_CLI`** · `src/lib/previews/preview_plans.py:37` · constant · ×1 files · ×1 uses

```python
FACTORY_CLI
```

**`FedFolders`** · `src/lib/previews/preview_plans.py:60-90` · class · ×1 files · ×2 uses

```python
class FedFolders
```

Where a preview keeps what it is fed.

**`NoFreePreviewPort`** · `src/lib/previews/preview_runtime.py:82-83` · class · ×1 files · ×1 uses

```python
class NoFreePreviewPort(PreviewError)
```

Every port of `PREVIEW_PORTS` is held or listened on.

**`Preview`** · `src/lib/previews/preview_runtime.py:100-105` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

**`PreviewNotConfigured`** · `src/lib/previews/preview_runtime.py:86-87` · class · ×1 files · ×1 uses

```python
class PreviewNotConfigured(LookupError)
```

The folder's `factory.yaml` has no `preview` section.

**`StandInScope`** · `src/lib/previews/preview_plans.py:94-121` · class · ×1 files · ×1 uses

```python
class StandInScope
```

What a stand-in shows and lets a preview change.

Attributes
----------
fed_stores : list[str]
    Memory stores of the shown plans, which `remove_fed_data` removes.
changeable_repositories : Path
    The brainstorms of the repositories below it can be changed.
workspace_folders : Path
    A thread can start in a folder below it: the stand-in answers that the repository is not registered.
thread_folder : Path
    The repository whose plans are shown.
copy_actions : tuple[str, ...]
    Actions that run with the factory home that knows no repository.
allows_approval : bool
    A plan can be approved: only where the repositories have no `factory.yaml`, for which the factory refuses its start.
notice : str
    Why every other change is refused, as the user reads it.

**`bun_program`** · `src/lib/previews/preview_plans.py:226-231` · function · ×1 files · ×1 uses

```python
def bun_program(path: str) -> str
```

The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give.

**`get_preview`** · `src/lib/previews/factory_preview.py:146-153` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`failed` when a process no longer runs or `ready_timeout_s` passed without all of them answering.

**`install_stand_in`** · `src/lib/previews/preview_plans.py:234-267` · function · ×1 files · ×1 uses

```python
def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None
```

Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows.

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:176-184` · function · ×1 files · ×1 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote.

**`start_preview`** · `src/lib/previews/factory_preview.py:48-64` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once.

A preview that already starts or serves is answered as it is, a failed one is started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when anything else keeps it from starting.

**`stop_preview`** · `src/lib/previews/preview_runtime.py:398-415` · function · ×1 files · ×1 uses

```python
def stop_preview(key: str) -> None
```

End the preview under state key *key* and remove its database and directory. Nothing to stop is fine.

- One whose state cannot be read is removed too; its processes end only by themselves, the log names their pids
- `PreviewError` when the database cannot be dropped: the state stays for another try
