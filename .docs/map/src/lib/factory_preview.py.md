# `src/lib/factory_preview.py`

Starts and checks previews of a factory task's code and of the commit a wave's final review looks at.
Entry: Review preview command the factory runs: python -m lib.factory_preview review-start|review-stop

A preview lets the owner or a reviewer open a task's version of the app in the browser, before or after it is merged. It exports the code into a folder of its own and runs there what the repository's factory.yaml describes, on the machinery all previews share. The factory runs the same file as a command for the review preview of a wave.

Consumes:
- The shared preview machinery for configuration, ports, processes, databases, state, locks and stopping
- The export of a task's code, or of the commit a worktree has checked out
- review_preview.ready_timeout_s of factory.yaml, how long the factory waits for a review preview

Provides:
- Task previews whose start answers starting once the export, the setup commands and the process starts are done, without waiting until they serve, and which are then polled until ready or failed
- Review previews that block until they serve, print one URL and leave nothing behind on failure, unless their database cannot be dropped

Invariants:
- Nothing runs in or writes to the task's worktree, which the factory may hand to another task
- A task's preview has the task's id as state key, a review's the prefix review- before the wave's id

State:
- The exported checkout in the preview's state directory

Facts:
- Previews the backend starts outlive its reload, but not a stop or restart of the backend service: they get a session of their own and no systemd scope, so they stay in the service's cgroup; review previews are started by the factory's runner, which has a scope of its own where a systemd user manager runs
- No code here ends a preview but an explicit stop, a start that fails (a review start also when it is not ready in time) or a start that replaces it; `preview_cleanup.py` stops previews of removed tasks and task and review previews over 12 hours old
- A task start keeps a preview that is starting or ready; a review start always replaces the running one
- A review start stops waiting for readiness 15 seconds before the factory's own timeout would end, counted from after the export, so its teardown can still finish; time spent on the lock and the export is not counted, a running setup command is not cut short, and without review_preview.ready_timeout_s the preview section's own timeout holds
- Setup commands run while the preview's own lock is held, up to 300 seconds each, so only starts and stops of that preview wait

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/factory_task_code.py`](factory_task_code.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/preview_runtime.py`](preview_runtime.py.md)

## Imported by

- [`src/backend/routes/factory_preview.py`](../backend/routes/factory_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_preview`](#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/factory_preview.py:162-171` |
| [`start_preview`](#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/factory_preview.py:60-77` |
| [`REVIEW_POLL_SECONDS`](#interface-REVIEW_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:57` |
| [`REVIEW_TEARDOWN_SECONDS`](#interface-REVIEW_TEARDOWN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:56` |
| [`start_review_preview`](#interface-start_review_preview) | function | ×0 | ×0 | Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL. | `src/lib/factory_preview.py:80-103` |
| [`stop_review_preview`](#interface-stop_review_preview) | function | ×0 | ×0 | End the review preview of *task_id* like `stop_preview`; nothing to stop is fine. | `src/lib/factory_preview.py:106-108` |

<a id="interface-get_preview"></a>

**`get_preview`** · `src/lib/factory_preview.py:162-171` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

<a id="interface-start_preview"></a>

**`start_preview`** · `src/lib/factory_preview.py:60-77` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
the database, a setup command or a process fails.

<a id="interface-REVIEW_POLL_SECONDS"></a>

**`REVIEW_POLL_SECONDS`** · `src/lib/factory_preview.py:57` · constant · ×0 files · ×0 uses

```python
REVIEW_POLL_SECONDS
```

<a id="interface-REVIEW_TEARDOWN_SECONDS"></a>

**`REVIEW_TEARDOWN_SECONDS`** · `src/lib/factory_preview.py:56` · constant · ×0 files · ×0 uses

```python
REVIEW_TEARDOWN_SECONDS
```

<a id="interface-start_review_preview"></a>

**`start_review_preview`** · `src/lib/factory_preview.py:80-103` · function · ×0 files · ×0 uses

```python
def start_review_preview(task_id: str, worktree: Path) -> str
```

Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL.

- Runs the `preview` section's processes and its `review_gate`; the URL is the section's `url` on that gate
- A review preview of the task that runs already is replaced: the reviewed commit may have moved
- Gives up `REVIEW_TEARDOWN_SECONDS` before `review_preview.ready_timeout_s`, else after the section's own timeout
- `PreviewError` when it fails or is not ready in time, `PreviewNotConfigured` without a `preview` section; nothing
  of it is left then

<a id="interface-stop_review_preview"></a>

**`stop_review_preview`** · `src/lib/factory_preview.py:106-108` · function · ×0 files · ×0 uses

```python
def stop_review_preview(task_id: str) -> None
```

End the review preview of *task_id* like `stop_preview`; nothing to stop is fine.
