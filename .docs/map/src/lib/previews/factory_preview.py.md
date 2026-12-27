# `src/lib/previews/factory_preview.py`

Runs on-demand previews of a factory task's code and of the commit a wave's reviewer looks at.

Consumes:
- The preview runtime and an export of the task's code

Provides:
- Start and status of task previews, and start and stop of review previews

Invariants:
- Nothing runs in or writes to the task's worktree

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/lib/factory_client/factory_task_code.py`](../factory_client/factory_task_code.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/previews/preview_runtime.py`](preview_runtime.py.md)

## Imported by

- [`src/backend/routes/factory_preview.py`](../../backend/routes/factory_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_preview`](#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/previews/factory_preview.py:162-171` |
| [`start_preview`](#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/previews/factory_preview.py:60-77` |
| [`REVIEW_POLL_SECONDS`](#interface-REVIEW_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/factory_preview.py:57` |
| [`REVIEW_TEARDOWN_SECONDS`](#interface-REVIEW_TEARDOWN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/factory_preview.py:56` |
| [`start_review_preview`](#interface-start_review_preview) | function | ×0 | ×0 | Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL. | `src/lib/previews/factory_preview.py:80-103` |
| [`stop_review_preview`](#interface-stop_review_preview) | function | ×0 | ×0 | End the review preview of *task_id* like `stop_preview`; nothing to stop is fine. | `src/lib/previews/factory_preview.py:106-108` |

<a id="interface-get_preview"></a>

**`get_preview`** · `src/lib/previews/factory_preview.py:162-171` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

<a id="interface-start_preview"></a>

**`start_preview`** · `src/lib/previews/factory_preview.py:60-77` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
the database, a setup command or a process fails.

<a id="interface-REVIEW_POLL_SECONDS"></a>

**`REVIEW_POLL_SECONDS`** · `src/lib/previews/factory_preview.py:57` · constant · ×0 files · ×0 uses

```python
REVIEW_POLL_SECONDS
```

<a id="interface-REVIEW_TEARDOWN_SECONDS"></a>

**`REVIEW_TEARDOWN_SECONDS`** · `src/lib/previews/factory_preview.py:56` · constant · ×0 files · ×0 uses

```python
REVIEW_TEARDOWN_SECONDS
```

<a id="interface-start_review_preview"></a>

**`start_review_preview`** · `src/lib/previews/factory_preview.py:80-103` · function · ×0 files · ×0 uses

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

**`stop_review_preview`** · `src/lib/previews/factory_preview.py:106-108` · function · ×0 files · ×0 uses

```python
def stop_review_preview(task_id: str) -> None
```

End the review preview of *task_id* like `stop_preview`; nothing to stop is fine.
