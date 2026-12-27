# `src/lib/foundation/heavy_jobs.py`

Runs PDF parsing and deep research as separate processes in their own Python environment.

Consumes:
- The programs in `src/heavy_jobs/` and its uv environment

Provides:
- Run a program with cancellation at shutdown, and why no job can start now

Facts:
- The environment of the main checkout is used when this checkout has none

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/git.py`](git.py.md)
- [`src/lib/foundation/process_owner.py`](process_owner.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/assistant/legacy/deep_research.py`](../assistant/legacy/deep_research.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/extract_queue.py`](../content/extract_queue.py.md)
- [`src/lib/content/mineru.py`](../content/mineru.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run_heavy_job`](#interface-run_heavy_job) | function | ×2 | ×2 | Run *program* of `src/heavy_jobs/`, which writes the file *result*; raises `HeavyJobFailedError` when it does not. | `src/lib/foundation/heavy_jobs.py:135-174` |
| [`HeavyJobFailedError`](#interface-HeavyJobFailedError) | class | ×1 | ×1 | A program failed or left no result, the message ends with the end of its *output*. | `src/lib/foundation/heavy_jobs.py:51-56` |
| [`HeavyJobsEnvironmentError`](#interface-HeavyJobsEnvironmentError) | class | ×1 | ×1 | The environment of the heavy jobs is missing or outdated, the message says how to install it. | `src/lib/foundation/heavy_jobs.py:47-48` |
| [`MAIN_CHECKOUT_VARIABLE`](#interface-MAIN_CHECKOUT_VARIABLE) | constant | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:36` |
| [`cancel_jobs`](#interface-cancel_jobs) | function | ×1 | ×1 | Stop every running job and refuse new ones until `reset_cancel`. | `src/lib/foundation/heavy_jobs.py:64-69` |
| [`reset_cancel`](#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:72-73` |
| [`should_cancel`](#interface-should_cancel) | function | ×1 | ×1 | True once shutdown has requested cancellation of running jobs. | `src/lib/foundation/heavy_jobs.py:76-78` |
| [`CHECKOUT`](#interface-CHECKOUT) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:33` |
| [`INSTALL_COMMAND`](#interface-INSTALL_COMMAND) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:35` |
| [`PROJECT`](#interface-PROJECT) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:34` |
| [`environment_error`](#interface-environment_error) | function | ×0 | ×0 | What keeps a job from starting now. None also while an install is under way: a job started now waits for it. | `src/lib/foundation/heavy_jobs.py:124-132` |
| [`heavy_jobs_python`](#interface-heavy_jobs_python) | function | ×0 | ×0 | The Python of the environment the heavy jobs run in, raises `HeavyJobsEnvironmentError` without a current one. | `src/lib/foundation/heavy_jobs.py:107-121` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:31` |

<a id="interface-run_heavy_job"></a>

**`run_heavy_job`** · `src/lib/foundation/heavy_jobs.py:135-174` · function · ×2 files · ×2 uses

```python
async def run_heavy_job(
    program: str,
    *arguments: str,
    result: Path,
    standard_input: str = "",
    variables: Mapping[str, str] | None = None,
    timeout_seconds: float | None = None,
) -> None
```

Run *program* of `src/heavy_jobs/`, which writes the file *result*; raises `HeavyJobFailedError` when it does not.

*variables* reach this process alone, on top of the backend's environment.

<a id="interface-HeavyJobFailedError"></a>

**`HeavyJobFailedError`** · `src/lib/foundation/heavy_jobs.py:51-56` · class · ×1 files · ×1 uses

```python
class HeavyJobFailedError(RuntimeError)
```

A program failed or left no result, the message ends with the end of its *output*.

<a id="interface-HeavyJobsEnvironmentError"></a>

**`HeavyJobsEnvironmentError`** · `src/lib/foundation/heavy_jobs.py:47-48` · class · ×1 files · ×1 uses

```python
class HeavyJobsEnvironmentError(RuntimeError)
```

The environment of the heavy jobs is missing or outdated, the message says how to install it.

<a id="interface-MAIN_CHECKOUT_VARIABLE"></a>

**`MAIN_CHECKOUT_VARIABLE`** · `src/lib/foundation/heavy_jobs.py:36` · constant · ×1 files · ×1 uses

```python
MAIN_CHECKOUT_VARIABLE
```

<a id="interface-cancel_jobs"></a>

**`cancel_jobs`** · `src/lib/foundation/heavy_jobs.py:64-69` · function · ×1 files · ×1 uses

```python
def cancel_jobs() -> None
```

Stop every running job and refuse new ones until `reset_cancel`.

<a id="interface-reset_cancel"></a>

**`reset_cancel`** · `src/lib/foundation/heavy_jobs.py:72-73` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

<a id="interface-should_cancel"></a>

**`should_cancel`** · `src/lib/foundation/heavy_jobs.py:76-78` · function · ×1 files · ×1 uses

```python
def should_cancel() -> bool
```

True once shutdown has requested cancellation of running jobs.

<a id="interface-CHECKOUT"></a>

**`CHECKOUT`** · `src/lib/foundation/heavy_jobs.py:33` · constant · ×0 files · ×0 uses

```python
CHECKOUT
```

<a id="interface-INSTALL_COMMAND"></a>

**`INSTALL_COMMAND`** · `src/lib/foundation/heavy_jobs.py:35` · constant · ×0 files · ×0 uses

```python
INSTALL_COMMAND
```

<a id="interface-PROJECT"></a>

**`PROJECT`** · `src/lib/foundation/heavy_jobs.py:34` · constant · ×0 files · ×0 uses

```python
PROJECT
```

<a id="interface-environment_error"></a>

**`environment_error`** · `src/lib/foundation/heavy_jobs.py:124-132` · function · ×0 files · ×0 uses

```python
def environment_error() -> HeavyJobsEnvironmentError | None
```

What keeps a job from starting now. None also while an install is under way: a job started now waits for it.

<a id="interface-heavy_jobs_python"></a>

**`heavy_jobs_python`** · `src/lib/foundation/heavy_jobs.py:107-121` · function · ×0 files · ×0 uses

```python
def heavy_jobs_python(check_timeout_seconds: float | None = None) -> Path
```

The Python of the environment the heavy jobs run in, raises `HeavyJobsEnvironmentError` without a current one.

<a id="interface-log"></a>

**`log`** · `src/lib/foundation/heavy_jobs.py:31` · constant · ×0 files · ×0 uses

```python
log
```
