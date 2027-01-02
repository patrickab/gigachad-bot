# `src/lib/foundation/heavy_jobs.py`

Runs PDF parsing as separate processes in their own Python environment.

Consumes:
- The programs in `src/heavy_jobs/` and its uv environment

Provides:
- Run a program with cancellation at shutdown, and why no job can start now

Facts:
- The environment of the main checkout is used when this checkout has none
- A missing or outdated environment raises an error with the install command; nothing installs it here

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/git.py`](git.py.md)
- [`src/lib/foundation/process_owner.py`](process_owner.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/extract_queue.py`](../content/extract_queue.py.md)
- [`src/lib/content/mineru.py`](../content/mineru.py.md)
- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAIN_CHECKOUT_VARIABLE`](#interface-MAIN_CHECKOUT_VARIABLE) | constant | ×2 | ×2 |  | `src/lib/foundation/heavy_jobs.py:27` |
| [`HeavyJobsEnvironmentError`](#interface-HeavyJobsEnvironmentError) | class | ×1 | ×1 | The environment of the heavy jobs is missing or outdated, the message says how to install it. | `src/lib/foundation/heavy_jobs.py:38-39` |
| [`cancel_jobs`](#interface-cancel_jobs) | function | ×1 | ×1 | Stop every running job and refuse new ones until `reset_cancel`. | `src/lib/foundation/heavy_jobs.py:54-59` |
| [`reset_cancel`](#interface-reset_cancel) | function | ×1 | ×1 |  | `src/lib/foundation/heavy_jobs.py:62-63` |
| [`run_heavy_job`](#interface-run_heavy_job) | function | ×1 | ×1 | Run *program* of `src/heavy_jobs/`, `HeavyJobFailedError` when it fails or does not write the file *result*. | `src/lib/foundation/heavy_jobs.py:125-162` |
| [`should_cancel`](#interface-should_cancel) | function | ×1 | ×1 | Whether `cancel_jobs` ran and no `reset_cancel` since. | `src/lib/foundation/heavy_jobs.py:66-68` |
| [`CHECKOUT`](#interface-CHECKOUT) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:23` |
| [`HeavyJobFailedError`](#interface-HeavyJobFailedError) | class | ×0 | ×0 | A program failed or left no result, the message ends with the end of its *output*. | `src/lib/foundation/heavy_jobs.py:42-46` |
| [`INSTALL_COMMAND`](#interface-INSTALL_COMMAND) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:25` |
| [`PROJECT`](#interface-PROJECT) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:24` |
| [`environment_error`](#interface-environment_error) | function | ×0 | ×0 | What keeps a job from starting now. None also while an install is under way, for which a job waits. | `src/lib/foundation/heavy_jobs.py:114-122` |
| [`heavy_jobs_python`](#interface-heavy_jobs_python) | function | ×0 | ×0 | The Python that runs the heavy jobs, `HeavyJobsEnvironmentError` without a current environment. | `src/lib/foundation/heavy_jobs.py:97-111` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/foundation/heavy_jobs.py:21` |

<a id="interface-MAIN_CHECKOUT_VARIABLE"></a>

**`MAIN_CHECKOUT_VARIABLE`** · `src/lib/foundation/heavy_jobs.py:27` · constant · ×2 files · ×2 uses

```python
MAIN_CHECKOUT_VARIABLE
```

<a id="interface-HeavyJobsEnvironmentError"></a>

**`HeavyJobsEnvironmentError`** · `src/lib/foundation/heavy_jobs.py:38-39` · class · ×1 files · ×1 uses

```python
class HeavyJobsEnvironmentError(RuntimeError)
```

The environment of the heavy jobs is missing or outdated, the message says how to install it.

<a id="interface-cancel_jobs"></a>

**`cancel_jobs`** · `src/lib/foundation/heavy_jobs.py:54-59` · function · ×1 files · ×1 uses

```python
def cancel_jobs() -> None
```

Stop every running job and refuse new ones until `reset_cancel`.

<a id="interface-reset_cancel"></a>

**`reset_cancel`** · `src/lib/foundation/heavy_jobs.py:62-63` · function · ×1 files · ×1 uses

```python
def reset_cancel() -> None
```

<a id="interface-run_heavy_job"></a>

**`run_heavy_job`** · `src/lib/foundation/heavy_jobs.py:125-162` · function · ×1 files · ×1 uses

```python
async def run_heavy_job(
    program: str,
    *arguments: str,
    result: Path,
    timeout_seconds: float | None = None,
) -> None
```

Run *program* of `src/heavy_jobs/`, `HeavyJobFailedError` when it fails or does not write the file *result*.

The program and what it started end with the call, also when that is cancelled.

<a id="interface-should_cancel"></a>

**`should_cancel`** · `src/lib/foundation/heavy_jobs.py:66-68` · function · ×1 files · ×1 uses

```python
def should_cancel() -> bool
```

Whether `cancel_jobs` ran and no `reset_cancel` since.

<a id="interface-CHECKOUT"></a>

**`CHECKOUT`** · `src/lib/foundation/heavy_jobs.py:23` · constant · ×0 files · ×0 uses

```python
CHECKOUT
```

<a id="interface-HeavyJobFailedError"></a>

**`HeavyJobFailedError`** · `src/lib/foundation/heavy_jobs.py:42-46` · class · ×0 files · ×0 uses

```python
class HeavyJobFailedError(RuntimeError)
```

A program failed or left no result, the message ends with the end of its *output*.

<a id="interface-INSTALL_COMMAND"></a>

**`INSTALL_COMMAND`** · `src/lib/foundation/heavy_jobs.py:25` · constant · ×0 files · ×0 uses

```python
INSTALL_COMMAND
```

<a id="interface-PROJECT"></a>

**`PROJECT`** · `src/lib/foundation/heavy_jobs.py:24` · constant · ×0 files · ×0 uses

```python
PROJECT
```

<a id="interface-environment_error"></a>

**`environment_error`** · `src/lib/foundation/heavy_jobs.py:114-122` · function · ×0 files · ×0 uses

```python
def environment_error() -> HeavyJobsEnvironmentError | None
```

What keeps a job from starting now. None also while an install is under way, for which a job waits.

<a id="interface-heavy_jobs_python"></a>

**`heavy_jobs_python`** · `src/lib/foundation/heavy_jobs.py:97-111` · function · ×0 files · ×0 uses

```python
def heavy_jobs_python(check_timeout_seconds: float | None = None) -> Path
```

The Python that runs the heavy jobs, `HeavyJobsEnvironmentError` without a current environment.

<a id="interface-log"></a>

**`log`** · `src/lib/foundation/heavy_jobs.py:21` · constant · ×0 files · ×0 uses

```python
log
```
