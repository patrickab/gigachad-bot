# `src/lib/foundation/perf.py`

Gives app code the performance recorder that lives outside `src/`.

Consumes:
- `perf/recorder.py` at the repository root

Provides:
- The recorder's names under `lib.foundation.perf`

Facts:
- It puts the repository root first on the import path, so a worktree using the main checkout's venv loads its own recorder

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imports

- [`perf/recorder.py`](../../../perf/recorder.py.md)

## Imported by

- [`src/backend/machine_samples.py`](../../backend/machine_samples.py.md)
- [`src/backend/request_records.py`](../../backend/request_records.py.md)
- [`src/backend/routes/perf.py`](../../backend/routes/perf.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/foundation/git.py`](git.py.md)
- [`src/lib/model_access/completions.py`](../model_access/completions.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/storage/postgres_pool.py`](../storage/postgres_pool.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/user_threads.py`](../threads/user_threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`record`](../../../perf/recorder.py.md#interface-record) | re-export | ×3 | ×5 | from perf/recorder.py | `src/lib/foundation/perf.py:24` |
| [`is_recording`](../../../perf/recorder.py.md#interface-is_recording) | re-export | ×2 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:21` |
| [`Action`](../../../perf/recorder.py.md#interface-Action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:12` |
| [`DetailValue`](#interface-DetailValue) | re-export | ×1 | ×12 |  | `src/lib/foundation/perf.py:11-28` |
| [`Outcome`](../../../perf/recorder.py.md#interface-Outcome) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:16` |
| [`action`](../../../perf/recorder.py.md#interface-action) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:18` |
| [`data_dir`](../../../perf/recorder.py.md#interface-data_dir) | re-export | ×1 | ×2 | from perf/recorder.py | `src/lib/foundation/perf.py:20` |
| [`start_recording`](../../../perf/recorder.py.md#interface-start_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:25` |
| [`stop_recording`](../../../perf/recorder.py.md#interface-stop_recording) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:26` |
| [`tally`](../../../perf/recorder.py.md#interface-tally) | re-export | ×1 | ×1 | from perf/recorder.py | `src/lib/foundation/perf.py:27` |
| [`Detail`](../../../perf/recorder.py.md#interface-Detail) | re-export | ×0 | ×0 | from perf/recorder.py | `src/lib/foundation/perf.py:13` |
| [`Instance`](../../../perf/recorder.py.md#interface-Instance) | re-export | ×0 | ×0 | from perf/recorder.py | `src/lib/foundation/perf.py:15` |
| [`PerfRecord`](../../../perf/recorder.py.md#interface-PerfRecord) | re-export | ×0 | ×0 | from perf/recorder.py | `src/lib/foundation/perf.py:17` |
| [`current_trace`](../../../perf/recorder.py.md#interface-current_trace) | re-export | ×0 | ×0 | from perf/recorder.py | `src/lib/foundation/perf.py:19` |
| [`measure`](../../../perf/recorder.py.md#interface-measure) | re-export | ×0 | ×0 | from perf/recorder.py | `src/lib/foundation/perf.py:22` |
| [`model_wait`](../../../perf/recorder.py.md#interface-model_wait) | re-export | ×0 | ×0 | from perf/recorder.py | `src/lib/foundation/perf.py:23` |

<a id="interface-record"></a>

**`record`** · `src/lib/foundation/perf.py:24` · re-export · ×3 files · ×5 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-record)

<a id="interface-is_recording"></a>

**`is_recording`** · `src/lib/foundation/perf.py:21` · re-export · ×2 files · ×2 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-is_recording)

<a id="interface-Action"></a>

**`Action`** · `src/lib/foundation/perf.py:12` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-Action)

<a id="interface-DetailValue"></a>

**`DetailValue`** · `src/lib/foundation/perf.py:11-28` · re-export · ×1 files · ×12 uses

<a id="interface-Outcome"></a>

**`Outcome`** · `src/lib/foundation/perf.py:16` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-Outcome)

<a id="interface-action"></a>

**`action`** · `src/lib/foundation/perf.py:18` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-action)

<a id="interface-data_dir"></a>

**`data_dir`** · `src/lib/foundation/perf.py:20` · re-export · ×1 files · ×2 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-data_dir)

<a id="interface-start_recording"></a>

**`start_recording`** · `src/lib/foundation/perf.py:25` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-start_recording)

<a id="interface-stop_recording"></a>

**`stop_recording`** · `src/lib/foundation/perf.py:26` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-stop_recording)

<a id="interface-tally"></a>

**`tally`** · `src/lib/foundation/perf.py:27` · re-export · ×1 files · ×1 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-tally)

<a id="interface-Detail"></a>

**`Detail`** · `src/lib/foundation/perf.py:13` · re-export · ×0 files · ×0 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-Detail)

<a id="interface-Instance"></a>

**`Instance`** · `src/lib/foundation/perf.py:15` · re-export · ×0 files · ×0 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-Instance)

<a id="interface-PerfRecord"></a>

**`PerfRecord`** · `src/lib/foundation/perf.py:17` · re-export · ×0 files · ×0 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-PerfRecord)

<a id="interface-current_trace"></a>

**`current_trace`** · `src/lib/foundation/perf.py:19` · re-export · ×0 files · ×0 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-current_trace)

<a id="interface-measure"></a>

**`measure`** · `src/lib/foundation/perf.py:22` · re-export · ×0 files · ×0 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-measure)

<a id="interface-model_wait"></a>

**`model_wait`** · `src/lib/foundation/perf.py:23` · re-export · ×0 files · ×0 uses

Defined in [`perf/recorder.py`](../../../perf/recorder.py.md#interface-model_wait)
