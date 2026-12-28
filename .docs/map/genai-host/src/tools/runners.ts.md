# `genai-host/src/tools/runners.ts`

The agent tools that reserve a place for a job on one of the user's machines and tell the agent how to run it there.

Consumes:
- The backend's POST /runners
- scripts/machine-job.sh

Provides:
- `request_gpu_runner`, `request_cpu_runner` and `request_ci_runner`

Invariants:
- `RunnerRequest` must match what src/lib/machine_sync/machines.py reads
- The answer names commands of scripts/machine-job.sh, which the agent runs in the `terminal` tool

Facts:
- No tool releases a reservation: the session ends with its job, an idle one by itself

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runnerTools`](#interface-runnerTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/runners.ts:34-41` |
| [`Runner`](#interface-Runner) | type | ×0 | ×0 | The reserved session on a machine; `ssh` is null for the machine gigachad runs on. | `genai-host/src/tools/runners.ts:17-24` |
| [`RunnerRequest`](#interface-RunnerRequest) | type | ×0 | ×0 | What a job needs, as the backend's `lib/machine_sync/machines.py` reads it; `machine` names one instead of the best. | `genai-host/src/tools/runners.ts:14` |

<a id="interface-runnerTools"></a>

**`runnerTools`** · `genai-host/src/tools/runners.ts:34-41` · constant · ×1 files · ×1 uses

```ts
export const runnerTools: ToolFactory
```

<a id="interface-Runner"></a>

**`Runner`** · `genai-host/src/tools/runners.ts:17-24` · type · ×0 files · ×0 uses

```ts
export type Runner
```

The reserved session on a machine; `ssh` is null for the machine gigachad runs on.

<a id="interface-RunnerRequest"></a>

**`RunnerRequest`** · `genai-host/src/tools/runners.ts:14` · type · ×0 files · ×0 uses

```ts
export type RunnerRequest
```

What a job needs, as the backend's `lib/machine_sync/machines.py` reads it; `machine` names one instead of the best.
