# `packages/agent-factory/src/stats/cold-resumes.ts`

Finds and logs agent requests sent after the model's prompt cache expired, with what the lost cache cost.

A cold resume is a request that comes so late that the provider has dropped the cached conversation and it is paid for again. The scan runs when a plan's report is written, over every agent session of the plan, and keeps the results in the plan's store with the reason the session was idle.

Consumes:
- Session entries of the plan's own agents, its waves' and their started tasks', from session files and engine threads alike
- Agent records, for each session's role
- The wave's event log, to tell which kind of turn an orchestrator was resumed for

Provides:
- One logged item per cold resume with idle time, rewritten tokens, extra cost and cause

Invariants:
- An item's key is session id plus entry id, so repeated scans add each resume once
- The assumed cache lifetime follows the retention the factory sets for agents in pi-slot hosts: 5 minutes short, 60 minutes long; engine threads are judged by the same lifetime, though the factory sets no retention for them

State:
- `run/cold-resumes.jsonl` in the plan's memory store

Facts:
- A request is cold only when idle longer than the lifetime, after a call of the same model since the last compaction, and when it read less from the cache than was cached
- Idle time runs from the previous call of the same model to the entry just before the request, not to the request's answer; an engine thread's turn counts as one call at its first answer, so the turn's own working time counts as idle
- Usage entries that are no message keep the cache warm but never count as resumes themselves
- Extra cost is the tokens missed in the cache times the difference between the uncached rate and the cache read rate
- The rates need costs split by kind, and a missing split counts as 0: engine threads report only a total, so their extra cost comes out as 0
- A request right after a tool result is always put down to waiting for the tool, whatever the role

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/plan-report.ts`](plan-report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ColdResumeItem`](#interface-ColdResumeItem) | type | ×1 | ×1 |  | `packages/agent-factory/src/stats/cold-resumes.ts:128` |
| [`readColdResumes`](#interface-readColdResumes) | function | ×1 | ×2 | The plan's cold resumes in the order added; none without a log. | `packages/agent-factory/src/stats/cold-resumes.ts:176-178` |
| [`recordColdResumes`](#interface-recordColdResumes) | function | ×1 | ×1 | Appends the cold resumes of every session of the plan `store` that its log does not hold yet. | `packages/agent-factory/src/stats/cold-resumes.ts:154-173` |
| [`ColdResume`](#interface-ColdResume) | interface | ×0 | ×0 |  | `packages/agent-factory/src/stats/cold-resumes.ts:25-35` |
| [`coldResumes`](#interface-coldResumes) | function | ×0 | ×0 | The cold resumes among the requests of one session file's entries, in file order; `waveEvents`: the log of the… | `packages/agent-factory/src/stats/cold-resumes.ts:73-105` |

<a id="interface-ColdResumeItem"></a>

**`ColdResumeItem`** · `packages/agent-factory/src/stats/cold-resumes.ts:128` · type · ×1 files · ×1 uses

```ts
export type ColdResumeItem
```

<a id="interface-readColdResumes"></a>

**`readColdResumes`** · `packages/agent-factory/src/stats/cold-resumes.ts:176-178` · function · ×1 files · ×2 uses

```ts
export async function readColdResumes(store: string): Promise<ColdResumeItem[]>
```

The plan's cold resumes in the order added; none without a log.

<a id="interface-recordColdResumes"></a>

**`recordColdResumes`** · `packages/agent-factory/src/stats/cold-resumes.ts:154-173` · function · ×1 files · ×1 uses

```ts
export async function recordColdResumes(store: string, waves: readonly WaveFile[]): Promise<void>
```

Appends the cold resumes of every session of the plan `store` that its log does not hold yet.

<a id="interface-ColdResume"></a>

**`ColdResume`** · `packages/agent-factory/src/stats/cold-resumes.ts:25-35` · interface · ×0 files · ×0 uses

```ts
export interface ColdResume
```

<a id="interface-coldResumes"></a>

**`coldResumes`** · `packages/agent-factory/src/stats/cold-resumes.ts:73-105` · function · ×0 files · ×0 uses

```ts
export function coldResumes(entries: readonly Entry[], role: AgentRole, waveEvents: readonly WaveEvent[]): ColdResume[]
```

The cold resumes among the requests of one session file's entries, in file order; `waveEvents`: the log of the session's wave (none outside one).
