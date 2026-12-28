# `packages/agent-factory/src/agents/agent-contexts.ts`

Records what text each agent session was given as context at launch, and how much of its first request hit the cache.

Every launch of a read-only agent and the first launch of a task's agent leave a record here, so a person or a view can later see exactly which prompt parts the agent received and how large they were; a task's later runs record none. Launchers and the agent's own Pi plugin write it; the context lookup reads it.

Consumes:
- The session's folder and id, which name the record file

Provides:
- Per launch: role, time, the full text and size of every context part, and the first answer's cache share
- The factory's single token estimate, four characters per token; no tokenizer runs

Invariants:
- The record is append-only, because the launcher and the agent's plugin write the same file from different processes
- A parts or first-answer line belongs to the latest launch before it; lines before any launch are ignored
- Only the first first-answer line after a launch counts; later ones are ignored

State:
- One JSONL file per session: `<session dir>/contexts/<session id>.jsonl`

Facts:
- The record sits in a subfolder on purpose: a `.jsonl` beside the session files would be found as a session
- A null cache share means either not answered yet or no input tokens reported

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](../actions/actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](hand-over.ts.md)
- [`packages/agent-factory/src/agents/rate-limit-wait.ts`](rate-limit-wait.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights-card.ts`](../stats/insights-card.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](../task/coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentSession`](#interface-AgentSession) | type | ×20 | ×56 | An agent's Pi session: its folder and session id. | `packages/agent-factory/src/agents/agent-contexts.ts:32` |
| [`CHARS_PER_TOKEN`](#interface-CHARS_PER_TOKEN) | constant | ×5 | ×5 | Estimated characters per token: the factory's one token estimate, no tokenizer runs. | `packages/agent-factory/src/agents/agent-contexts.ts:13` |
| [`ContextPartRecord`](#interface-ContextPartRecord) | type | ×4 | ×17 | One rendered part of an agent's first context, as the agent got it. | `packages/agent-factory/src/agents/agent-contexts.ts:16` |
| [`contextPart`](#interface-contextPart) | function | ×3 | ×8 |  | `packages/agent-factory/src/agents/agent-contexts.ts:18-20` |
| [`AgentContext`](#interface-AgentContext) | type | ×2 | ×4 | One launch of an agent session with its parts; `cacheShare` null until answered or without input tokens. | `packages/agent-factory/src/agents/agent-contexts.ts:29` |
| [`readAgentContexts`](#interface-readAgentContexts) | function | ×2 | ×3 | The session's launches in file order; lines before any launch are skipped. | `packages/agent-factory/src/agents/agent-contexts.ts:45-62` |
| [`recordContext`](#interface-recordContext) | function | ×2 | ×3 | Appends `entry` to the session's context record; append only, since launcher and plugin write from different processes. | `packages/agent-factory/src/agents/agent-contexts.ts:39-42` |
| [`ContextEntry`](#interface-ContextEntry) | type | ×0 | ×0 | A line of an agent session's context record: a launch opens, `parts` adds to it, `first_answer` gives its first… | `packages/agent-factory/src/agents/agent-contexts.ts:23-26` |

<a id="interface-AgentSession"></a>

**`AgentSession`** · `packages/agent-factory/src/agents/agent-contexts.ts:32` · type · ×20 files · ×56 uses

```ts
export type AgentSession
```

An agent's Pi session: its folder and session id.

<a id="interface-CHARS_PER_TOKEN"></a>

**`CHARS_PER_TOKEN`** · `packages/agent-factory/src/agents/agent-contexts.ts:13` · constant · ×5 files · ×5 uses

```ts
export const CHARS_PER_TOKEN
```

Estimated characters per token: the factory's one token estimate, no tokenizer runs.

<a id="interface-ContextPartRecord"></a>

**`ContextPartRecord`** · `packages/agent-factory/src/agents/agent-contexts.ts:16` · type · ×4 files · ×17 uses

```ts
export type ContextPartRecord
```

One rendered part of an agent's first context, as the agent got it.

<a id="interface-contextPart"></a>

**`contextPart`** · `packages/agent-factory/src/agents/agent-contexts.ts:18-20` · function · ×3 files · ×8 uses

```ts
export function contextPart(name: string, source: string, stable: boolean, text: string): ContextPartRecord
```

<a id="interface-AgentContext"></a>

**`AgentContext`** · `packages/agent-factory/src/agents/agent-contexts.ts:29` · type · ×2 files · ×4 uses

```ts
export type AgentContext
```

One launch of an agent session with its parts; `cacheShare` null until answered or without input tokens.

<a id="interface-readAgentContexts"></a>

**`readAgentContexts`** · `packages/agent-factory/src/agents/agent-contexts.ts:45-62` · function · ×2 files · ×3 uses

```ts
export async function readAgentContexts(session: AgentSession): Promise<AgentContext[]>
```

The session's launches in file order; lines before any launch are skipped.

<a id="interface-recordContext"></a>

**`recordContext`** · `packages/agent-factory/src/agents/agent-contexts.ts:39-42` · function · ×2 files · ×3 uses

```ts
export async function recordContext(session: AgentSession, entry: ContextEntry): Promise<void>
```

Appends `entry` to the session's context record; append only, since launcher and plugin write from different processes.

<a id="interface-ContextEntry"></a>

**`ContextEntry`** · `packages/agent-factory/src/agents/agent-contexts.ts:23-26` · type · ×0 files · ×0 uses

```ts
export type ContextEntry
```

A line of an agent session's context record: a launch opens, `parts` adds to it, `first_answer` gives its first request's cache share.
