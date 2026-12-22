# `packages/agent-factory/src/base/engine.ts`

The t3 engine of this process, through `harness-bridge/t3` only: no t3 type reaches the factory.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentEngine`](#interface-agentEngine) | function | ×6 | ×7 | The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached. | `packages/agent-factory/src/base/engine.ts:23-30` |
| [`connectEngine`](#interface-connectEngine) | function | ×2 | ×2 | The engine of this process; null when it is not configured or cannot be reached. | `packages/agent-factory/src/base/engine.ts:39-49` |

<a id="interface-agentEngine"></a>

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:23-30` · function · ×6 files · ×7 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:39-49` · function · ×2 files · ×2 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it is not configured or cannot be reached.
