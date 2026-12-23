# `packages/agent-factory/src/base/engine.ts`

Connects the factory process to the machine's Pi engine, once per process, from the engine key of agents.yaml.

The single place where the factory obtains an Engine. `connectEngine` serves the tool server, supervisor wakes and transcript reads; `agentEngine` additionally requires engine.agents true and tells callers whether agents run as threads (several callers use it only as a boolean).

Consumes:
- agentConfig().engine ({agents, agentDir?, stateDir?, piCommand?}) from <factoryHome>/agents.yaml
- connectPi from harness-bridge/pi (the only engine constructor)

Provides:
- connectEngine(log): Promise<Engine|null>, cached per process once configured
- agentEngine(log): Promise<Engine|null>, null unless engine.agents is true

Invariants:
- Unconfigured is never cached: config is re-read on the next call; a configured connection (even a failed null) is cached for the process
- connectPi starts the Pi engine service of the state dir detached when none runs; that service outlives this process
- Absent agentDir/stateDir/piCommand take connectPi's defaults, which share gigachad pi-host's engine service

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
| [`agentEngine`](#interface-agentEngine) | function | ×6 | ×7 | The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached. | `packages/agent-factory/src/base/engine.ts:24-31` |
| [`connectEngine`](#interface-connectEngine) | function | ×2 | ×2 | The engine of this process; null when it is not configured or cannot be reached. | `packages/agent-factory/src/base/engine.ts:40-50` |

<a id="interface-agentEngine"></a>

**`agentEngine`** · `packages/agent-factory/src/base/engine.ts:24-31` · function · ×6 files · ×7 uses

```ts
export async function agentEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine agents run on as threads: null unless `engine.agents` is true and the engine is reached.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `packages/agent-factory/src/base/engine.ts:40-50` · function · ×2 files · ×2 uses

```ts
export function connectEngine(log: (line: string) => void): Promise<Engine | null>
```

The engine of this process; null when it is not configured or cannot be reached.
