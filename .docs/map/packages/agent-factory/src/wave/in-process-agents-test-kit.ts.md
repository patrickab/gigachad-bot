# `packages/agent-factory/src/wave/in-process-agents-test-kit.ts`

Plays the wave's read-only agents inside the test process: a pi-slot's host and its Pi cost some 0.4 s of CPU per test,…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](../base/session-move.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InProcessAgents`](#interface-InProcessAgents) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:27-30` |
| [`useInProcessAgents`](#interface-useInProcessAgents) | function | ×0 | ×0 | Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else… | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:36-48` |

<a id="interface-InProcessAgents"></a>

**`InProcessAgents`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:27-30` · interface · ×0 files · ×0 uses

```ts
export interface InProcessAgents
```

<a id="interface-useInProcessAgents"></a>

**`useInProcessAgents`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:36-48` · function · ×0 files · ×0 uses

```ts
export function useInProcessAgents(): InProcessAgents
```

Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else
the runners that wait for them never end. The stand-in stays until the file's end, for what those runners still start.
