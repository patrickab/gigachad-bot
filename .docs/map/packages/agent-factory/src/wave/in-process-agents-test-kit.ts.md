# `packages/agent-factory/src/wave/in-process-agents-test-kit.ts`

Test helper that plays a wave's reviewer and orchestrator inside the test process instead of real Pi hosts.

Starting a Pi host costs test time that a test about wave behaviour does not need. It replaces only the start of an agent in a slot's host, so the rest of the launch stays real.

Consumes:
- The Pi host's `startAgent`, which it replaces
- The fake Pi's notes and knobs of the core test kit

Provides:
- Scripted reviewer and orchestrator runs, with a switch back to the real host for one test

Facts:
- It plays Pi-way agents only, and only those started in the test process: a detached wave runner starts real hosts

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
