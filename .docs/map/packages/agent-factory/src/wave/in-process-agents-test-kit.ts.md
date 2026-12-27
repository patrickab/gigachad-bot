# `packages/agent-factory/src/wave/in-process-agents-test-kit.ts`

Test helper that plays the factory's read-only agents as threads on a stand-in engine in the test process.

It plays a reviewer, an orchestrator, an architect and a planner. A real engine and tool server cost test time that a test about the factory's behaviour does not need. Only the engine and the tool server's grants are stood in, so the factory's own launch of an agent, its records and its handoff run for real.

Consumes:
- harness-bridge's Engine interface, as far as a read-only role child and the thread views call it
- The knobs and the note log of the core test kit
- The real effects of an orchestrator's closing and of contract_write: both need a plan store
- The `graph.get` and `graph.apply` actions, for the changes a played architect or planner makes

Provides:
- Scripted reviewer, orchestrator, architect and planner threads on a stand-in engine in the test process
- isolated(): one test runs its threads on a fake Pi engine with a real tool server
- unreachable(): one test gets an engine no process can reach, so a detached runner cannot start its agent
- useFakePiModels(repo): puts every model tier of a repository on the model the fake Pi engine offers
- useInProcessPools(): each test's message pools held in the test process with the real kinds of pools; useInProcessAgents() includes it

Facts:
- An isolated test's end stops the runners before the tool server: a runner still at work would start a new tool server while the old one stops
- Detached runners have no stand-in: without isolated() they fail to start their agent
- A stand-in role that gets no factory tools (the committer) is sent its turn without a thread record and fails: use isolated()
- The process's engine connection, otherwise pinned to the first engine reached, is closed at each test's start and end: a runner the last test waited out may connect again after that test's close
- A played thread calls no tool over the tool server and notes model and thinking level once, at its creation
- A played architect's or planner's graph changes go through `callAction` with the process's assignment file pointed at its thread record, so the whole test process reads as that agent meanwhile
- No wave is poked for a message that arrives in the in-process pools, as the tool server does: a test pokes it itself
- A played closing says that the plan is not complete unless `FAKE_ORCHESTRATION` says otherwise, so every handoff still wakes the orchestrator

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](contracts.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InProcessAgents`](#interface-InProcessAgents) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:61-66` |
| [`useFakePiModels`](#interface-useFakePiModels) | function | ×0 | ×0 | Commits to `repo` that every tier is the model of the engine `isolated` gives. | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:311-317` |
| [`useInProcessAgents`](#interface-useInProcessAgents) | function | ×0 | ×0 | Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else… | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:93-137` |
| [`useInProcessPools`](#interface-useInProcessPools) | function | ×0 | ×0 | Registers the hooks that hold each test's pool messages in the test process, opened at the first request. | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:69-87` |

<a id="interface-InProcessAgents"></a>

**`InProcessAgents`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:61-66` · interface · ×0 files · ×0 uses

```ts
export interface InProcessAgents
```

<a id="interface-useFakePiModels"></a>

**`useFakePiModels`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:311-317` · function · ×0 files · ×0 uses

```ts
export function useFakePiModels(repo: string): void
```

Commits to `repo` that every tier is the model of the engine `isolated` gives.

<a id="interface-useInProcessAgents"></a>

**`useInProcessAgents`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:93-137` · function · ×0 files · ×0 uses

```ts
export function useInProcessAgents(): InProcessAgents
```

Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else
the runners that wait for them never end. The stand-ins stay until the file's end, for what those runners still start.

<a id="interface-useInProcessPools"></a>

**`useInProcessPools`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:69-87` · function · ×0 files · ×0 uses

```ts
export function useInProcessPools(): void
```

Registers the hooks that hold each test's pool messages in the test process, opened at the first request.
