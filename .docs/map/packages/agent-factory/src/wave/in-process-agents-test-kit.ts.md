# `packages/agent-factory/src/wave/in-process-agents-test-kit.ts`

Test helper that plays the factory's read-only agents as threads on a stand-in engine in the test process.

It plays a reviewer, an orchestrator and an architect. A real engine and tool server cost test time that a test about the factory's behaviour does not need. Only the engine and the tool server's grants are stood in, so the factory's own launch of an agent, its records and its handoff run for real.

Consumes:
- harness-bridge's Engine interface, as far as a read-only role child and the thread views call it
- The knobs (environment variables starting with `FACTORY_FAKE_`) and the note log of the core test kit
- The real effect of contract_write, which needs a plan store
- The real hand-over tools (such as `submit_verdict`, `rule_on_findings`, `orchestration_done`, `architect_done`), run as the played thread
- The `graph.get` and `graph.apply` actions, for the changes a played architect makes

Provides:
- Scripted reviewer, orchestrator and architect threads on a stand-in engine in the test process
- A call of a hand-over tool as a given thread's agent
- isolated(): one test runs its threads on a fake Pi engine with a real tool server, and gets that engine
- unreachable(): one test gets an engine no process can reach, so a detached runner cannot start its agent
- useFakePiModels(repo): puts every model tier of a repository on the model the fake Pi engine offers, beside further settings the test passes
- useInProcessPools(): each test's message pools held in the test process with the real kinds of pools; useInProcessAgents() includes it

Facts:
- A played verdict settles every earlier finding of its prompt, except the verdict `keep`, which finds nothing new and leaves them all open
- A played orchestrator turn on disputed findings waives or upholds each as `$FACTORY_FAKE_RULING` says and hands over nothing without it
- An isolated test's end stops the runners before the tool server: a runner still at work would start a new tool server while the old one stops
- Detached runners have no stand-in: without isolated() they fail to start their agent
- The stand-in refuses every role but reviewer, orchestrator and architect: use isolated() for the others
- The process's engine connection, otherwise pinned to the first engine reached, is closed at each test's start and end: a runner the last test waited out may connect again after that test's close
- A played thread calls no tool over the tool server (a hand-over tool is executed directly) and notes model and thinking level once, at its creation
- A played reviewer and architect answer with the final text `done`: only their tool calls hand anything over
- A played architect's graph changes go through `callAction` with the process's assignment file pointed at its thread record, so the whole test process reads as that agent meanwhile
- The stand-in gives no answer outside a conversation: its `handoff` always fails
- A played orchestrator turn without `$FACTORY_FAKE_ORCHESTRATION` hands nothing over, except a changelog turn, which hands over an empty entry and a played commit message
- A changelog turn is told apart from other orchestrator turns by the words `end the turn with wave_changelog` in its prompt: rewording the factory's prompt breaks the stand-in
- A played architect's `done` without its own `commit` hands over a played one
- No wave is poked for a message that arrives in the in-process pools, as the tool server does: a test pokes it itself
- A played closing says that the plan is not complete unless `FACTORY_FAKE_ORCHESTRATION` says otherwise

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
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
| [`FAKE_PI_MODEL_ID`](#interface-FAKE_PI_MODEL_ID) | constant | ×0 | ×0 | The model the engine `isolated` gives offers. | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:65` |
| [`InProcessAgents`](#interface-InProcessAgents) | interface | ×0 | ×0 |  | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:72-77` |
| [`callHandOverTool`](#interface-callHandOverTool) | function | ×0 | ×0 | Calls the hand-over tool `name` as the agent of `thread` does. | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:315-318` |
| [`useFakePiModels`](#interface-useFakePiModels) | function | ×0 | ×0 | Commits to `repo` that every tier is the model of the engine `isolated` gives, beside its other settings `extra`. | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:330-336` |
| [`useInProcessAgents`](#interface-useInProcessAgents) | function | ×0 | ×0 | Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else… | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:104-149` |
| [`useInProcessPools`](#interface-useInProcessPools) | function | ×0 | ×0 | Registers the hooks that hold each test's pool messages in the test process, opened at the first request. | `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:80-98` |

<a id="interface-FAKE_PI_MODEL_ID"></a>

**`FAKE_PI_MODEL_ID`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:65` · constant · ×0 files · ×0 uses

```ts
export const FAKE_PI_MODEL_ID
```

The model the engine `isolated` gives offers.

<a id="interface-InProcessAgents"></a>

**`InProcessAgents`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:72-77` · interface · ×0 files · ×0 uses

```ts
export interface InProcessAgents
```

<a id="interface-callHandOverTool"></a>

**`callHandOverTool`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:315-318` · function · ×0 files · ×0 uses

```ts
export async function callHandOverTool(name: string, thread: SessionId, workspace: string, params: Json)
```

Calls the hand-over tool `name` as the agent of `thread` does.

<a id="interface-useFakePiModels"></a>

**`useFakePiModels`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:330-336` · function · ×0 files · ×0 uses

```ts
export function useFakePiModels(repo: string, extra: StoredSettings = {}): void
```

Commits to `repo` that every tier is the model of the engine `isolated` gives, beside its other settings `extra`.

<a id="interface-useInProcessAgents"></a>

**`useInProcessAgents`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:104-149` · function · ×0 files · ×0 uses

```ts
export function useInProcessAgents(): InProcessAgents
```

Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else
the runners that wait for them never end. The stand-ins stay until the file's end, for what those runners still start.

<a id="interface-useInProcessPools"></a>

**`useInProcessPools`** · `packages/agent-factory/src/wave/in-process-agents-test-kit.ts:80-98` · function · ×0 files · ×0 uses

```ts
export function useInProcessPools(): void
```

Registers the hooks that hold each test's pool messages in the test process, opened at the first request.
