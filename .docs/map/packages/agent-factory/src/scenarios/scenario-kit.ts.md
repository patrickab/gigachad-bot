# `packages/agent-factory/src/scenarios/scenario-kit.ts`

Test kit that runs the whole factory end to end in a temporary folder, with the language model faked.

Scenario tests use real git, the real background runners and the real Pi with the factory plugin; a local server plays the model and answers from the test's script. A case runs its agents as threads of an engine and tool server of its own. Everything a case started is stopped afterwards.

Consumes:
- A real `pi` on the user's PATH
- A script that answers each model request as coder, reviewer or wave orchestrator
- The names of the hand-over contracts of `agent-definitions/contracts` and the prompt that asks for a missing hand-over, for scripted answers and to recognise the reviewer
- The wording of an orchestrating prompt and of its brief's title line, to tell which wave an orchestrator is asked about

Provides:
- A case with a registered repository, factory actions, waits bounded by the test's deadline, received notices and recorded model calls, each with the key the agent's Pi sent
- Per-case setup: the repository's `factory.yaml`, extra environment variables, the fake model's `apiKey` and a skip switch
- Ready replies for writing a file, running a command, a coder's pausing question to its supervisor, a review verdict, an orchestrator that adds one task and closes, and a reviewed wave's texts
- Shortcuts that write a brainstorm's plans and goals and find the waves and tasks made of them
- A script names tools as Pi does, and the kit translates them into what a thread is offered

Invariants:
- Waits end 45 s before the test's timeout, so the cleanup (runners, tool server, engine service) runs before the timeout cuts it off
- Scenarios wait only until the shared deadline, never for a shorter fixed time: they run beside each other, and one cold start of a runner and its `pi` passes 30 s on a busy machine
- Cleanup order: runners, the test process's engine connection, the tool server, the engine service
- The process environment is changed globally while a case runs and restored afterwards, so two cases cannot run concurrently in one process

State:
- A temporary directory per case holding home, agent settings, engine state, memory stores and repositories
- The newest 10 failed cases are kept in `~/.cache/factory-scenario-failures/`: error, notices, model calls, processes and a copy of the case's directory

Facts:
- An engine gets the extra environment variables only when the test process starts it; one a runner starts inherits the runner's filtered environment
- A coder or orchestrator whose script handed over nothing is asked for it: the kit answers with a `coder_done` holding one open point, or with `CLOSING`, and neither request reaches the script or the recorded calls
- The answer to a scripted `CLOSING` call reaches `Setup.afterTool`, which must end the turn there (`isClosingAnswer`), else the orchestrator closes again and again
- A scripted verdict is completed by the kit to settle every earlier finding its review was given, so a script cannot keep one open
- A request counts as the reviewer's when `submit_verdict` is offered to it, as the orchestrator's when `contract_write` is, else as the coder's
- A request that ends on a tool result does not reach the script and is not recorded: it is answered `done` unless the setup says otherwise
- The answer to a `submit_verdict` call is always answered `done`, without asking `Setup.afterTool`
- A question to the supervisor reaches a case's notices twice: as the pool message and as the factory's own notice; `isPoolMessage` tells them apart
- The test process keeps one engine connection, so it is closed after each case; else the next case would talk to a stopped engine
- `pi` is not taken from a version manager's shims, which choose by HOME, nor from `node_modules/.bin`, which holds the version the types are built against; loading the kit throws when no other `pi` is on PATH
- agent-worktree is taken off PATH, so worktrees are made with plain git
- Every model tier is set to the fake model in the repository's factory.yaml, since the defaults name models Pi cannot reach offline

## Directory

- [`packages/agent-factory/src/scenarios/`](../scenarios.md)

## Imports

- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](../base/base-test-kit.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/store-test-kit.ts`](../base/store-test-kit.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../../../harness-bridge/src/pi/client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CLOSING`](#interface-CLOSING) | constant | ×0 | ×0 | An orchestrator's closing of a wave of one task. | `packages/agent-factory/src/scenarios/scenario-kit.ts:158-160` |
| [`Case`](#interface-Case) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:65-81` |
| [`ModelCall`](#interface-ModelCall) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:51-59` |
| [`Reply`](#interface-Reply) | type | ×0 | ×0 | One assistant message: tool calls, or text that ends the turn. | `packages/agent-factory/src/scenarios/scenario-kit.ts:62` |
| [`Role`](#interface-Role) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:50` |
| [`Script`](#interface-Script) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:63` |
| [`Setup`](#interface-Setup) | interface | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:310-325` |
| [`ToolCall`](#interface-ToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:60` |
| [`WAVE_COMMIT_TITLE`](#interface-WAVE_COMMIT_TITLE) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:165` |
| [`WAVE_TEXTS`](#interface-WAVE_TEXTS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:166-170` |
| [`addGoal`](#interface-addGoal) | constant | ×0 | ×0 | A goal of the plan `planName` that requires its title and nothing else. | `packages/agent-factory/src/scenarios/scenario-kit.ts:269-270` |
| [`addRecord`](#interface-addRecord) | constant | ×0 | ×0 | Adds a record to the open brainstorm and returns its id. | `packages/agent-factory/src/scenarios/scenario-kit.ts:265-266` |
| [`addsOneTask`](#interface-addsOneTask) | constant | ×0 | ×0 | An orchestrator's one task of its wave; the default request is the one a scripted coder reads the title from. | `packages/agent-factory/src/scenarios/scenario-kit.ts:156` |
| [`askSupervisor`](#interface-askSupervisor) | constant | ×0 | ×0 | A question of a coder in no orchestrated wave to its supervisor that pauses the task. | `packages/agent-factory/src/scenarios/scenario-kit.ts:144` |
| [`bash`](#interface-bash) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:142` |
| [`events`](#interface-events) | constant | ×0 | ×0 | The events of `notices`: `&lt;task\|wave>:&lt;id>:&lt;event>`, each key without its count. | `packages/agent-factory/src/scenarios/scenario-kit.ts:283` |
| [`isAskedForWaveTexts`](#interface-isAskedForWaveTexts) | constant | ×0 | ×0 | Whether an orchestrator is asked for its reviewed wave's texts, which it answers outside its conversation with… | `packages/agent-factory/src/scenarios/scenario-kit.ts:164` |
| [`isClosingAnswer`](#interface-isClosingAnswer) | constant | ×0 | ×0 | Whether the tool result `prompt` answers a closing. | `packages/agent-factory/src/scenarios/scenario-kit.ts:162` |
| [`isPoolMessage`](#interface-isPoolMessage) | constant | ×0 | ×0 | Whether `notice` is a pool message; a question to the supervisor comes as one and as a notice of the factory. | `packages/agent-factory/src/scenarios/scenario-kit.ts:286` |
| [`orchestratedWaveTitle`](#interface-orchestratedWaveTitle) | function | ×0 | ×0 | The title of the wave that `prompt` asks its orchestrator to orchestrate, as the brief it names has it; undefined for… | `packages/agent-factory/src/scenarios/scenario-kit.ts:150-154` |
| [`scenario`](#interface-scenario) | function | ×0 | ×0 | A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,… | `packages/agent-factory/src/scenarios/scenario-kit.ts:331-419` |
| [`terminate`](#interface-terminate) | function | ×0 | ×0 | SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it. | `packages/agent-factory/src/scenarios/scenario-kit.ts:289-294` |
| [`verdict`](#interface-verdict) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:145-147` |
| [`waveTask`](#interface-waveTask) | constant | ×0 | ×0 | The task `key` as `waves.get` answers it; undefined while the wave has none of that key. | `packages/agent-factory/src/scenarios/scenario-kit.ts:279-280` |
| [`waveTitled`](#interface-waveTitled) | function | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:272-276` |
| [`write`](#interface-write) | constant | ×0 | ×0 |  | `packages/agent-factory/src/scenarios/scenario-kit.ts:141` |
| [`writesNamed`](#interface-writesNamed) | constant | ×0 | ×0 | The coder writes the file its request names (`WRITE &lt;path>`); the reviewer approves. | `packages/agent-factory/src/scenarios/scenario-kit.ts:173-177` |

<a id="interface-CLOSING"></a>

**`CLOSING`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:158-160` · constant · ×0 files · ×0 uses

```ts
export const CLOSING: Reply
```

An orchestrator's closing of a wave of one task.

<a id="interface-Case"></a>

**`Case`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:65-81` · interface · ×0 files · ×0 uses

```ts
export interface Case
```

<a id="interface-ModelCall"></a>

**`ModelCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:51-59` · interface · ×0 files · ×0 uses

```ts
export interface ModelCall
```

<a id="interface-Reply"></a>

**`Reply`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:62` · type · ×0 files · ×0 uses

```ts
export type Reply
```

One assistant message: tool calls, or text that ends the turn.

<a id="interface-Role"></a>

**`Role`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:50` · type · ×0 files · ×0 uses

```ts
export type Role
```

<a id="interface-Script"></a>

**`Script`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:63` · type · ×0 files · ×0 uses

```ts
export type Script
```

<a id="interface-Setup"></a>

**`Setup`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:310-325` · interface · ×0 files · ×0 uses

```ts
export interface Setup
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:60` · type · ×0 files · ×0 uses

```ts
export type ToolCall
```

<a id="interface-WAVE_COMMIT_TITLE"></a>

**`WAVE_COMMIT_TITLE`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:165` · constant · ×0 files · ×0 uses

```ts
export const WAVE_COMMIT_TITLE
```

<a id="interface-WAVE_TEXTS"></a>

**`WAVE_TEXTS`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:166-170` · constant · ×0 files · ×0 uses

```ts
export const WAVE_TEXTS: Reply
```

<a id="interface-addGoal"></a>

**`addGoal`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:269-270` · constant · ×0 files · ×0 uses

```ts
export const addGoal
```

A goal of the plan `planName` that requires its title and nothing else.

<a id="interface-addRecord"></a>

**`addRecord`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:265-266` · constant · ×0 files · ×0 uses

```ts
export const addRecord
```

Adds a record to the open brainstorm and returns its id.

<a id="interface-addsOneTask"></a>

**`addsOneTask`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:156` · constant · ×0 files · ×0 uses

```ts
export const addsOneTask
```

An orchestrator's one task of its wave; the default request is the one a scripted coder reads the title from.

<a id="interface-askSupervisor"></a>

**`askSupervisor`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:144` · constant · ×0 files · ×0 uses

```ts
export const askSupervisor
```

A question of a coder in no orchestrated wave to its supervisor that pauses the task.

<a id="interface-bash"></a>

**`bash`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:142` · constant · ×0 files · ×0 uses

```ts
export const bash
```

<a id="interface-events"></a>

**`events`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:283` · constant · ×0 files · ×0 uses

```ts
export const events
```

The events of `notices`: `<task|wave>:<id>:<event>`, each key without its count.

<a id="interface-isAskedForWaveTexts"></a>

**`isAskedForWaveTexts`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:164` · constant · ×0 files · ×0 uses

```ts
export const isAskedForWaveTexts
```

Whether an orchestrator is asked for its reviewed wave's texts, which it answers outside its conversation with `WAVE_TEXTS`.

<a id="interface-isClosingAnswer"></a>

**`isClosingAnswer`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:162` · constant · ×0 files · ×0 uses

```ts
export const isClosingAnswer
```

Whether the tool result `prompt` answers a closing.

<a id="interface-isPoolMessage"></a>

**`isPoolMessage`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:286` · constant · ×0 files · ×0 uses

```ts
export const isPoolMessage
```

Whether `notice` is a pool message; a question to the supervisor comes as one and as a notice of the factory.

<a id="interface-orchestratedWaveTitle"></a>

**`orchestratedWaveTitle`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:150-154` · function · ×0 files · ×0 uses

```ts
export function orchestratedWaveTitle(prompt: string): string | undefined
```

The title of the wave that `prompt` asks its orchestrator to orchestrate, as the brief it names has it; undefined for any other prompt.

<a id="interface-scenario"></a>

**`scenario`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:331-419` · function · ×0 files · ×0 uses

```ts
export function scenario(name: string, script: Script, body: (c: Case) => Promise<void>, setup: Setup = {}): void
```

A test that runs `body` in a case of its own with the model answering from `script`. Its waits end by its deadline,
`SCENARIO_TIMEOUT_MS` less `CLEANUP_MARGIN_MS` after its start, so the cleanup runs before the test's timeout cuts it off.

<a id="interface-terminate"></a>

**`terminate`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:289-294` · function · ×0 files · ×0 uses

```ts
export async function terminate(id: string): Promise<void>
```

SIGTERM to the live runners of the task or wave `id`, as a host shutting down sends it.

<a id="interface-verdict"></a>

**`verdict`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:145-147` · constant · ×0 files · ×0 uses

```ts
export const verdict
```

<a id="interface-waveTask"></a>

**`waveTask`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:279-280` · constant · ×0 files · ×0 uses

```ts
export const waveTask
```

The task `key` as `waves.get` answers it; undefined while the wave has none of that key.

<a id="interface-waveTitled"></a>

**`waveTitled`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:272-276` · function · ×0 files · ×0 uses

```ts
export async function waveTitled(c: Case, title: string): Promise<WaveFile>
```

<a id="interface-write"></a>

**`write`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:141` · constant · ×0 files · ×0 uses

```ts
export const write
```

<a id="interface-writesNamed"></a>

**`writesNamed`** · `packages/agent-factory/src/scenarios/scenario-kit.ts:173-177` · constant · ×0 files · ×0 uses

```ts
export const writesNamed: Script
```

The coder writes the file its request names (`WRITE <path>`); the reviewer approves.
