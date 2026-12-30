# `packages/agent-factory`

The agent factory: runs coding agents in the background, checks their work and merges it into a repository.

People, supervising agents and apps such as gigachad hand it work and get back checked, merged changes. A task is one change an agent codes in its own git worktree, a wave is a group of tasks that lands together, and a plan is one or more waves. A repository declares its checks and settings for the factory in a `factory.yaml`.

Work enters through the `factory` command, the library, a Pi extension or the factory's tool server for agent threads, all backed by `src/`, and goes on in background processes whose progress is recorded on disk. Each agent role has a definition in `agents/` at the repository's root (its general prompt and built-in tools); the factory adds its own rules to that prompt, texts in `protocol/`, and grants the factory tools of the role table. Some roles hand over by calling a tool made for that, such as the reviewer's `submit_verdict`. A task in the fast lane, as every task outside a wave is, gets a short system prompt without the definition's text. An agent's model comes from the strength tiers in `defaults.yaml`, unless the machine's own agent configuration, the repository's settings or the start of the task or wave says otherwise. A task or a workspace (a worktree an outside agent edits) lands on its target branch as one commit, and so does a wave without a plan; a plan's wave lands on the plan's branch as a merge commit, and a plan lands as one commit per goal under a merge commit. The target's history shows none of the work in between, while the factory's git still takes a landed branch for merged and records who made each landed commit. The checks that `factory.yaml` makes blocking for that landing have to pass first, except for a workspace landed with `skipGates`. After the checks a rendered module map is added unless `render_map` is off, for a wave and a workspace only where the target is the default branch, and a changelog entry where `changelog` is on and the target is the default branch. Changed factory code or agent definitions take effect for users of the installed command only once a release is promoted.

## Boundaries

- Imports no code of the app that calls it, but some of its texts name gigachad's conventions, such as its machine settings file
- Reads its agents' definitions from `agents/` at the repository's root, a workspace member it depends on so that a release holds them
- Its library surface is the exports listed in its package.json; gigachad's backend and genai-host call the `factory` command instead, and the frontend uses committed copies of its published answer files
- Commands, stored formats and published answers are read by older and newer releases alike: they change additively, or by the procedure in `AGENTS.md`

## Where to change

- Change which model or strength tier an agent role runs on by default: `packages/agent-factory/defaults.yaml`
- Change what the factory adds to an agent role's prompt or which factory tools it may use (the general prompt and built-in tools are in the root's `agents/`): `packages/agent-factory/protocol`, `packages/agent-factory/src/agents/agent-roles.ts`, `packages/agent-factory/src/agents/prompts.ts`
- Change how factory events and progress look to people, agents or programs: `packages/agent-factory/VIEWS.md`, `packages/agent-factory/src/pi`, `packages/agent-factory/src/views`
- Change a stored format or a published answer: the rules come first: `packages/agent-factory/AGENTS.md`, `packages/agent-factory/scripts`
- Add or change a factory command: `packages/agent-factory/src/actions`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`.docs/`](agent-factory/.docs.md)                | Hand-written explanations of the agent factory's large features: planning, central branches and what agents start with. |
| [`protocol/`](agent-factory/protocol.md)          | The factory's own rules for its agents as prompt texts, one file per agent role or concern that roles share. |
| [`scripts/`](agent-factory/scripts.md)            | Developer commands of the agent factory: sample answers and generated models, tool sizes and measurements of its work. |
| [`src/`](agent-factory/src.md)                    | Source of the agent factory, which has coding agents build changes in the background, checks them and merges them. |
| [`.gitignore`](agent-factory/.gitignore.md)       | Keeps installed packages and local run output of the agent factory package out of git. |
| [`AGENTS.md`](agent-factory/AGENTS.md.md)         | The rules every change to the agent factory must keep: design, safety, tests, code layout and stored formats. |
| [`README.md`](agent-factory/README.md.md)         | Explains what the agent factory is: architecture in one picture, features, terms, settings, installation, stored state. |
| [`VIEWS.md`](agent-factory/VIEWS.md.md)           | Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards. |
| [`bunfig.toml`](agent-factory/bunfig.toml.md)     | Configures the Bun test runner to load the factory's shared test setup before every test file. |
| [`defaults.yaml`](agent-factory/defaults.yaml.md) | Sets the default AI model of each tier, and the tier each factory agent role runs on. |
| [`package.json`](agent-factory/package.json.md)   | Package manifest of the agent factory: its command, library entries, Pi extension, scripts and dependencies. |
| [`tsconfig.json`](agent-factory/tsconfig.json.md) | TypeScript settings for type-checking the agent factory's source, its scripts and the code in the root's `agents/`. |

## Entry points

- [`packages/agent-factory/package.json`](agent-factory/package.json.md) — The agent factory package: its command, library exports and Pi extension

## Imports from

- [`packages/harness-bridge/src/`](harness-bridge/src.md)
- [`packages/harness-bridge/src/pi/`](harness-bridge/src/pi.md)
- [`packages/harness-bridge/src/pi/wire/`](harness-bridge/src/pi/wire.md)

## Imported by

- [`factory/`](../factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentLaunch`](agent-factory/src/answers.ts.md#interface-AgentLaunch) | interface | ×1 | ×2 | One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed. | `packages/agent-factory/src/answers.ts:42-48` |
| [`EntryDraft`](agent-factory/src/task/state.ts.md#interface-EntryDraft) | type | ×1 | ×1 |  | `packages/agent-factory/src/task/state.ts:221` |
| [`NewWaveEvent`](agent-factory/src/wave/wave-record.ts.md#interface-NewWaveEvent) | type | ×1 | ×3 | An event to append; `at` defaults to now. | `packages/agent-factory/src/wave/wave-record.ts:280` |
| [`PlanSpecification`](agent-factory/src/answers.ts.md#interface-PlanSpecification) | interface | ×1 | ×1 | One brainstorm specification of the plan, as stored on its record; ids `specification-&lt;n>`. | `packages/agent-factory/src/answers.ts:688-699` |
| [`State`](agent-factory/src/answers.ts.md#interface-State) | type | ×1 | ×1 | `waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a task… | `packages/agent-factory/src/answers.ts:29` |
| [`TaskRecord`](agent-factory/src/task/tasks.ts.md#interface-TaskRecord) | interface | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:28-59` |
| [`Usage`](agent-factory/src/answers.ts.md#interface-Usage) | type | ×1 | ×2 | Tokens and cost (dollars) of model calls; `input` is uncached input tokens. | `packages/agent-factory/src/answers.ts:218` |
| [`WaveReview`](agent-factory/src/answers.ts.md#interface-WaveReview) | type | ×1 | ×1 |  | `packages/agent-factory/src/answers.ts:494-512` |
| [`WaveTaskEntry`](agent-factory/src/wave/wave-record.ts.md#interface-WaveTaskEntry) | type | ×1 | ×1 | A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,… | `packages/agent-factory/src/wave/wave-record.ts:35` |
| [`appendPlanEvent`](agent-factory/src/plan/plan-state.ts.md#interface-appendPlanEvent) | function | ×1 | ×1 | Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the current… | `packages/agent-factory/src/plan/plan-state.ts:75-87` |
| [`appendWaveEvents`](agent-factory/src/wave/wave-store.ts.md#interface-appendWaveEvents) | function | ×1 | ×1 | Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold… | `packages/agent-factory/src/wave/wave-store.ts:277-292` |
| [`create`](agent-factory/src/base/store.ts.md#interface-create) | function | ×1 | ×1 | Creates `store` when missing and declares `dirs` in it; idempotent. | `packages/agent-factory/src/base/store.ts:41-43` |
| [`createWave`](agent-factory/src/wave/wave-store.ts.md#interface-createWave) | function | ×1 | ×1 | Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`.… | `packages/agent-factory/src/wave/wave-store.ts:249-260` |
| [`factoryHome`](agent-factory/src/base/home.ts.md#interface-factoryHome) | function | ×1 | ×1 | The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of… | `packages/agent-factory/src/base/home.ts:21-24` |
| [`handLockFile`](agent-factory/src/base/lock.ts.md#interface-handLockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`lockFile`](agent-factory/src/base/lock.ts.md#interface-lockFile) | re-export | ×1 | ×1 |  | `packages/agent-factory/src/base/lock.ts:20` |
| [`openBrainstorm`](agent-factory/src/plan/brainstorm.ts.md#interface-openBrainstorm) | function | ×1 | ×1 | The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as… | `packages/agent-factory/src/plan/brainstorm.ts:500-505` |
| [`registerRepo`](agent-factory/src/base/home.ts.md#interface-registerRepo) | function | ×1 | ×1 | Registers `repo` (a primary checkout): its registration file, empty. | `packages/agent-factory/src/base/home.ts:83-85` |
| [`repoDirName`](agent-factory/src/base/home.ts.md#interface-repoDirName) | function | ×1 | ×1 | Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it. | `packages/agent-factory/src/base/home.ts:69-71` |
| [`specificationMarkdown`](agent-factory/src/plan/plan-store.ts.md#interface-specificationMarkdown) | function | ×1 | ×1 | What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,… | `packages/agent-factory/src/plan/plan-store.ts:124-128` |
| [`waveLockPath`](agent-factory/src/base/home.ts.md#interface-waveLockPath) | function | ×1 | ×1 | The wave runner's lock: whoever holds it is the wave's one runner. | `packages/agent-factory/src/base/home.ts:64-66` |
| [`waveLockPath`](agent-factory/src/base/home.ts.md#interface-waveLockPath) | re-export | ×1 | ×1 | from packages/agent-factory/src/base/home.ts | `packages/agent-factory/src/wave/wave-store.ts:52` |
| [`writeTask`](agent-factory/src/task/tasks.ts.md#interface-writeTask) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/tasks.ts:159-161` |

**`AgentLaunch`** · `packages/agent-factory/src/answers.ts:42-48` · interface · ×1 files · ×2 uses

```ts
export interface AgentLaunch
```

One agent launch as recorded: the tier picked, the model id that tier resolved to then, the thinking level passed.

**`EntryDraft`** · `packages/agent-factory/src/task/state.ts:221` · type · ×1 files · ×1 uses

```ts
export type EntryDraft
```

**`NewWaveEvent`** · `packages/agent-factory/src/wave/wave-record.ts:280` · type · ×1 files · ×3 uses

```ts
export type NewWaveEvent
```

An event to append; `at` defaults to now.

**`PlanSpecification`** · `packages/agent-factory/src/answers.ts:688-699` · interface · ×1 files · ×1 uses

```ts
export interface PlanSpecification
```

One brainstorm specification of the plan, as stored on its record; ids `specification-<n>`.

**`State`** · `packages/agent-factory/src/answers.ts:29` · type · ×1 files · ×1 uses

```ts
export type State
```

`waiting_answer`: the coder asked the supervisor (`factory-question`); the next message answers it. `reviewing`: a
task of a wave passed its gates and waits for the wave's reviewer (`review-each.ts`), whose
verdict comes as `/factory reviewed`.

**`TaskRecord`** · `packages/agent-factory/src/task/tasks.ts:28-59` · interface · ×1 files · ×1 uses

```ts
export interface TaskRecord
```

**`Usage`** · `packages/agent-factory/src/answers.ts:218` · type · ×1 files · ×2 uses

```ts
export type Usage
```

Tokens and cost (dollars) of model calls; `input` is uncached input tokens.

**`WaveReview`** · `packages/agent-factory/src/answers.ts:494-512` · type · ×1 files · ×1 uses

```ts
export type WaveReview
```

**`WaveTaskEntry`** · `packages/agent-factory/src/wave/wave-record.ts:35` · type · ×1 files · ×1 uses

```ts
export type WaveTaskEntry
```

A task spec as the `tasks` event stores it, its body (`TaskBody`) flat on it. `key` unique in the wave,
`[A-Za-z0-9._-]+`; `after` = keys of the same wave; `model`: which tier this task's coder runs on, absent: the last
of the wave's `roles.coder`, resolved against the wave's stored settings when the task starts. `id`: the task's id,
given when it is declared and taken by its launch. `review`: the wave's reviewer judges this task before it merges;
absent: only the wave's final review sees its change.

**`appendPlanEvent`** · `packages/agent-factory/src/plan/plan-state.ts:75-87` · function · ×1 files · ×1 uses

```ts
export async function appendPlanEvent(store: string, event: NewPlanEvent | ((state: PlanState | null) => Promise<NewPlanEvent | null>)): Promise<PlanState | null>
```

Appends one event under the log's lock; the Log steps its kept fold with it. `event` may be a function of the
current state (a compare-and-append): null appends nothing. Answers the state after it.

**`appendWaveEvents`** · `packages/agent-factory/src/wave/wave-store.ts:277-292` · function · ×1 files · ×1 uses

```ts
export async function appendWaveEvents(id: string, events: NewWaveEvent[] | ChooseWaveEvents): Promise<WaveEvent[] | null>
```

Appends events to an existing wave in one write under its log's lock. `events` may be a function of the wave's fold
read under that lock (a compare-and-append): it returns the events, or null to append nothing; it may throw. It never
appends to the same wave nor reads it with `readWave`, which may take the lock it runs inside and wait for ever:
`readEvents` answers the wave's events under that lock. Returns the events as written, null when the function returned
null.

**`create`** · `packages/agent-factory/src/base/store.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function create(store: string, dirs: readonly string[]): Promise<void>
```

Creates `store` when missing and declares `dirs` in it; idempotent.

**`createWave`** · `packages/agent-factory/src/wave/wave-store.ts:249-260` · function · ×1 files · ×1 uses

```ts
export async function createWave(declaration: WaveDeclaration): Promise<void>
```

Makes a new wave's home with its log holding its declaration and its index entry, then links it from `wavesDir()`. Throws when the wave exists.

**`factoryHome`** · `packages/agent-factory/src/base/home.ts:21-24` · function · ×1 files · ×1 uses

```ts
export function factoryHome(): string
```

The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of
its own whose `factory` links to the user's, and below that long path a socket exceeds the unix limit.

**`handLockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`lockFile`** · `packages/agent-factory/src/base/lock.ts:20` · re-export · ×1 files · ×1 uses

**`openBrainstorm`** · `packages/agent-factory/src/plan/brainstorm.ts:500-505` · function · ×1 files · ×1 uses

```ts
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm>
```

The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's.

**`registerRepo`** · `packages/agent-factory/src/base/home.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function registerRepo(repo: string): Promise<void>
```

Registers `repo` (a primary checkout): its registration file, empty.

**`repoDirName`** · `packages/agent-factory/src/base/home.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function repoDirName(repo: string): string
```

Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it.

**`specificationMarkdown`** · `packages/agent-factory/src/plan/plan-store.ts:124-128` · function · ×1 files · ×1 uses

```ts
export function specificationMarkdown(specification: PlanSpecification): string
```

What was asked of one specification as markdown, a wave's `goal`: its heading, its own id as `From`, then Today,
Requirements and Constraints as bullets, each only with entries.
- The approval compares an open wave's goal with this render: any change of it changes every open wave's goal

**`waveLockPath`** · `packages/agent-factory/src/base/home.ts:64-66` · function · ×1 files · ×1 uses

```ts
export function waveLockPath(id: string): string
```

The wave runner's lock: whoever holds it is the wave's one runner.

**`waveLockPath`** · `packages/agent-factory/src/wave/wave-store.ts:52` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/base/home.ts`](agent-factory/src/base/home.ts.md#interface-waveLockPath)

**`writeTask`** · `packages/agent-factory/src/task/tasks.ts:159-161` · function · ×1 files · ×1 uses

```ts
export async function writeTask(record: TaskRecord): Promise<void>
```
