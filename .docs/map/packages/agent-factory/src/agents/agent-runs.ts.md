# `packages/agent-factory/src/agents/agent-runs.ts`

Logs every agent launch and finds an agent's session files and engine threads from those records.

Views, cost figures and the context lookup need to find the sessions of an agent without knowing where each role keeps them. Each launch therefore appends a record under the one who started it (a task, wave, plan, session or workspace; for a planner its repository), and readers look up sessions from there.

Consumes:
- Launch records written by the task runner and the read-only role runner just before an agent starts

Provides:
- Lookup of an agent by its handle `<type>:<id>`, or by a unique prefix; an ambiguous prefix is refused
- The TypeScript finder and readers of a session's file; a torn line is skipped, and with an entry type given only lines holding its quoted name are parsed, because most of a session is tool output and state is read often
- The last custom entry of a type, read backwards from the file's end, so one near the end costs one small read however large the file is
- The one TypeScript reader and writer of which engine threads belong to a factory session

Invariants:
- A record is appended with a single write, so launches from different processes never tear a line
- A rerun or follow-up in the same session appends another record; readers that want sessions must deduplicate
- A session's threads are listed oldest first and a run resumes the last one, except that a scout, reviewer, architect, planner or committer call resumes only a thread it started itself, and a thread the engine deleted is replaced by a new one
- Recording a thread reads and replaces `thread.json` under `thread.json.lock`, because one folder's file holds several sessions recorded by several processes; readers take no lock as the write is atomic
- The module stays light: the runner and scripts load it, so it imports no views, waves or scouts
- The backwards read cuts lines at newline bytes before decoding, so a read border never splits a character

State:
- `<factory home>/agents/<caller key>.jsonl`: launch records, one file per caller
- `<session dir>/thread.json`: factory session id to its engine thread ids

Facts:
- The backend's `lib/factory_client/factory_agent_sessions.py` reads the launch logs and `thread.json` too: change their format only with it
- The caller key also names the caller's scout folder, so changing its format loses both logs and scouts
- Looking for the last entry of a type the file does not hold reads the whole file, in steps of at most 1 MiB

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](../actions/actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](explainers.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](../wave/wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`sessionFile`](#interface-sessionFile) | function | ×14 | ×24 | The session's file `&lt;time>_&lt;id>.jsonl` in its dir, null before it exists. | `packages/agent-factory/src/agents/agent-runs.ts:84-87` |
| [`AgentCaller`](../answers.ts.md#interface-AgentCaller) | re-export | ×11 | ×23 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/agents/agent-runs.ts:27` |
| [`sessionEntries`](#interface-sessionEntries) | function | ×9 | ×14 | The entries of the session file at `path` (none: none), only the `custom` ones of `customType` when given. A torn line… | `packages/agent-factory/src/agents/agent-runs.ts:94-97` |
| [`readAgentRecords`](#interface-readAgentRecords) | function | ×7 | ×9 | The caller's records in file order; none without a log. | `packages/agent-factory/src/agents/agent-runs.ts:46-48` |
| [`sessionThread`](#interface-sessionThread) | function | ×6 | ×11 | The session's last engine thread, the one a run resumes; null when it has none. | `packages/agent-factory/src/agents/agent-runs.ts:154-156` |
| [`agentSessions`](#interface-agentSessions) | function | ×5 | ×5 | The distinct sessions the records of `handle` name, in order of their first launch. | `packages/agent-factory/src/agents/agent-runs.ts:61-63` |
| [`AgentRecord`](#interface-AgentRecord) | type | ×4 | ×11 | `handle`: `&lt;type>:&lt;id>` (`contexts.get`'s handle); `at`: the launch, ISO. | `packages/agent-factory/src/agents/agent-runs.ts:29` |
| [`sessionRecords`](#interface-sessionRecords) | function | ×4 | ×4 | The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session. | `packages/agent-factory/src/agents/agent-runs.ts:51-58` |
| [`sessionThreads`](#interface-sessionThreads) | function | ×4 | ×6 | Every engine thread of the session, oldest first; none when it has none. | `packages/agent-factory/src/agents/agent-runs.ts:149-151` |
| [`agentSessionIds`](#interface-agentSessionIds) | function | ×3 | ×3 | The Pi session ids of the distinct sessions of `handle`, oldest first. | `packages/agent-factory/src/agents/agent-runs.ts:66-68` |
| [`callerKey`](#interface-callerKey) | function | ×3 | ×4 | The caller's file and directory name: `&lt;kind>-&lt;id URI-encoded>` (`none` for a caller without id). | `packages/agent-factory/src/agents/agent-runs.ts:32-34` |
| [`recordAgentLaunch`](#interface-recordAgentLaunch) | function | ×2 | ×2 | Appends the record with one write, so launches from different processes never tear a line. | `packages/agent-factory/src/agents/agent-runs.ts:40-43` |
| [`recordSessionThread`](#interface-recordSessionThread) | function | ×2 | ×2 | Appends `thread` to the session's threads unless it is already the last; null drops its entry. | `packages/agent-factory/src/agents/agent-runs.ts:159-167` |
| [`handleRecords`](#interface-handleRecords) | function | ×1 | ×1 | Every record of the agent `&lt;type>:&lt;id>`, `id` its own or a unique prefix of it, over every caller's log; none without a… | `packages/agent-factory/src/agents/agent-runs.ts:74-81` |
| [`lastSessionEntry`](#interface-lastSessionEntry) | function | ×1 | ×1 | The last of `sessionEntries(path, customType)`, found by reading backwards from the file's end in growing steps, so an… | `packages/agent-factory/src/agents/agent-runs.ts:111-139` |

<a id="interface-sessionFile"></a>

**`sessionFile`** · `packages/agent-factory/src/agents/agent-runs.ts:84-87` · function · ×14 files · ×24 uses

```ts
export async function sessionFile(session: AgentSession): Promise<string | null>
```

The session's file `<time>_<id>.jsonl` in its dir, null before it exists.

<a id="interface-AgentCaller"></a>

**`AgentCaller`** · `packages/agent-factory/src/agents/agent-runs.ts:27` · re-export · ×11 files · ×23 uses

Defined in [`packages/agent-factory/src/answers.ts`](../answers.ts.md#interface-AgentCaller)

<a id="interface-sessionEntries"></a>

**`sessionEntries`** · `packages/agent-factory/src/agents/agent-runs.ts:94-97` · function · ×9 files · ×14 uses

```ts
export async function sessionEntries(path: string | null, customType?: string): Promise<Record<string, unknown>[]>
```

The entries of the session file at `path` (none: none), only the `custom` ones of `customType` when given. A torn line
is skipped. With `customType` a line is parsed only if it holds the type's name: most of a session is tool output, and
every state read would parse all of it.

<a id="interface-readAgentRecords"></a>

**`readAgentRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:46-48` · function · ×7 files · ×9 uses

```ts
export async function readAgentRecords(caller: AgentCaller): Promise<AgentRecord[]>
```

The caller's records in file order; none without a log.

<a id="interface-sessionThread"></a>

**`sessionThread`** · `packages/agent-factory/src/agents/agent-runs.ts:154-156` · function · ×6 files · ×11 uses

```ts
export async function sessionThread(session: AgentSession): Promise<SessionId | null>
```

The session's last engine thread, the one a run resumes; null when it has none.

<a id="interface-agentSessions"></a>

**`agentSessions`** · `packages/agent-factory/src/agents/agent-runs.ts:61-63` · function · ×5 files · ×5 uses

```ts
export function agentSessions(records: readonly AgentRecord[], handle: string): AgentSession[]
```

The distinct sessions the records of `handle` name, in order of their first launch.

<a id="interface-AgentRecord"></a>

**`AgentRecord`** · `packages/agent-factory/src/agents/agent-runs.ts:29` · type · ×4 files · ×11 uses

```ts
export type AgentRecord
```

`handle`: `<type>:<id>` (`contexts.get`'s handle); `at`: the launch, ISO.

<a id="interface-sessionRecords"></a>

**`sessionRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:51-58` · function · ×4 files · ×4 uses

```ts
export function sessionRecords(records: readonly AgentRecord[]): AgentRecord[]
```

The first record of each distinct session, in order: a rerun or follow-up appends a record of the same session.

<a id="interface-sessionThreads"></a>

**`sessionThreads`** · `packages/agent-factory/src/agents/agent-runs.ts:149-151` · function · ×4 files · ×6 uses

```ts
export async function sessionThreads(session: AgentSession): Promise<SessionId[]>
```

Every engine thread of the session, oldest first; none when it has none.

<a id="interface-agentSessionIds"></a>

**`agentSessionIds`** · `packages/agent-factory/src/agents/agent-runs.ts:66-68` · function · ×3 files · ×3 uses

```ts
export function agentSessionIds(records: readonly AgentRecord[], handle: string): string[]
```

The Pi session ids of the distinct sessions of `handle`, oldest first.

<a id="interface-callerKey"></a>

**`callerKey`** · `packages/agent-factory/src/agents/agent-runs.ts:32-34` · function · ×3 files · ×4 uses

```ts
export function callerKey(caller: AgentCaller): string
```

The caller's file and directory name: `<kind>-<id URI-encoded>` (`none` for a caller without id).

<a id="interface-recordAgentLaunch"></a>

**`recordAgentLaunch`** · `packages/agent-factory/src/agents/agent-runs.ts:40-43` · function · ×2 files · ×2 uses

```ts
export async function recordAgentLaunch(record: AgentRecord): Promise<void>
```

Appends the record with one write, so launches from different processes never tear a line.

<a id="interface-recordSessionThread"></a>

**`recordSessionThread`** · `packages/agent-factory/src/agents/agent-runs.ts:159-167` · function · ×2 files · ×2 uses

```ts
export async function recordSessionThread(session: AgentSession, thread: SessionId | null): Promise<void>
```

Appends `thread` to the session's threads unless it is already the last; null drops its entry.

<a id="interface-handleRecords"></a>

**`handleRecords`** · `packages/agent-factory/src/agents/agent-runs.ts:74-81` · function · ×1 files · ×1 uses

```ts
export async function handleRecords(handle: string): Promise<AgentRecord[]>
```

Every record of the agent `<type>:<id>`, `id` its own or a unique prefix of it, over every caller's log; none without
a match. A prefix that matches more than one handle is `invalid`.

<a id="interface-lastSessionEntry"></a>

**`lastSessionEntry`** · `packages/agent-factory/src/agents/agent-runs.ts:111-139` · function · ×1 files · ×1 uses

```ts
export async function lastSessionEntry(path: string | null, customType: string): Promise<Record<string, unknown> | undefined>
```

The last of `sessionEntries(path, customType)`, found by reading backwards from the file's end in growing steps, so an
entry near the end costs one small read however large the file is.
