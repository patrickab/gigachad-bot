# `packages/agent-factory/src/agents/tool-server.ts`

Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools.

An engine thread the factory launches needs a grant naming the factory tools it may call; the committer's thread, which has none, works without a bound one. Launchers and the command line get, bind and revoke such grants here, without caring whether the server process already runs or is of an older release. The client of the message pools sends its requests through here too. It also defines the files that say which role a thread has and which threads act as supervisor.

Consumes:
- The tool server process, over a local control socket with one JSON line each way per connection
- The current release's factory root, which the server is started from

Provides:
- What one role run needs of a tool server: its name and the issue of one grant
- Granting, binding and revoking tool access
- Carrying a message pool request to the process and its result back
- Replacement of a server of another release by a client of the current one
- The location and shape of thread records and supervisor bindings; a thread record is also read by the shell of a reading thread (`src/pi/thread-shell.ts`), with the path layout from `src/base/thread-record.ts`
- The hand-over contract of a name as the thread was started with it

Invariants:
- A grant is obtained from the process before the launch, because the library's issue step is synchronous; the handle issues exactly that grant, once
- Only one caller starts the process: others who find the lock held wait for it
- A client of a release other than the current one never replaces the server
- `bind` and `revokeGrant` never replace the server: the grant lives in the process that issued it
- A session is meant to have a thread record or a supervisor binding, not both; binding does not check it, and a tool call of a session with both runs as the thread record's role

State:
- `<factory home>/tool-server/`: socket, kept ports, bound tokens, message store, lock and log
- `<factory home>/threads/<engine session id>.json`: role, system prompt, values, launching release, finding categories, factory session and hand-over contracts of a thread
- `<factory home>/supervisors/<session id>.json`: supervisor bindings, keyed by gigachad's thread id

Facts:
- Revoking by grant id drops that grant's token, bound or not, and the supervisor binding with the session's last supervisor token; a restarted server no longer knows the id, so a grant bound before the restart is revoked by session
- A connection that ends without an answer throws `ToolServerGoneError`, whose `isSent` tells whether the request may have been carried out; nothing here repeats it, the message client does
- The abort signal of a request ends the wait for the answer, not the start of the process and not what the process does
- A thread record of an older release has no finding categories, factory session or contracts
- The server's release is read from the lock holder's command line, so it works for servers that report nothing
- A retiring server is only asked to: one that keeps the lock past the retire timeout fails the caller, and nothing signals it
- Without a `releases/current` link every checkout counts as current, so two sharing a factory home replace each other's server
- Every request starts the process when none listens, a revoke included
- A start that fails or exceeds 30 seconds throws with the end of the server's log
- A delivery record the tool server writes for a waiting pool message names pid 0, not its own: its successor would wait for its own pid to end before delivering

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](message-host.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-grants.ts`](../actions/actions-grants.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](../actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](message-host.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](tool-server-runner.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readThreadRecord`](#interface-readThreadRecord) | function | ×10 | ×14 | The thread record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:155-157` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×6 | ×9 |  | `packages/agent-factory/src/agents/tool-server.ts:47` |
| [`readSupervisorBinding`](#interface-readSupervisorBinding) | function | ×5 | ×8 | The supervisor binding of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:165-167` |
| [`ThreadRecord`](#interface-ThreadRecord) | type | ×4 | ×11 | The assignment file shape (`base/agent-values.ts`) plus the thread's workspace as given (a symlink is not resolved).… | `packages/agent-factory/src/agents/tool-server.ts:97-107` |
| [`toolServerPaths`](#interface-toolServerPaths) | function | ×4 | ×4 | The tool server's files: control socket, kit state, kept port, message store, pid lock and log. | `packages/agent-factory/src/agents/tool-server.ts:113-126` |
| [`readDeliveryRecord`](#interface-readDeliveryRecord) | function | ×3 | ×3 | The delivery record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:170-172` |
| [`threadContract`](#interface-threadContract) | function | ×3 | ×4 | The contract `name` as the thread of `record` was started with it; undefined when it has no such tool. | `packages/agent-factory/src/agents/tool-server.ts:160-162` |
| [`control`](#interface-control) | function | ×2 | ×3 | Sends one request to the running process, starting it when none listens; a refused request throws the refusal's code.… | `packages/agent-factory/src/agents/tool-server.ts:271-280` |
| [`dropDeliveryRecord`](#interface-dropDeliveryRecord) | function | ×2 | ×5 | Ends the delivery to the session outside its own process. | `packages/agent-factory/src/agents/tool-server.ts:201-203` |
| [`recordDelivery`](#interface-recordDelivery) | function | ×2 | ×3 | Records this process as the one delivering the session's notices, and starts the tool server that follows it when none… | `packages/agent-factory/src/agents/tool-server.ts:180-190` |
| [`revokeThread`](#interface-revokeThread) | function | ×2 | ×3 | Drops the session's tokens and its thread record. | `packages/agent-factory/src/agents/tool-server.ts:225-228` |
| [`supervisorBindingPath`](#interface-supervisorBindingPath) | function | ×2 | ×4 |  | `packages/agent-factory/src/agents/tool-server.ts:136-138` |
| [`threadRecordPath`](#interface-threadRecordPath) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/tool-server.ts:128-130` |
| [`ControlAnswer`](#interface-ControlAnswer) | type | ×1 | ×4 | `grant` and `mcpServer` answer `issue` only, `result` `messages` only; a refusal's `code` is `failed` unless given. | `packages/agent-factory/src/agents/tool-server.ts:71` |
| [`ControlRequest`](#interface-ControlRequest) | type | ×1 | ×3 |  | `packages/agent-factory/src/agents/tool-server.ts:62-68` |
| [`GRANT_BIND_TIMEOUT_MS`](#interface-GRANT_BIND_TIMEOUT_MS) | constant | ×1 | ×1 | How long a retiring process waits for its issued grants to be bound or revoked. | `packages/agent-factory/src/agents/tool-server.ts:51` |
| [`MESSAGE_STORE_FILE`](#interface-MESSAGE_STORE_FILE) | constant | ×1 | ×1 | The message store in the folder of its holder. | `packages/agent-factory/src/agents/tool-server.ts:110` |
| [`SupervisorBinding`](#interface-SupervisorBinding) | type | ×1 | ×1 | A thread bound as the factory's supervisor, keyed by gigachad's id of it (`session`); `engineSession`: the engine's id… | `packages/agent-factory/src/agents/tool-server.ts:78` |
| [`ToolServerGoneError`](#interface-ToolServerGoneError) | class | ×1 | ×1 | The process ended before it answered; `isSent`: it may have carried the request out. | `packages/agent-factory/src/agents/tool-server.ts:258-265` |
| [`bindGrant`](#interface-bindGrant) | function | ×1 | ×1 | Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`: the… | `packages/agent-factory/src/agents/tool-server.ts:240-242` |
| [`controlLine`](#interface-controlLine) | function | ×1 | ×1 | `value` as one line of the control protocol. U+2028 and U+2029 are escaped: JSON leaves them as they are, but Bun's… | `packages/agent-factory/src/agents/tool-server.ts:286-289` |
| [`deliveryRecordsDir`](#interface-deliveryRecordsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:140-142` |
| [`ensureDeliveryRecord`](#interface-ensureDeliveryRecord) | function | ×1 | ×1 | Has the tool server look for the session's notices, unless a binding or a record says already who does. | `packages/agent-factory/src/agents/tool-server.ts:193-198` |
| [`ensureToolServer`](#interface-ensureToolServer) | function | ×1 | ×1 | Has a process listen; `isReplacing`: one of another release gives way when this process is of the current one. | `packages/agent-factory/src/agents/tool-server.ts:355-375` |
| [`issueGrant`](#interface-issueGrant) | function | ×1 | ×1 | A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks. | `packages/agent-factory/src/agents/tool-server.ts:231-234` |
| [`revokeGrant`](#interface-revokeGrant) | function | ×1 | ×1 | Drops the grant's token, bound or not; a gone one is no error. A restarted server no longer knows the id: a grant bound… | `packages/agent-factory/src/agents/tool-server.ts:248-250` |
| [`revokeSession`](#interface-revokeSession) | function | ×1 | ×1 | Drops every token bound to the session, on both servers, and its supervisor binding. | `packages/agent-factory/src/agents/tool-server.ts:253-255` |
| [`supervisorBindingsDir`](#interface-supervisorBindingsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:132-134` |
| [`toolServerFor`](#interface-toolServerFor) | function | ×1 | ×1 | The tool server for one role run: its one `issue` answers `grant`, obtained from the running process (started when… | `packages/agent-factory/src/agents/tool-server.ts:206-222` |
| [`DeliveryRecord`](#interface-DeliveryRecord) | type | ×0 | ×0 | The process delivering the session's notices while it runs, a Pi or a landing runner: pid and start time (`procStart`);… | `packages/agent-factory/src/agents/tool-server.ts:84` |
| [`Grant`](#interface-Grant) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-server.ts:60` |
| [`deliveryRecordPath`](#interface-deliveryRecordPath) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-server.ts:144-146` |

<a id="interface-readThreadRecord"></a>

**`readThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:155-157` · function · ×10 files · ×14 uses

```ts
export function readThreadRecord(session: string): Promise<ThreadRecord | null>
```

The thread record of the engine session; null when it has none.

<a id="interface-TOOL_SERVER_NAME"></a>

**`TOOL_SERVER_NAME`** · `packages/agent-factory/src/agents/tool-server.ts:47` · constant · ×6 files · ×9 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-readSupervisorBinding"></a>

**`readSupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:165-167` · function · ×5 files · ×8 uses

```ts
export function readSupervisorBinding(session: string): Promise<SupervisorBinding | null>
```

The supervisor binding of the engine session; null when it has none.

<a id="interface-ThreadRecord"></a>

**`ThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:97-107` · type · ×4 files · ×11 uses

```ts
export type ThreadRecord
```

The assignment file shape (`base/agent-values.ts`) plus the thread's workspace as given (a symlink is not resolved).
`factoryRoot`: the factory root of the release that launched the run; its tool calls run from there.
Absent on a thread of an older release:
- `findingCategories`: what the agent may report a finding as
- `session`: the factory session the thread belongs to, where its opened turn is found (`hand-over.ts`)
- `contracts`: the hand-over contracts the thread was started with, as they were then

<a id="interface-toolServerPaths"></a>

**`toolServerPaths`** · `packages/agent-factory/src/agents/tool-server.ts:113-126` · function · ×4 files · ×4 uses

```ts
export function toolServerPaths()
```

The tool server's files: control socket, kit state, kept port, message store, pid lock and log.

<a id="interface-readDeliveryRecord"></a>

**`readDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:170-172` · function · ×3 files · ×3 uses

```ts
export function readDeliveryRecord(session: string): Promise<DeliveryRecord | null>
```

The delivery record of the engine session; null when it has none.

<a id="interface-threadContract"></a>

**`threadContract`** · `packages/agent-factory/src/agents/tool-server.ts:160-162` · function · ×3 files · ×4 uses

```ts
export function threadContract(record: ThreadRecord | null, name: string): AgentContract<unknown> | undefined
```

The contract `name` as the thread of `record` was started with it; undefined when it has no such tool.

<a id="interface-control"></a>

**`control`** · `packages/agent-factory/src/agents/tool-server.ts:271-280` · function · ×2 files · ×3 uses

```ts
export async function control(request: ControlRequest, signal?: AbortSignal): Promise<Extract<ControlAnswer, { ok: true }>>
```

Sends one request to the running process, starting it when none listens; a refused request throws the refusal's code.
`signal` ends the wait for the answer, not what the process does.

<a id="interface-dropDeliveryRecord"></a>

**`dropDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:201-203` · function · ×2 files · ×5 uses

```ts
export async function dropDeliveryRecord(session: string): Promise<void>
```

Ends the delivery to the session outside its own process.

<a id="interface-recordDelivery"></a>

**`recordDelivery`** · `packages/agent-factory/src/agents/tool-server.ts:180-190` · function · ×2 files · ×3 uses

```ts
export async function recordDelivery(session: string): Promise<void>
```

Records this process as the one delivering the session's notices, and starts the tool server that follows it when
none runs. Called at every look: a server that cannot start is tried again only after `DELIVERY_START_INTERVAL_MS`.

<a id="interface-revokeThread"></a>

**`revokeThread`** · `packages/agent-factory/src/agents/tool-server.ts:225-228` · function · ×2 files · ×3 uses

```ts
export async function revokeThread(session: SessionId): Promise<void>
```

Drops the session's tokens and its thread record.

<a id="interface-supervisorBindingPath"></a>

**`supervisorBindingPath`** · `packages/agent-factory/src/agents/tool-server.ts:136-138` · function · ×2 files · ×4 uses

```ts
export function supervisorBindingPath(session: string): string
```

<a id="interface-threadRecordPath"></a>

**`threadRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:128-130` · function · ×2 files · ×2 uses

```ts
export function threadRecordPath(session: string): string
```

<a id="interface-ControlAnswer"></a>

**`ControlAnswer`** · `packages/agent-factory/src/agents/tool-server.ts:71` · type · ×1 files · ×4 uses

```ts
export type ControlAnswer
```

`grant` and `mcpServer` answer `issue` only, `result` `messages` only; a refusal's `code` is `failed` unless given.

<a id="interface-ControlRequest"></a>

**`ControlRequest`** · `packages/agent-factory/src/agents/tool-server.ts:62-68` · type · ×1 files · ×3 uses

```ts
export type ControlRequest
```

<a id="interface-GRANT_BIND_TIMEOUT_MS"></a>

**`GRANT_BIND_TIMEOUT_MS`** · `packages/agent-factory/src/agents/tool-server.ts:51` · constant · ×1 files · ×1 uses

```ts
export const GRANT_BIND_TIMEOUT_MS
```

How long a retiring process waits for its issued grants to be bound or revoked.

<a id="interface-MESSAGE_STORE_FILE"></a>

**`MESSAGE_STORE_FILE`** · `packages/agent-factory/src/agents/tool-server.ts:110` · constant · ×1 files · ×1 uses

```ts
export const MESSAGE_STORE_FILE
```

The message store in the folder of its holder.

<a id="interface-SupervisorBinding"></a>

**`SupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:78` · type · ×1 files · ×1 uses

```ts
export type SupervisorBinding
```

A thread bound as the factory's supervisor, keyed by gigachad's id of it (`session`); `engineSession`: the engine's
id of the thread where it differs (a moved thread), absent means `session`; `seen`: per brainstorm log, the last seq
its digest told it.

<a id="interface-ToolServerGoneError"></a>

**`ToolServerGoneError`** · `packages/agent-factory/src/agents/tool-server.ts:258-265` · class · ×1 files · ×1 uses

```ts
export class ToolServerGoneError extends FactoryError
```

The process ended before it answered; `isSent`: it may have carried the request out.

<a id="interface-bindGrant"></a>

**`bindGrant`** · `packages/agent-factory/src/agents/tool-server.ts:240-242` · function · ×1 files · ×1 uses

```ts
export async function bindGrant(grant: string, session: string, engineSession?: string): Promise<void>
```

Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`:
the engine's id of a supervisor thread whose `session` is gigachad's alias of it.

<a id="interface-controlLine"></a>

**`controlLine`** · `packages/agent-factory/src/agents/tool-server.ts:286-289` · function · ×1 files · ×1 uses

```ts
export function controlLine(value: ControlRequest | ControlAnswer): string
```

`value` as one line of the control protocol. U+2028 and U+2029 are escaped: JSON leaves them as they are, but Bun's
`readline`, which reads the lines on both ends, splits at them.

<a id="interface-deliveryRecordsDir"></a>

**`deliveryRecordsDir`** · `packages/agent-factory/src/agents/tool-server.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function deliveryRecordsDir(): string
```

<a id="interface-ensureDeliveryRecord"></a>

**`ensureDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:193-198` · function · ×1 files · ×1 uses

```ts
export async function ensureDeliveryRecord(session: string): Promise<void>
```

Has the tool server look for the session's notices, unless a binding or a record says already who does.

<a id="interface-ensureToolServer"></a>

**`ensureToolServer`** · `packages/agent-factory/src/agents/tool-server.ts:355-375` · function · ×1 files · ×1 uses

```ts
export async function ensureToolServer({ isReplacing } = { isReplacing: true }): Promise<void>
```

Has a process listen; `isReplacing`: one of another release gives way when this process is of the current one.

<a id="interface-issueGrant"></a>

**`issueGrant`** · `packages/agent-factory/src/agents/tool-server.ts:231-234` · function · ×1 files · ×1 uses

```ts
export async function issueGrant(grant: Grant): Promise<{ grant: string; mcpServer: McpServer }>
```

A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks.

<a id="interface-revokeGrant"></a>

**`revokeGrant`** · `packages/agent-factory/src/agents/tool-server.ts:248-250` · function · ×1 files · ×1 uses

```ts
export async function revokeGrant(grant: string): Promise<void>
```

Drops the grant's token, bound or not; a gone one is no error. A restarted server no longer knows the id: a grant bound
before then goes with `revokeSession` only.

<a id="interface-revokeSession"></a>

**`revokeSession`** · `packages/agent-factory/src/agents/tool-server.ts:253-255` · function · ×1 files · ×1 uses

```ts
export async function revokeSession(session: string): Promise<void>
```

Drops every token bound to the session, on both servers, and its supervisor binding.

<a id="interface-supervisorBindingsDir"></a>

**`supervisorBindingsDir`** · `packages/agent-factory/src/agents/tool-server.ts:132-134` · function · ×1 files · ×1 uses

```ts
export function supervisorBindingsDir(): string
```

<a id="interface-toolServerFor"></a>

**`toolServerFor`** · `packages/agent-factory/src/agents/tool-server.ts:206-222` · function · ×1 files · ×1 uses

```ts
export async function toolServerFor(grant: Grant): Promise<GrantingToolServer>
```

The tool server for one role run: its one `issue` answers `grant`, obtained from the running process (started when needed).

<a id="interface-DeliveryRecord"></a>

**`DeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:84` · type · ×0 files · ×0 uses

```ts
export type DeliveryRecord
```

The process delivering the session's notices while it runs, a Pi or a landing runner: pid and start time
(`procStart`); `NO_PROCESS` when none does.

<a id="interface-Grant"></a>

**`Grant`** · `packages/agent-factory/src/agents/tool-server.ts:60` · type · ×0 files · ×0 uses

```ts
export type Grant
```

<a id="interface-deliveryRecordPath"></a>

**`deliveryRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:144-146` · function · ×0 files · ×0 uses

```ts
export function deliveryRecordPath(session: string): string
```
