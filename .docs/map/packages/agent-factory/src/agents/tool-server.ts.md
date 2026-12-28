# `packages/agent-factory/src/agents/tool-server.ts`

Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools.

An engine thread the factory launches needs a grant naming the factory tools it may call; the committer's thread, which has none, works without a bound one. Launchers and the command line get, bind and revoke such grants here, without caring whether the server process already runs or is of an older release. The client of the message pools sends its requests through here too. It also defines the files that say which role a thread has and which threads act as supervisor.

Consumes:
- The tool server process, over a local control socket with one JSON line each way per connection
- The current release's factory root, which the server is started from

Provides:
- A tool server handle for launching one thread
- Granting, binding and revoking tool access, and waking a thread with one line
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
- A server that refuses `retire` predates it and is ended with SIGTERM, which aborts its running calls and loses unbound grants
- The `--started-by` argument is needed: `spawnDetached` waits forever for a child whose command line equals its parent's, as when a retiring server starts one of its own release
- Without a `releases/current` link every checkout counts as current, so two sharing a factory home replace each other's server
- Every request starts the process when none listens, a revoke included
- The handle cannot set status lines or raise notices: only tools inside the process can
- The handle refuses a wake that carries more than a line: the control protocol, which older releases speak too, has no field for it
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
| [`readThreadRecord`](#interface-readThreadRecord) | function | ×10 | ×14 | The thread record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:160-162` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×6 | ×9 |  | `packages/agent-factory/src/agents/tool-server.ts:48` |
| [`readSupervisorBinding`](#interface-readSupervisorBinding) | function | ×5 | ×8 | The supervisor binding of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:170-172` |
| [`ThreadRecord`](#interface-ThreadRecord) | type | ×4 | ×11 | The assignment file shape (`base/agent-values.ts`) plus the thread's workspace as given (a symlink is not resolved).… | `packages/agent-factory/src/agents/tool-server.ts:99-109` |
| [`toolServerPaths`](#interface-toolServerPaths) | function | ×4 | ×4 | The tool server's files: control socket, kit state, kept port, message store, pid lock and log. | `packages/agent-factory/src/agents/tool-server.ts:115-128` |
| [`readDeliveryRecord`](#interface-readDeliveryRecord) | function | ×3 | ×3 | The delivery record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:175-177` |
| [`threadContract`](#interface-threadContract) | function | ×3 | ×4 | The contract `name` as the thread of `record` was started with it; undefined when it has no such tool. | `packages/agent-factory/src/agents/tool-server.ts:165-167` |
| [`control`](#interface-control) | function | ×2 | ×3 | Sends one request to the running process, starting it when none listens; a refused request throws the refusal's code.… | `packages/agent-factory/src/agents/tool-server.ts:292-301` |
| [`dropDeliveryRecord`](#interface-dropDeliveryRecord) | function | ×2 | ×5 | Ends the delivery to the session outside its own process. | `packages/agent-factory/src/agents/tool-server.ts:206-208` |
| [`recordDelivery`](#interface-recordDelivery) | function | ×2 | ×3 | Records this process as the one delivering the session's notices, and starts the tool server that follows it when none… | `packages/agent-factory/src/agents/tool-server.ts:185-195` |
| [`revokeThread`](#interface-revokeThread) | function | ×2 | ×3 | Drops the session's tokens and its thread record. | `packages/agent-factory/src/agents/tool-server.ts:246-249` |
| [`supervisorBindingPath`](#interface-supervisorBindingPath) | function | ×2 | ×4 |  | `packages/agent-factory/src/agents/tool-server.ts:138-140` |
| [`threadRecordPath`](#interface-threadRecordPath) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/tool-server.ts:130-132` |
| [`ControlAnswer`](#interface-ControlAnswer) | type | ×1 | ×4 | `grant` and `mcpServer` answer `issue` only, `result` `messages` only; a refusal's `code` is `failed` unless given. | `packages/agent-factory/src/agents/tool-server.ts:73` |
| [`ControlRequest`](#interface-ControlRequest) | type | ×1 | ×3 |  | `packages/agent-factory/src/agents/tool-server.ts:63-70` |
| [`GRANT_BIND_TIMEOUT_MS`](#interface-GRANT_BIND_TIMEOUT_MS) | constant | ×1 | ×1 | How long a retiring process waits for its issued grants to be bound or revoked. | `packages/agent-factory/src/agents/tool-server.ts:52` |
| [`MESSAGE_STORE_FILE`](#interface-MESSAGE_STORE_FILE) | constant | ×1 | ×1 | The message store in the folder of its holder. | `packages/agent-factory/src/agents/tool-server.ts:112` |
| [`SupervisorBinding`](#interface-SupervisorBinding) | type | ×1 | ×1 | A thread bound as the factory's supervisor, keyed by gigachad's id of it (`session`); `engineSession`: the engine's id… | `packages/agent-factory/src/agents/tool-server.ts:80` |
| [`ToolServerGoneError`](#interface-ToolServerGoneError) | class | ×1 | ×1 | The process ended before it answered; `isSent`: it may have carried the request out. | `packages/agent-factory/src/agents/tool-server.ts:279-286` |
| [`bindGrant`](#interface-bindGrant) | function | ×1 | ×1 | Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`: the… | `packages/agent-factory/src/agents/tool-server.ts:261-263` |
| [`controlLine`](#interface-controlLine) | function | ×1 | ×1 | `value` as one line of the control protocol. U+2028 and U+2029 are escaped: JSON leaves them as they are, but Bun's… | `packages/agent-factory/src/agents/tool-server.ts:307-310` |
| [`deliveryRecordsDir`](#interface-deliveryRecordsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:142-144` |
| [`ensureDeliveryRecord`](#interface-ensureDeliveryRecord) | function | ×1 | ×1 | Has the tool server look for the session's notices, unless a binding or a record says already who does. | `packages/agent-factory/src/agents/tool-server.ts:198-203` |
| [`ensureToolServer`](#interface-ensureToolServer) | function | ×1 | ×1 | Has a process listen; `isReplacing`: one of another release gives way when this process is of the current one. | `packages/agent-factory/src/agents/tool-server.ts:378-400` |
| [`issueGrant`](#interface-issueGrant) | function | ×1 | ×1 | A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks. | `packages/agent-factory/src/agents/tool-server.ts:252-255` |
| [`revokeGrant`](#interface-revokeGrant) | function | ×1 | ×1 | Drops the grant's token, bound or not; a gone one is no error. A restarted server no longer knows the id: a grant bound… | `packages/agent-factory/src/agents/tool-server.ts:269-271` |
| [`revokeSession`](#interface-revokeSession) | function | ×1 | ×1 | Drops every token bound to the session, on both servers, and its supervisor binding. | `packages/agent-factory/src/agents/tool-server.ts:274-276` |
| [`supervisorBindingsDir`](#interface-supervisorBindingsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:134-136` |
| [`toolServerFor`](#interface-toolServerFor) | function | ×1 | ×1 | A `ToolServer` whose one `issue` answers `grant`, obtained from the running process (started when needed). | `packages/agent-factory/src/agents/tool-server.ts:211-243` |
| [`DeliveryRecord`](#interface-DeliveryRecord) | type | ×0 | ×0 | The process delivering the session's notices while it runs, a Pi or a landing runner: pid and start time (`procStart`);… | `packages/agent-factory/src/agents/tool-server.ts:86` |
| [`Grant`](#interface-Grant) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-server.ts:61` |
| [`deliveryRecordPath`](#interface-deliveryRecordPath) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-server.ts:146-148` |

<a id="interface-readThreadRecord"></a>

**`readThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:160-162` · function · ×10 files · ×14 uses

```ts
export function readThreadRecord(session: string): Promise<ThreadRecord | null>
```

The thread record of the engine session; null when it has none.

<a id="interface-TOOL_SERVER_NAME"></a>

**`TOOL_SERVER_NAME`** · `packages/agent-factory/src/agents/tool-server.ts:48` · constant · ×6 files · ×9 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-readSupervisorBinding"></a>

**`readSupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:170-172` · function · ×5 files · ×8 uses

```ts
export function readSupervisorBinding(session: string): Promise<SupervisorBinding | null>
```

The supervisor binding of the engine session; null when it has none.

<a id="interface-ThreadRecord"></a>

**`ThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:99-109` · type · ×4 files · ×11 uses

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

**`toolServerPaths`** · `packages/agent-factory/src/agents/tool-server.ts:115-128` · function · ×4 files · ×4 uses

```ts
export function toolServerPaths()
```

The tool server's files: control socket, kit state, kept port, message store, pid lock and log.

<a id="interface-readDeliveryRecord"></a>

**`readDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:175-177` · function · ×3 files · ×3 uses

```ts
export function readDeliveryRecord(session: string): Promise<DeliveryRecord | null>
```

The delivery record of the engine session; null when it has none.

<a id="interface-threadContract"></a>

**`threadContract`** · `packages/agent-factory/src/agents/tool-server.ts:165-167` · function · ×3 files · ×4 uses

```ts
export function threadContract(record: ThreadRecord | null, name: string): AgentContract<unknown> | undefined
```

The contract `name` as the thread of `record` was started with it; undefined when it has no such tool.

<a id="interface-control"></a>

**`control`** · `packages/agent-factory/src/agents/tool-server.ts:292-301` · function · ×2 files · ×3 uses

```ts
export async function control(request: ControlRequest, signal?: AbortSignal): Promise<Extract<ControlAnswer, { ok: true }>>
```

Sends one request to the running process, starting it when none listens; a refused request throws the refusal's code.
`signal` ends the wait for the answer, not what the process does.

<a id="interface-dropDeliveryRecord"></a>

**`dropDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:206-208` · function · ×2 files · ×5 uses

```ts
export async function dropDeliveryRecord(session: string): Promise<void>
```

Ends the delivery to the session outside its own process.

<a id="interface-recordDelivery"></a>

**`recordDelivery`** · `packages/agent-factory/src/agents/tool-server.ts:185-195` · function · ×2 files · ×3 uses

```ts
export async function recordDelivery(session: string): Promise<void>
```

Records this process as the one delivering the session's notices, and starts the tool server that follows it when
none runs. Called at every look: a server that cannot start is tried again only after `DELIVERY_START_INTERVAL_MS`.

<a id="interface-revokeThread"></a>

**`revokeThread`** · `packages/agent-factory/src/agents/tool-server.ts:246-249` · function · ×2 files · ×3 uses

```ts
export async function revokeThread(session: SessionId): Promise<void>
```

Drops the session's tokens and its thread record.

<a id="interface-supervisorBindingPath"></a>

**`supervisorBindingPath`** · `packages/agent-factory/src/agents/tool-server.ts:138-140` · function · ×2 files · ×4 uses

```ts
export function supervisorBindingPath(session: string): string
```

<a id="interface-threadRecordPath"></a>

**`threadRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:130-132` · function · ×2 files · ×2 uses

```ts
export function threadRecordPath(session: string): string
```

<a id="interface-ControlAnswer"></a>

**`ControlAnswer`** · `packages/agent-factory/src/agents/tool-server.ts:73` · type · ×1 files · ×4 uses

```ts
export type ControlAnswer
```

`grant` and `mcpServer` answer `issue` only, `result` `messages` only; a refusal's `code` is `failed` unless given.

<a id="interface-ControlRequest"></a>

**`ControlRequest`** · `packages/agent-factory/src/agents/tool-server.ts:63-70` · type · ×1 files · ×3 uses

```ts
export type ControlRequest
```

<a id="interface-GRANT_BIND_TIMEOUT_MS"></a>

**`GRANT_BIND_TIMEOUT_MS`** · `packages/agent-factory/src/agents/tool-server.ts:52` · constant · ×1 files · ×1 uses

```ts
export const GRANT_BIND_TIMEOUT_MS
```

How long a retiring process waits for its issued grants to be bound or revoked.

<a id="interface-MESSAGE_STORE_FILE"></a>

**`MESSAGE_STORE_FILE`** · `packages/agent-factory/src/agents/tool-server.ts:112` · constant · ×1 files · ×1 uses

```ts
export const MESSAGE_STORE_FILE
```

The message store in the folder of its holder.

<a id="interface-SupervisorBinding"></a>

**`SupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:80` · type · ×1 files · ×1 uses

```ts
export type SupervisorBinding
```

A thread bound as the factory's supervisor, keyed by gigachad's id of it (`session`); `engineSession`: the engine's
id of the thread where it differs (a moved thread), absent means `session`; `seen`: per brainstorm log, the last seq
its digest told it.

<a id="interface-ToolServerGoneError"></a>

**`ToolServerGoneError`** · `packages/agent-factory/src/agents/tool-server.ts:279-286` · class · ×1 files · ×1 uses

```ts
export class ToolServerGoneError extends FactoryError
```

The process ended before it answered; `isSent`: it may have carried the request out.

<a id="interface-bindGrant"></a>

**`bindGrant`** · `packages/agent-factory/src/agents/tool-server.ts:261-263` · function · ×1 files · ×1 uses

```ts
export async function bindGrant(grant: string, session: string, engineSession?: string): Promise<void>
```

Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`:
the engine's id of a supervisor thread whose `session` is gigachad's alias of it.

<a id="interface-controlLine"></a>

**`controlLine`** · `packages/agent-factory/src/agents/tool-server.ts:307-310` · function · ×1 files · ×1 uses

```ts
export function controlLine(value: ControlRequest | ControlAnswer): string
```

`value` as one line of the control protocol. U+2028 and U+2029 are escaped: JSON leaves them as they are, but Bun's
`readline`, which reads the lines on both ends, splits at them.

<a id="interface-deliveryRecordsDir"></a>

**`deliveryRecordsDir`** · `packages/agent-factory/src/agents/tool-server.ts:142-144` · function · ×1 files · ×1 uses

```ts
export function deliveryRecordsDir(): string
```

<a id="interface-ensureDeliveryRecord"></a>

**`ensureDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:198-203` · function · ×1 files · ×1 uses

```ts
export async function ensureDeliveryRecord(session: string): Promise<void>
```

Has the tool server look for the session's notices, unless a binding or a record says already who does.

<a id="interface-ensureToolServer"></a>

**`ensureToolServer`** · `packages/agent-factory/src/agents/tool-server.ts:378-400` · function · ×1 files · ×1 uses

```ts
export async function ensureToolServer({ isReplacing } = { isReplacing: true }): Promise<void>
```

Has a process listen; `isReplacing`: one of another release gives way when this process is of the current one.

<a id="interface-issueGrant"></a>

**`issueGrant`** · `packages/agent-factory/src/agents/tool-server.ts:252-255` · function · ×1 files · ×1 uses

```ts
export async function issueGrant(grant: Grant): Promise<{ grant: string; mcpServer: McpServer }>
```

A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks.

<a id="interface-revokeGrant"></a>

**`revokeGrant`** · `packages/agent-factory/src/agents/tool-server.ts:269-271` · function · ×1 files · ×1 uses

```ts
export async function revokeGrant(grant: string): Promise<void>
```

Drops the grant's token, bound or not; a gone one is no error. A restarted server no longer knows the id: a grant bound
before then goes with `revokeSession` only.

<a id="interface-revokeSession"></a>

**`revokeSession`** · `packages/agent-factory/src/agents/tool-server.ts:274-276` · function · ×1 files · ×1 uses

```ts
export async function revokeSession(session: string): Promise<void>
```

Drops every token bound to the session, on both servers, and its supervisor binding.

<a id="interface-supervisorBindingsDir"></a>

**`supervisorBindingsDir`** · `packages/agent-factory/src/agents/tool-server.ts:134-136` · function · ×1 files · ×1 uses

```ts
export function supervisorBindingsDir(): string
```

<a id="interface-toolServerFor"></a>

**`toolServerFor`** · `packages/agent-factory/src/agents/tool-server.ts:211-243` · function · ×1 files · ×1 uses

```ts
export async function toolServerFor(grant: Grant): Promise<ToolServer>
```

A `ToolServer` whose one `issue` answers `grant`, obtained from the running process (started when needed).

<a id="interface-DeliveryRecord"></a>

**`DeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:86` · type · ×0 files · ×0 uses

```ts
export type DeliveryRecord
```

The process delivering the session's notices while it runs, a Pi or a landing runner: pid and start time
(`procStart`); `NO_PROCESS` when none does.

<a id="interface-Grant"></a>

**`Grant`** · `packages/agent-factory/src/agents/tool-server.ts:61` · type · ×0 files · ×0 uses

```ts
export type Grant
```

<a id="interface-deliveryRecordPath"></a>

**`deliveryRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:146-148` · function · ×0 files · ×0 uses

```ts
export function deliveryRecordPath(session: string): string
```
