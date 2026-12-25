# `packages/agent-factory/src/agents/tool-server.ts`

Client of the machine-wide tool server: starts it when needed and grants or revokes a thread's access to factory tools.

An engine thread the factory launches needs a grant naming the factory tools it may call; the committer's thread, which has none, works without a bound one. Launchers and the command line get, bind and revoke such grants here, without caring whether the server process already runs or is of an older release. It also defines the files that say which role a thread has and which threads act as supervisor.

Consumes:
- The tool server process, over a local control socket with one JSON line each way per connection
- The current release's factory root, which the server is started from

Provides:
- A tool server handle for launching one thread
- Granting, binding and revoking tool access, and waking a thread with one line
- Replacement of a server of another release by a client of the current one
- The location and shape of thread records and supervisor bindings; a thread record is also read by the shell of a reading thread (`src/pi/thread-shell.ts`), with the path layout from `src/base/thread-record.ts`

Invariants:
- A grant is obtained from the process before the launch, because the library's issue step is synchronous; the handle issues exactly that grant, once
- Only one caller starts the process: others who find the lock held wait for it
- A client of a release other than the current one never replaces the server
- `bind` and `revokeGrant` never replace the server: the grant lives in the process that issued it
- A session is meant to have a thread record or a supervisor binding, not both; binding does not check it, and a tool call of a session with both runs as the thread record's role

State:
- `<factory home>/tool-server/`: socket, kept ports, bound tokens, lock and log
- `<factory home>/threads/<engine session id>.json`: role, system prompt, values and launching release of a thread
- `<factory home>/supervisors/<session id>.json`: supervisor bindings, keyed by gigachad's thread id

Facts:
- The server's release is read from the lock holder's command line, so it works for servers that report nothing
- A server that refuses `retire` predates it and is ended with SIGTERM, which aborts its running calls and loses unbound grants
- The `--started-by` argument is needed: `spawnDetached` waits forever for a child whose command line equals its parent's, as when a retiring server starts one of its own release
- Without a `releases/current` link every checkout counts as current, so two sharing a factory home replace each other's server
- Every request starts the process when none listens, a revoke included
- The handle cannot set status lines or raise notices: only tools inside the process can
- The handle refuses a wake that carries more than a line: the control protocol, which older releases speak too, has no field for it
- A start that fails or exceeds 30 seconds throws with the end of the server's log

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-grants.ts`](../actions/actions-grants.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](tool-server-runner.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](../pi/brainstorm-session.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/thread-supervisors.ts`](../pi/thread-supervisors.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×5 | ×6 |  | `packages/agent-factory/src/agents/tool-server.ts:35` |
| [`readSupervisorBinding`](#interface-readSupervisorBinding) | function | ×4 | ×6 | The supervisor binding of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:120-122` |
| [`threadRecordPath`](#interface-threadRecordPath) | function | ×3 | ×3 |  | `packages/agent-factory/src/agents/tool-server.ts:85-87` |
| [`ThreadRecord`](#interface-ThreadRecord) | type | ×2 | ×6 | The assignment file shape of a pi-slot host plus the thread's workspace as given (a symlink is not resolved). | `packages/agent-factory/src/agents/tool-server.ts:68` |
| [`dropDeliveryRecord`](#interface-dropDeliveryRecord) | function | ×2 | ×5 | Ends the delivery to the session outside its own process. | `packages/agent-factory/src/agents/tool-server.ts:148-150` |
| [`readDeliveryRecord`](#interface-readDeliveryRecord) | function | ×2 | ×2 | The delivery record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:125-127` |
| [`readThreadRecord`](#interface-readThreadRecord) | function | ×2 | ×2 | The thread record of the engine session; null when it has none. | `packages/agent-factory/src/agents/tool-server.ts:115-117` |
| [`supervisorBindingPath`](#interface-supervisorBindingPath) | function | ×2 | ×3 |  | `packages/agent-factory/src/agents/tool-server.ts:93-95` |
| [`ControlAnswer`](#interface-ControlAnswer) | type | ×1 | ×2 | `grant` and `mcpServer` answer `issue` only; a refusal's `code` is `failed` unless given. | `packages/agent-factory/src/agents/tool-server.ts:55` |
| [`ControlRequest`](#interface-ControlRequest) | type | ×1 | ×2 |  | `packages/agent-factory/src/agents/tool-server.ts:47-52` |
| [`SupervisorBinding`](#interface-SupervisorBinding) | type | ×1 | ×1 | A thread bound as the factory's supervisor, keyed by gigachad's id of it (`session`); `engineSession`: the engine's id… | `packages/agent-factory/src/agents/tool-server.ts:62` |
| [`bindGrant`](#interface-bindGrant) | function | ×1 | ×1 | Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`: the… | `packages/agent-factory/src/agents/tool-server.ts:203-205` |
| [`deliveryRecordsDir`](#interface-deliveryRecordsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:97-99` |
| [`issueGrant`](#interface-issueGrant) | function | ×1 | ×1 | A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks. | `packages/agent-factory/src/agents/tool-server.ts:194-197` |
| [`recordDelivery`](#interface-recordDelivery) | function | ×1 | ×2 | Records this process as the one delivering the session's notices, and starts the tool server that follows it when none… | `packages/agent-factory/src/agents/tool-server.ts:135-145` |
| [`revokeGrant`](#interface-revokeGrant) | function | ×1 | ×1 | Drops an issued, unbound grant; one that is bound or gone is no error (`revokeSession` drops a bound one). | `packages/agent-factory/src/agents/tool-server.ts:208-210` |
| [`revokeSession`](#interface-revokeSession) | function | ×1 | ×1 | Drops every token bound to the session, on both servers, and its supervisor binding. | `packages/agent-factory/src/agents/tool-server.ts:213-215` |
| [`revokeThread`](#interface-revokeThread) | function | ×1 | ×1 | Drops the session's tokens and its thread record. | `packages/agent-factory/src/agents/tool-server.ts:188-191` |
| [`supervisorBindingsDir`](#interface-supervisorBindingsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/agents/tool-server.ts:89-91` |
| [`toolServerFor`](#interface-toolServerFor) | function | ×1 | ×1 | A `ToolServer` whose one `issue` answers `grant`, obtained from the running process (started when needed). | `packages/agent-factory/src/agents/tool-server.ts:153-185` |
| [`toolServerPaths`](#interface-toolServerPaths) | function | ×1 | ×1 | The tool server's files: control socket, kit state, kept port, pid lock and log. | `packages/agent-factory/src/agents/tool-server.ts:71-83` |
| [`DeliveryRecord`](#interface-DeliveryRecord) | type | ×0 | ×0 | The Pi process that delivers the session's notices while it runs: its pid and start time (`procStart`). | `packages/agent-factory/src/agents/tool-server.ts:65` |
| [`Grant`](#interface-Grant) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-server.ts:45` |
| [`deliveryRecordPath`](#interface-deliveryRecordPath) | function | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-server.ts:101-103` |

<a id="interface-TOOL_SERVER_NAME"></a>

**`TOOL_SERVER_NAME`** · `packages/agent-factory/src/agents/tool-server.ts:35` · constant · ×5 files · ×6 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-readSupervisorBinding"></a>

**`readSupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:120-122` · function · ×4 files · ×6 uses

```ts
export function readSupervisorBinding(session: string): Promise<SupervisorBinding | null>
```

The supervisor binding of the engine session; null when it has none.

<a id="interface-threadRecordPath"></a>

**`threadRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:85-87` · function · ×3 files · ×3 uses

```ts
export function threadRecordPath(session: string): string
```

<a id="interface-ThreadRecord"></a>

**`ThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:68` · type · ×2 files · ×6 uses

```ts
export type ThreadRecord
```

The assignment file shape of a pi-slot host plus the thread's workspace as given (a symlink is not resolved).

<a id="interface-dropDeliveryRecord"></a>

**`dropDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:148-150` · function · ×2 files · ×5 uses

```ts
export async function dropDeliveryRecord(session: string): Promise<void>
```

Ends the delivery to the session outside its own process.

<a id="interface-readDeliveryRecord"></a>

**`readDeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:125-127` · function · ×2 files · ×2 uses

```ts
export function readDeliveryRecord(session: string): Promise<DeliveryRecord | null>
```

The delivery record of the engine session; null when it has none.

<a id="interface-readThreadRecord"></a>

**`readThreadRecord`** · `packages/agent-factory/src/agents/tool-server.ts:115-117` · function · ×2 files · ×2 uses

```ts
export function readThreadRecord(session: string): Promise<ThreadRecord | null>
```

The thread record of the engine session; null when it has none.

<a id="interface-supervisorBindingPath"></a>

**`supervisorBindingPath`** · `packages/agent-factory/src/agents/tool-server.ts:93-95` · function · ×2 files · ×3 uses

```ts
export function supervisorBindingPath(session: string): string
```

<a id="interface-ControlAnswer"></a>

**`ControlAnswer`** · `packages/agent-factory/src/agents/tool-server.ts:55` · type · ×1 files · ×2 uses

```ts
export type ControlAnswer
```

`grant` and `mcpServer` answer `issue` only; a refusal's `code` is `failed` unless given.

<a id="interface-ControlRequest"></a>

**`ControlRequest`** · `packages/agent-factory/src/agents/tool-server.ts:47-52` · type · ×1 files · ×2 uses

```ts
export type ControlRequest
```

<a id="interface-SupervisorBinding"></a>

**`SupervisorBinding`** · `packages/agent-factory/src/agents/tool-server.ts:62` · type · ×1 files · ×1 uses

```ts
export type SupervisorBinding
```

A thread bound as the factory's supervisor, keyed by gigachad's id of it (`session`); `engineSession`: the engine's
id of the thread where it differs (a moved thread), absent means `session`; `seen`: per brainstorm log, the last seq
its digest told it.

<a id="interface-bindGrant"></a>

**`bindGrant`** · `packages/agent-factory/src/agents/tool-server.ts:203-205` · function · ×1 files · ×1 uses

```ts
export async function bindGrant(grant: string, session: string, engineSession?: string): Promise<void>
```

Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`:
the engine's id of a supervisor thread whose `session` is gigachad's alias of it.

<a id="interface-deliveryRecordsDir"></a>

**`deliveryRecordsDir`** · `packages/agent-factory/src/agents/tool-server.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function deliveryRecordsDir(): string
```

<a id="interface-issueGrant"></a>

**`issueGrant`** · `packages/agent-factory/src/agents/tool-server.ts:194-197` · function · ×1 files · ×1 uses

```ts
export async function issueGrant(grant: Grant): Promise<{ grant: string; mcpServer: McpServer }>
```

A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks.

<a id="interface-recordDelivery"></a>

**`recordDelivery`** · `packages/agent-factory/src/agents/tool-server.ts:135-145` · function · ×1 files · ×2 uses

```ts
export async function recordDelivery(session: string): Promise<void>
```

Records this process as the one delivering the session's notices, and starts the tool server that follows it when
none runs. Called at every look: a server that cannot start is tried again only after `DELIVERY_START_INTERVAL_MS`.

<a id="interface-revokeGrant"></a>

**`revokeGrant`** · `packages/agent-factory/src/agents/tool-server.ts:208-210` · function · ×1 files · ×1 uses

```ts
export async function revokeGrant(grant: string): Promise<void>
```

Drops an issued, unbound grant; one that is bound or gone is no error (`revokeSession` drops a bound one).

<a id="interface-revokeSession"></a>

**`revokeSession`** · `packages/agent-factory/src/agents/tool-server.ts:213-215` · function · ×1 files · ×1 uses

```ts
export async function revokeSession(session: string): Promise<void>
```

Drops every token bound to the session, on both servers, and its supervisor binding.

<a id="interface-revokeThread"></a>

**`revokeThread`** · `packages/agent-factory/src/agents/tool-server.ts:188-191` · function · ×1 files · ×1 uses

```ts
export async function revokeThread(session: SessionId): Promise<void>
```

Drops the session's tokens and its thread record.

<a id="interface-supervisorBindingsDir"></a>

**`supervisorBindingsDir`** · `packages/agent-factory/src/agents/tool-server.ts:89-91` · function · ×1 files · ×1 uses

```ts
export function supervisorBindingsDir(): string
```

<a id="interface-toolServerFor"></a>

**`toolServerFor`** · `packages/agent-factory/src/agents/tool-server.ts:153-185` · function · ×1 files · ×1 uses

```ts
export async function toolServerFor(grant: Grant): Promise<ToolServer>
```

A `ToolServer` whose one `issue` answers `grant`, obtained from the running process (started when needed).

<a id="interface-toolServerPaths"></a>

**`toolServerPaths`** · `packages/agent-factory/src/agents/tool-server.ts:71-83` · function · ×1 files · ×1 uses

```ts
export function toolServerPaths()
```

The tool server's files: control socket, kit state, kept port, pid lock and log.

<a id="interface-DeliveryRecord"></a>

**`DeliveryRecord`** · `packages/agent-factory/src/agents/tool-server.ts:65` · type · ×0 files · ×0 uses

```ts
export type DeliveryRecord
```

The Pi process that delivers the session's notices while it runs: its pid and start time (`procStart`).

<a id="interface-Grant"></a>

**`Grant`** · `packages/agent-factory/src/agents/tool-server.ts:45` · type · ×0 files · ×0 uses

```ts
export type Grant
```

<a id="interface-deliveryRecordPath"></a>

**`deliveryRecordPath`** · `packages/agent-factory/src/agents/tool-server.ts:101-103` · function · ×0 files · ×0 uses

```ts
export function deliveryRecordPath(session: string): string
```
