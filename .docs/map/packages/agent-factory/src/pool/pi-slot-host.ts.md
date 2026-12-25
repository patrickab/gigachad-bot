# `packages/agent-factory/src/pool/pi-slot-host.ts`

Launches an agent in a work folder's warm Pi process and records the launch, its waits and provider troubles.

This is the caller's side of the per-folder host process that keeps Pi running between agents. It starts the host or replaces an outdated one, hands over the assignment and gives the launcher a handle to message, abort and close the agent. It also writes the facts about each launch that the factory's statistics are built from.

Consumes:
- A lease on a pi-slot or a reading folder: its folder, its host lock and the release to call at the end
- The configured factory extensions: one that is missing makes the launch fail and is named
- Pi's event stream, for retries, abnormal stops and response times

Provides:
- The socket protocol and file layout that the host process in pi-slot-host-runner.ts implements
- Reading a socket's lines so that a reset connection only ends the lines, for both sides of the protocol
- A running agent whose close also calls the release it was given; the task runner and the role child pass one that does nothing and free the folder themselves
- A code stamp (Pi binary, factory release, extension versions) that decides whether a running host is outdated
- Run facts of a launch: the launch itself, slot wait and agent time spans, provider events

Invariants:
- One socket connection is one assignment; a connection lost without a close counts as a close, so a dead caller frees the host
- The launch fact is written before the agent starts, so later facts of the session find its wave
- An end reported by the host counts only when its handled count equals the messages sent so far

State:
- In memory per run: undelivered events and the last end; the events have a single reader

Facts:
- Readline emits its socket's error again: without a handler of its own on the line reader, a peer killed with unread data ends this process
- A host may end between the look at it and the connection, so a failed connection looks once more and then starts a new host
- The socket path must stay under the unix limit of 108 bytes; a long factory home makes launches fail as `invalid`
- `import.meta.dirname` is used because Bun's `import.meta.dir` is wrong when the file is loaded inside Pi
- A release is an exported tree without git, so its commit is read from the `releases/<commit>` folder name; only a checkout asks git
- Time spans are recorded for agents of a wave only
- One failed response records two provider events, `stop_reason` and its kind, so summing kinds counts an incident twice
- A response slower than 180 s counts as a slow response; a retry's clock starts after its delay

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](pi-slot-host-runner.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEvent`](#interface-PiEvent) | type | ×10 | ×31 | One object of pi's rpc stdout, unchanged. | `packages/agent-factory/src/pool/pi-slot-host.ts:40` |
| [`Assignment`](#interface-Assignment) | interface | ×3 | ×6 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:28-37` |
| [`isAssistantEnd`](#interface-isAssistantEnd) | constant | ×3 | ×4 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:362` |
| [`AgentRun`](#interface-AgentRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:52-60` |
| [`RunEnd`](#interface-RunEnd) | interface | ×2 | ×6 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:42-45` |
| [`SlotWait`](#interface-SlotWait) | interface | ×2 | ×3 | When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role. | `packages/agent-factory/src/pool/pi-slot-host.ts:322-326` |
| [`recordLaunch`](#interface-recordLaunch) | function | ×2 | ×2 | Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the… | `packages/agent-factory/src/pool/pi-slot-host.ts:368-402` |
| [`startAgent`](#interface-startAgent) | function | ×2 | ×2 | Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed. | `packages/agent-factory/src/pool/pi-slot-host.ts:138-148` |
| [`CallerLine`](#interface-CallerLine) | type | ×1 | ×2 | What the caller sends the host. | `packages/agent-factory/src/pool/pi-slot-host.ts:63-68` |
| [`HostLine`](#interface-HostLine) | type | ×1 | ×1 | What the host sends the caller; `handled` counts the assignment and the messages the host took so far. | `packages/agent-factory/src/pool/pi-slot-host.ts:71-76` |
| [`LaunchRecord`](#interface-LaunchRecord) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/pi-slot-host.ts:329-332` |
| [`RATE_LIMIT_PATTERN`](#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:336` |
| [`codeStamp`](#interface-codeStamp) | function | ×1 | ×1 | The code a host runs: `pi` on PATH, the factory's release and every factory extension source. | `packages/agent-factory/src/pool/pi-slot-host.ts:122-127` |
| [`hostPaths`](#interface-hostPaths) | function | ×1 | ×1 | The files of a slot's host, all in its own folder `dirname(hostLock)`. | `packages/agent-factory/src/pool/pi-slot-host.ts:94-104` |
| [`readLines`](#interface-readLines) | function | ×1 | ×1 | Hands each line of `socket` to `take`; a connection error only ends the lines, its `close` follows. | `packages/agent-factory/src/pool/pi-slot-host.ts:171-177` |
| [`HostFile`](#interface-HostFile) | interface | ×0 | ×0 | The contents of `host.json`, written once the host listens. | `packages/agent-factory/src/pool/pi-slot-host.ts:79-82` |
| [`HostLease`](#interface-HostLease) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:47-50` |
| [`LaunchSubject`](#interface-LaunchSubject) | interface | ×0 | ×0 | Whom a launch works for, as its run facts name it; `agent` is its `&lt;type>:&lt;id>` handle. | `packages/agent-factory/src/pool/pi-slot-host.ts:314-319` |

<a id="interface-PiEvent"></a>

**`PiEvent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:40` · type · ×10 files · ×31 uses

```ts
export type PiEvent
```

One object of pi's rpc stdout, unchanged.

<a id="interface-Assignment"></a>

**`Assignment`** · `packages/agent-factory/src/pool/pi-slot-host.ts:28-37` · interface · ×3 files · ×6 uses

```ts
export interface Assignment
```

<a id="interface-isAssistantEnd"></a>

**`isAssistantEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:362` · constant · ×3 files · ×4 uses

```ts
export const isAssistantEnd
```

<a id="interface-AgentRun"></a>

**`AgentRun`** · `packages/agent-factory/src/pool/pi-slot-host.ts:52-60` · interface · ×2 files · ×3 uses

```ts
export interface AgentRun
```

<a id="interface-RunEnd"></a>

**`RunEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:42-45` · interface · ×2 files · ×6 uses

```ts
export interface RunEnd
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `packages/agent-factory/src/pool/pi-slot-host.ts:322-326` · interface · ×2 files · ×3 uses

```ts
export interface SlotWait
```

When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role.

<a id="interface-recordLaunch"></a>

**`recordLaunch`** · `packages/agent-factory/src/pool/pi-slot-host.ts:368-402` · function · ×2 files · ×2 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the
answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

<a id="interface-startAgent"></a>

**`startAgent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:138-148` · function · ×2 files · ×2 uses

```ts
export async function startAgent(lease: HostLease, assignment: Assignment): Promise<AgentRun>
```

Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed.

<a id="interface-CallerLine"></a>

**`CallerLine`** · `packages/agent-factory/src/pool/pi-slot-host.ts:63-68` · type · ×1 files · ×2 uses

```ts
export type CallerLine
```

What the caller sends the host.

<a id="interface-HostLine"></a>

**`HostLine`** · `packages/agent-factory/src/pool/pi-slot-host.ts:71-76` · type · ×1 files · ×1 uses

```ts
export type HostLine
```

What the host sends the caller; `handled` counts the assignment and the messages the host took so far.

<a id="interface-LaunchRecord"></a>

**`LaunchRecord`** · `packages/agent-factory/src/pool/pi-slot-host.ts:329-332` · interface · ×1 files · ×2 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

<a id="interface-RATE_LIMIT_PATTERN"></a>

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/pool/pi-slot-host.ts:336` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```

<a id="interface-codeStamp"></a>

**`codeStamp`** · `packages/agent-factory/src/pool/pi-slot-host.ts:122-127` · function · ×1 files · ×1 uses

```ts
export function codeStamp(): string
```

The code a host runs: `pi` on PATH, the factory's release and every factory extension source.

<a id="interface-hostPaths"></a>

**`hostPaths`** · `packages/agent-factory/src/pool/pi-slot-host.ts:94-104` · function · ×1 files · ×1 uses

```ts
export function hostPaths(hostLock: string)
```

The files of a slot's host, all in its own folder `dirname(hostLock)`.

<a id="interface-readLines"></a>

**`readLines`** · `packages/agent-factory/src/pool/pi-slot-host.ts:171-177` · function · ×1 files · ×1 uses

```ts
export function readLines(socket: Socket, take: (line: string) => void): void
```

Hands each line of `socket` to `take`; a connection error only ends the lines, its `close` follows.

<a id="interface-HostFile"></a>

**`HostFile`** · `packages/agent-factory/src/pool/pi-slot-host.ts:79-82` · interface · ×0 files · ×0 uses

```ts
export interface HostFile
```

The contents of `host.json`, written once the host listens.

<a id="interface-HostLease"></a>

**`HostLease`** · `packages/agent-factory/src/pool/pi-slot-host.ts:47-50` · interface · ×0 files · ×0 uses

```ts
export interface HostLease
```

<a id="interface-LaunchSubject"></a>

**`LaunchSubject`** · `packages/agent-factory/src/pool/pi-slot-host.ts:314-319` · interface · ×0 files · ×0 uses

```ts
export interface LaunchSubject
```

Whom a launch works for, as its run facts name it; `agent` is its `<type>:<id>` handle.
