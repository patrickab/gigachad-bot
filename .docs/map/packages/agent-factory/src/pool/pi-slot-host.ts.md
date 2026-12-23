# `packages/agent-factory/src/pool/pi-slot-host.ts`

The caller side of a pi-slot's host: `startAgent` runs one agent in the slot's warm pi (`pi-slot-host-runner.ts`).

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
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEvent`](#interface-PiEvent) | type | ×10 | ×29 | One object of pi's rpc stdout, unchanged. | `packages/agent-factory/src/pool/pi-slot-host.ts:38` |
| [`Assignment`](#interface-Assignment) | interface | ×3 | ×6 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:26-35` |
| [`isAssistantEnd`](#interface-isAssistantEnd) | constant | ×3 | ×3 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:337` |
| [`AgentRun`](#interface-AgentRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:50-58` |
| [`RunEnd`](#interface-RunEnd) | interface | ×2 | ×6 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:40-43` |
| [`SlotWait`](#interface-SlotWait) | interface | ×2 | ×2 | When a launch asked for its pi-slot and when it got it, ISO. | `packages/agent-factory/src/pool/pi-slot-host.ts:298-301` |
| [`recordLaunch`](#interface-recordLaunch) | function | ×2 | ×2 | Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the… | `packages/agent-factory/src/pool/pi-slot-host.ts:343-377` |
| [`startAgent`](#interface-startAgent) | function | ×2 | ×2 | Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed. | `packages/agent-factory/src/pool/pi-slot-host.ts:136-152` |
| [`CallerLine`](#interface-CallerLine) | type | ×1 | ×2 | What the caller sends the host. | `packages/agent-factory/src/pool/pi-slot-host.ts:61-66` |
| [`HostLine`](#interface-HostLine) | type | ×1 | ×1 | What the host sends the caller; `handled` counts the assignment and the messages the host took so far. | `packages/agent-factory/src/pool/pi-slot-host.ts:69-74` |
| [`LaunchRecord`](#interface-LaunchRecord) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/pi-slot-host.ts:304-307` |
| [`RATE_LIMIT_PATTERN`](#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:311` |
| [`codeStamp`](#interface-codeStamp) | function | ×1 | ×1 | The code a host runs: `pi` on PATH, the factory's release and every factory extension source. | `packages/agent-factory/src/pool/pi-slot-host.ts:120-125` |
| [`hostPaths`](#interface-hostPaths) | function | ×1 | ×1 | The files of a slot's host, all in its own folder `dirname(hostLock)`. | `packages/agent-factory/src/pool/pi-slot-host.ts:92-102` |
| [`HostFile`](#interface-HostFile) | interface | ×0 | ×0 | The contents of `host.json`, written once the host listens. | `packages/agent-factory/src/pool/pi-slot-host.ts:77-80` |
| [`HostLease`](#interface-HostLease) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:45-48` |
| [`LaunchSubject`](#interface-LaunchSubject) | interface | ×0 | ×0 | Whom a launch works for, as its run facts name it; `agent` is its `&lt;type>:&lt;id>` handle. | `packages/agent-factory/src/pool/pi-slot-host.ts:290-295` |

<a id="interface-PiEvent"></a>

**`PiEvent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:38` · type · ×10 files · ×29 uses

```ts
export type PiEvent
```

One object of pi's rpc stdout, unchanged.

<a id="interface-Assignment"></a>

**`Assignment`** · `packages/agent-factory/src/pool/pi-slot-host.ts:26-35` · interface · ×3 files · ×6 uses

```ts
export interface Assignment
```

<a id="interface-isAssistantEnd"></a>

**`isAssistantEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:337` · constant · ×3 files · ×3 uses

```ts
export const isAssistantEnd
```

<a id="interface-AgentRun"></a>

**`AgentRun`** · `packages/agent-factory/src/pool/pi-slot-host.ts:50-58` · interface · ×2 files · ×3 uses

```ts
export interface AgentRun
```

<a id="interface-RunEnd"></a>

**`RunEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:40-43` · interface · ×2 files · ×6 uses

```ts
export interface RunEnd
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `packages/agent-factory/src/pool/pi-slot-host.ts:298-301` · interface · ×2 files · ×2 uses

```ts
export interface SlotWait
```

When a launch asked for its pi-slot and when it got it, ISO.

<a id="interface-recordLaunch"></a>

**`recordLaunch`** · `packages/agent-factory/src/pool/pi-slot-host.ts:343-377` · function · ×2 files · ×2 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the
answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

<a id="interface-startAgent"></a>

**`startAgent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:136-152` · function · ×2 files · ×2 uses

```ts
export async function startAgent(lease: HostLease, assignment: Assignment): Promise<AgentRun>
```

Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed.

<a id="interface-CallerLine"></a>

**`CallerLine`** · `packages/agent-factory/src/pool/pi-slot-host.ts:61-66` · type · ×1 files · ×2 uses

```ts
export type CallerLine
```

What the caller sends the host.

<a id="interface-HostLine"></a>

**`HostLine`** · `packages/agent-factory/src/pool/pi-slot-host.ts:69-74` · type · ×1 files · ×1 uses

```ts
export type HostLine
```

What the host sends the caller; `handled` counts the assignment and the messages the host took so far.

<a id="interface-LaunchRecord"></a>

**`LaunchRecord`** · `packages/agent-factory/src/pool/pi-slot-host.ts:304-307` · interface · ×1 files · ×2 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

<a id="interface-RATE_LIMIT_PATTERN"></a>

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/pool/pi-slot-host.ts:311` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```

<a id="interface-codeStamp"></a>

**`codeStamp`** · `packages/agent-factory/src/pool/pi-slot-host.ts:120-125` · function · ×1 files · ×1 uses

```ts
export function codeStamp(): string
```

The code a host runs: `pi` on PATH, the factory's release and every factory extension source.

<a id="interface-hostPaths"></a>

**`hostPaths`** · `packages/agent-factory/src/pool/pi-slot-host.ts:92-102` · function · ×1 files · ×1 uses

```ts
export function hostPaths(hostLock: string)
```

The files of a slot's host, all in its own folder `dirname(hostLock)`.

<a id="interface-HostFile"></a>

**`HostFile`** · `packages/agent-factory/src/pool/pi-slot-host.ts:77-80` · interface · ×0 files · ×0 uses

```ts
export interface HostFile
```

The contents of `host.json`, written once the host listens.

<a id="interface-HostLease"></a>

**`HostLease`** · `packages/agent-factory/src/pool/pi-slot-host.ts:45-48` · interface · ×0 files · ×0 uses

```ts
export interface HostLease
```

<a id="interface-LaunchSubject"></a>

**`LaunchSubject`** · `packages/agent-factory/src/pool/pi-slot-host.ts:290-295` · interface · ×0 files · ×0 uses

```ts
export interface LaunchSubject
```

Whom a launch works for, as its run facts name it; `agent` is its `<type>:<id>` handle.
