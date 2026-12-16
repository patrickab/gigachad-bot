# `pi-host/src/supervisor`

?

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`config.ts`](supervisor/config.ts.md)                     | Supervisor configuration from the environment. |
| [`host.ts`](supervisor/host.ts.md)                         | The supervisor behind `createSupervisor()`: live session registry, `POST /sessions`, `/ws` multiplexing, eviction, and… |
| [`index.ts`](supervisor/index.ts.md)                       | Session supervisor: one `pi --mode rpc` child per live session, attach with replay, many clients, idle eviction. |
| [`lock.ts`](supervisor/lock.ts.md)                         | The M1 lock a live session holds on its session file, taken and released through the `Host`. |
| [`process-identity.ts`](supervisor/process-identity.ts.md) | Who owns a process id, safe against pid reuse: a pid alone says nothing after a restart or reboot. |
| [`profiles.ts`](supervisor/profiles.ts.md)                 | Per-profile Pi arguments (D4, D9, G1, C5): what a child of each profile loads and may use. Host-agnostic plain data,… |
| [`resume.ts`](supervisor/resume.ts.md)                     | Auto-resume of interrupted runs: a small state file per pi-host process lists the sessions with an active run, the next… |
| [`session.ts`](supervisor/session.ts.md)                   | One live Pi session: a `pi --mode rpc` child, its attached clients and the state replayed on attach and resync. |
| [`spares.ts`](supervisor/spares.ts.md)                     | Spare `coding` children: one started child per directory with a recent user session, handed to the next new session… |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/catalog/`](catalog.md)
- [`pi-host/src/host/`](host.md)
- [`pi-host/src/host/local/`](host/local.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/catalog/`](catalog.md)
- [`pi-host/src/host/local/`](host/local.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveSessions`](supervisor/index.ts.md#interface-LiveSessions) | interface | ×2 | ×9 | What the catalog needs to know about running sessions. | `pi-host/src/supervisor/index.ts:29-34` |
| [`LiveStatus`](supervisor/index.ts.md#interface-LiveStatus) | type | ×1 | ×2 |  | `pi-host/src/supervisor/index.ts:26` |
| [`ResumeState`](supervisor/resume.ts.md#interface-ResumeState) | class | ×1 | ×1 |  | `pi-host/src/supervisor/resume.ts:51-185` |
| [`SocketData`](supervisor/index.ts.md#interface-SocketData) | type | ×1 | ×2 |  | `pi-host/src/supervisor/index.ts:20` |
| [`Supervisor`](supervisor/index.ts.md#interface-Supervisor) | interface | ×1 | ×2 |  | `pi-host/src/supervisor/index.ts:36-48` |
| [`createSupervisor`](supervisor/index.ts.md#interface-createSupervisor) | function | ×1 | ×1 | Start the supervisor on whatever Pi version the host has installed: Pi updates on its own schedule. | `pi-host/src/supervisor/index.ts:60-66` |
| [`loadConfig`](supervisor/config.ts.md#interface-loadConfig) | function | ×1 | ×1 | Configuration from pi-host's environment. | `pi-host/src/supervisor/config.ts:34-49` |
| [`processStartIdentity`](supervisor/process-identity.ts.md#interface-processStartIdentity) | function | ×1 | ×3 | Kernel start time of `pid` qualified by the boot id, null when the process is gone or the platform has no `/proc`. | `pi-host/src/supervisor/process-identity.ts:23-35` |

**`LiveSessions`** · `pi-host/src/supervisor/index.ts:29-34` · interface · ×2 files · ×9 uses

```ts
export interface LiveSessions
```

What the catalog needs to know about running sessions.

**`LiveStatus`** · `pi-host/src/supervisor/index.ts:26` · type · ×1 files · ×2 uses

```ts
export type LiveStatus
```

**`ResumeState`** · `pi-host/src/supervisor/resume.ts:51-185` · class · ×1 files · ×1 uses

```ts
export class ResumeState
```

**`SocketData`** · `pi-host/src/supervisor/index.ts:20` · type · ×1 files · ×2 uses

```ts
export type SocketData
```

**`Supervisor`** · `pi-host/src/supervisor/index.ts:36-48` · interface · ×1 files · ×2 uses

```ts
export interface Supervisor extends LiveSessions
```

**`createSupervisor`** · `pi-host/src/supervisor/index.ts:60-66` · function · ×1 files · ×1 uses

```ts
export async function createSupervisor(options: SupervisorOptions = {}): Promise<Supervisor>
```

Start the supervisor on whatever Pi version the host has installed: Pi updates on its own schedule.

**`loadConfig`** · `pi-host/src/supervisor/config.ts:34-49` · function · ×1 files · ×1 uses

```ts
export function loadConfig(env: NodeJS.ProcessEnv = process.env): SupervisorConfig
```

Configuration from pi-host's environment.

**`processStartIdentity`** · `pi-host/src/supervisor/process-identity.ts:23-35` · function · ×1 files · ×3 uses

```ts
export async function processStartIdentity(pid: number): Promise<string | null>
```

Kernel start time of `pid` qualified by the boot id, null when the process is gone or the platform has no `/proc`.
