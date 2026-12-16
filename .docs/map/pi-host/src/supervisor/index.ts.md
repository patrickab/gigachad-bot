# `pi-host/src/supervisor/index.ts`

Session supervisor: one `pi --mode rpc` child per live session, attach with replay, many clients, idle eviction.

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/host/index.ts`](../host/index.ts.md)
- [`pi-host/src/host/local/index.ts`](../host/local/index.ts.md)
- [`pi-host/src/sidecar.ts`](../sidecar.ts.md)
- [`pi-host/src/supervisor/config.ts`](config.ts.md)
- [`pi-host/src/supervisor/host.ts`](host.ts.md)
- [`pi-host/src/supervisor/resume.ts`](resume.ts.md)

## Imported by

- [`pi-host/src/catalog/index.ts`](../catalog/index.ts.md)
- [`pi-host/src/catalog/sessions.ts`](../catalog/sessions.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/supervisor/host.ts`](host.ts.md)
- [`pi-host/src/supervisor/session.ts`](session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveStatus`](#interface-LiveStatus) | type | ×3 | ×4 |  | `pi-host/src/supervisor/index.ts:26` |
| [`LiveSessions`](#interface-LiveSessions) | interface | ×2 | ×9 | What the catalog needs to know about running sessions. | `pi-host/src/supervisor/index.ts:29-34` |
| [`SocketData`](#interface-SocketData) | type | ×2 | ×7 |  | `pi-host/src/supervisor/index.ts:20` |
| [`Supervisor`](#interface-Supervisor) | interface | ×2 | ×3 |  | `pi-host/src/supervisor/index.ts:36-48` |
| [`Health`](#interface-Health) | type | ×1 | ×1 |  | `pi-host/src/supervisor/index.ts:24` |
| [`createSupervisor`](#interface-createSupervisor) | function | ×1 | ×1 | Start the supervisor on whatever Pi version the host has installed: Pi updates on its own schedule. | `pi-host/src/supervisor/index.ts:60-66` |
| [`LiveSessionHealth`](#interface-LiveSessionHealth) | type | ×0 | ×0 | One live session in `GET /health`. | `pi-host/src/supervisor/index.ts:23` |
| [`SupervisorOptions`](#interface-SupervisorOptions) | type | ×0 | ×0 |  | `pi-host/src/supervisor/index.ts:50-57` |

<a id="interface-LiveStatus"></a>

**`LiveStatus`** · `pi-host/src/supervisor/index.ts:26` · type · ×3 files · ×4 uses

```ts
export type LiveStatus
```

<a id="interface-LiveSessions"></a>

**`LiveSessions`** · `pi-host/src/supervisor/index.ts:29-34` · interface · ×2 files · ×9 uses

```ts
export interface LiveSessions
```

What the catalog needs to know about running sessions.

<a id="interface-SocketData"></a>

**`SocketData`** · `pi-host/src/supervisor/index.ts:20` · type · ×2 files · ×7 uses

```ts
export type SocketData
```

<a id="interface-Supervisor"></a>

**`Supervisor`** · `pi-host/src/supervisor/index.ts:36-48` · interface · ×2 files · ×3 uses

```ts
export interface Supervisor extends LiveSessions
```

<a id="interface-Health"></a>

**`Health`** · `pi-host/src/supervisor/index.ts:24` · type · ×1 files · ×1 uses

```ts
export type Health
```

<a id="interface-createSupervisor"></a>

**`createSupervisor`** · `pi-host/src/supervisor/index.ts:60-66` · function · ×1 files · ×1 uses

```ts
export async function createSupervisor(options: SupervisorOptions = {}): Promise<Supervisor>
```

Start the supervisor on whatever Pi version the host has installed: Pi updates on its own schedule.

<a id="interface-LiveSessionHealth"></a>

**`LiveSessionHealth`** · `pi-host/src/supervisor/index.ts:23` · type · ×0 files · ×0 uses

```ts
export type LiveSessionHealth
```

One live session in `GET /health`.

<a id="interface-SupervisorOptions"></a>

**`SupervisorOptions`** · `pi-host/src/supervisor/index.ts:50-57` · type · ×0 files · ×0 uses

```ts
export type SupervisorOptions
```
