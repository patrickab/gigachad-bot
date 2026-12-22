# `packages/harness-bridge/src/pi/service/lifecycle.ts`

Operation group of a session's Pi process lifecycle (contract `pi-engine`, "Durability"): closing idle Pi processes,…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`closeProcessUnlessRunning`](#interface-closeProcessUnlessRunning) | function | ×1 | ×1 | Closes the session's Pi process under its writer lock unless a turn runs; the next turn starts a new process from the… | `packages/harness-bridge/src/pi/service/lifecycle.ts:153-158` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/lifecycle.ts:62` |
| [`IDLE_PROCESS_CLOSE_MS`](#interface-IDLE_PROCESS_CLOSE_MS) | constant | ×0 | ×0 | How long a session's Pi process stays open without a running turn: Pi's cache warming window… | `packages/harness-bridge/src/pi/service/lifecycle.ts:39` |
| [`LIFECYCLE_METHODS`](#interface-LIFECYCLE_METHODS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/lifecycle.ts:32` |

<a id="interface-closeProcessUnlessRunning"></a>

**`closeProcessUnlessRunning`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:153-158` · function · ×1 files · ×1 uses

```ts
export function closeProcessUnlessRunning(sessions: Sessions, id: SessionId): Promise<void>
```

Closes the session's Pi process under its writer lock unless a turn runs; the next turn starts a new process from
the file and the stored setup. A turn that ends later schedules the next idle close.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:62` · unknown · ×1 files · ×1 uses

<a id="interface-IDLE_PROCESS_CLOSE_MS"></a>

**`IDLE_PROCESS_CLOSE_MS`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:39` · constant · ×0 files · ×0 uses

```ts
export const IDLE_PROCESS_CLOSE_MS
```

How long a session's Pi process stays open without a running turn: Pi's cache warming window
(`CACHE_WARMING_MAX_IDLE_AGE_MS` in Pi's packages/ai/src/cache-warming.ts), since Pi warms an idle session's prompt
cache only in its living process. The memory of resting processes (about 150 to 200 MB each) is accepted for it.

<a id="interface-LIFECYCLE_METHODS"></a>

**`LIFECYCLE_METHODS`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:32` · constant · ×0 files · ×0 uses

```ts
export const LIFECYCLE_METHODS
```
