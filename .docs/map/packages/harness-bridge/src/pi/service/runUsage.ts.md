# `packages/harness-bridge/src/pi/service/runUsage.ts`

Operation group of a running turn's live usage, which the client's `onUsage` hook (`../runHooks.ts`) long-polls. No…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/runHooks.ts`](../runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RUN_USAGE_METHODS`](#interface-RUN_USAGE_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:33` |
| [`RunUsagePoll`](#interface-RunUsagePoll) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:41-46` |
| [`RunUsageQuery`](#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `packages/harness-bridge/src/pi/service/runUsage.ts:36` |
| [`RunUsageReport`](#interface-RunUsageReport) | type | ×1 | ×1 | The latest usage update of a session's turns. | `packages/harness-bridge/src/pi/service/runUsage.ts:39` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:70` |

<a id="interface-RUN_USAGE_METHODS"></a>

**`RUN_USAGE_METHODS`** · `packages/harness-bridge/src/pi/service/runUsage.ts:33` · constant · ×1 files · ×1 uses

```ts
export const RUN_USAGE_METHODS
```

<a id="interface-RunUsagePoll"></a>

**`RunUsagePoll`** · `packages/harness-bridge/src/pi/service/runUsage.ts:41-46` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

<a id="interface-RunUsageQuery"></a>

**`RunUsageQuery`** · `packages/harness-bridge/src/pi/service/runUsage.ts:36` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

<a id="interface-RunUsageReport"></a>

**`RunUsageReport`** · `packages/harness-bridge/src/pi/service/runUsage.ts:39` · type · ×1 files · ×1 uses

```ts
export type RunUsageReport
```

The latest usage update of a session's turns.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/runUsage.ts:70` · unknown · ×1 files · ×1 uses
