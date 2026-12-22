# `packages/harness-bridge/src/t3/statusItems.ts`

Status lines on the t3 fork (capability `statusItems`): Pi's extension status lines as `status` transcript items.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3ProviderSession`](#interface-T3ProviderSession) | type | ×2 | ×4 | The fork's provider session, as far as status lines read it. | `packages/harness-bridge/src/t3/statusItems.ts:33` |
| [`StatusLineEntry`](#interface-StatusLineEntry) | type | ×1 | ×1 | A key's status line item and the provider session that last set it. | `packages/harness-bridge/src/t3/statusItems.ts:38` |
| [`StatusLines`](#interface-StatusLines) | type | ×1 | ×1 | A session's status lines by key, cleared ones included. | `packages/harness-bridge/src/t3/statusItems.ts:41` |
| [`applyProviderSessionStatuses`](#interface-applyProviderSessionStatuses) | function | ×1 | ×1 | Applies a provider session's statuses (`[]` when it is detached) to `lines` and answers the items that changed: set or… | `packages/harness-bridge/src/t3/statusItems.ts:68-91` |
| [`currentStatusItems`](#interface-currentStatusItems) | function | ×1 | ×1 | The status items `transcript` appends after the stored items: the lines set now. | `packages/harness-bridge/src/t3/statusItems.ts:60-62` |
| [`currentStatusLines`](#interface-currentStatusLines) | function | ×1 | ×1 | The lines the thread's provider sessions hold now, as first read at this point. | `packages/harness-bridge/src/t3/statusItems.ts:46-57` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/statusItems.ts:20` |
| [`StatusItem`](#interface-StatusItem) | type | ×0 | ×0 |  | `packages/harness-bridge/src/t3/statusItems.ts:35` |
| [`StatusItemChange`](#interface-StatusItemChange) | type | ×0 | ×0 |  | `packages/harness-bridge/src/t3/statusItems.ts:43` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 | Only Pi has extension status lines. | `packages/harness-bridge/src/t3/statusItems.ts:23-26` |

<a id="interface-T3ProviderSession"></a>

**`T3ProviderSession`** · `packages/harness-bridge/src/t3/statusItems.ts:33` · type · ×2 files · ×4 uses

```ts
export type T3ProviderSession
```

The fork's provider session, as far as status lines read it.

<a id="interface-StatusLineEntry"></a>

**`StatusLineEntry`** · `packages/harness-bridge/src/t3/statusItems.ts:38` · type · ×1 files · ×1 uses

```ts
export type StatusLineEntry
```

A key's status line item and the provider session that last set it.

<a id="interface-StatusLines"></a>

**`StatusLines`** · `packages/harness-bridge/src/t3/statusItems.ts:41` · type · ×1 files · ×1 uses

```ts
export type StatusLines
```

A session's status lines by key, cleared ones included.

<a id="interface-applyProviderSessionStatuses"></a>

**`applyProviderSessionStatuses`** · `packages/harness-bridge/src/t3/statusItems.ts:68-91` · function · ×1 files · ×1 uses

```ts
export function applyProviderSessionStatuses(
  lines: StatusLines,
  providerSession: Pick<T3ProviderSession, "id" | "extensionStatuses">,
  seen: { threadId: string; runs: Iterable<T3Run>; at: string },
): StatusItemChange[]
```

Applies a provider session's statuses (`[]` when it is detached) to `lines` and answers the items that changed:
set or changed keys in the statuses' order, then the keys it held and no longer does.

<a id="interface-currentStatusItems"></a>

**`currentStatusItems`** · `packages/harness-bridge/src/t3/statusItems.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function currentStatusItems(threadId: string, providerSessions: T3ProviderSession[], runs: Iterable<T3Run>): StatusItem[]
```

The status items `transcript` appends after the stored items: the lines set now.

<a id="interface-currentStatusLines"></a>

**`currentStatusLines`** · `packages/harness-bridge/src/t3/statusItems.ts:46-57` · function · ×1 files · ×1 uses

```ts
export function currentStatusLines(threadId: string, providerSessions: T3ProviderSession[], runs: Iterable<T3Run>): StatusLines
```

The lines the thread's provider sessions hold now, as first read at this point.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/statusItems.ts:20` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-StatusItem"></a>

**`StatusItem`** · `packages/harness-bridge/src/t3/statusItems.ts:35` · type · ×0 files · ×0 uses

```ts
export type StatusItem
```

<a id="interface-StatusItemChange"></a>

**`StatusItemChange`** · `packages/harness-bridge/src/t3/statusItems.ts:43` · type · ×0 files · ×0 uses

```ts
export type StatusItemChange
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/statusItems.ts:23-26` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

Only Pi has extension status lines.
