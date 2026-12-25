# `packages/harness-bridge/src/pi/service/recordedChange.ts`

A change to a session that Pi records as entries in the session file, made through whoever may write the file:

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/rename.ts`](rename.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyRecordedChange`](#interface-applyRecordedChange) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/service/recordedChange.ts:25-41` |
| [`RecordedChange`](#interface-RecordedChange) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/recordedChange.ts:19-23` |

<a id="interface-applyRecordedChange"></a>

**`applyRecordedChange`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:25-41` · function · ×2 files · ×2 uses

```ts
export async function applyRecordedChange(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  session: CatalogueEntry,
  change: RecordedChange,
): Promise<SessionSummary>
```

<a id="interface-RecordedChange"></a>

**`RecordedChange`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:19-23` · type · ×1 files · ×1 uses

```ts
export type RecordedChange
```
