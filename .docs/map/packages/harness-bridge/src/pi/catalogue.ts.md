# `packages/harness-bridge/src/pi/catalogue.ts`

Session catalogue: the one place that maps a Pi `SessionId` to its session file and answers what each session file…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](files.ts.md)
- [`packages/harness-bridge/src/pi/service/paths.ts`](service/paths.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](service/writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CatalogueEntry`](#interface-CatalogueEntry) | type | ×6 | ×12 | What one session file alone tells. | `packages/harness-bridge/src/pi/catalogue.ts:42-60` |
| [`SessionCatalogue`](#interface-SessionCatalogue) | class | ×2 | ×2 |  | `packages/harness-bridge/src/pi/catalogue.ts:447-624` |
| [`CatalogueReadCounts`](#interface-CatalogueReadCounts) | type | ×0 | ×0 | Reads of session files since the catalogue opened: a file counts once per read, its bytes as read. | `packages/harness-bridge/src/pi/catalogue.ts:63` |
| [`LastTurnState`](#interface-LastTurnState) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/catalogue.ts:39` |

<a id="interface-CatalogueEntry"></a>

**`CatalogueEntry`** · `packages/harness-bridge/src/pi/catalogue.ts:42-60` · type · ×6 files · ×12 uses

```ts
export type CatalogueEntry
```

What one session file alone tells.

<a id="interface-SessionCatalogue"></a>

**`SessionCatalogue`** · `packages/harness-bridge/src/pi/catalogue.ts:447-624` · class · ×2 files · ×2 uses

```ts
export class SessionCatalogue
```

<a id="interface-CatalogueReadCounts"></a>

**`CatalogueReadCounts`** · `packages/harness-bridge/src/pi/catalogue.ts:63` · type · ×0 files · ×0 uses

```ts
export type CatalogueReadCounts
```

Reads of session files since the catalogue opened: a file counts once per read, its bytes as read.

<a id="interface-LastTurnState"></a>

**`LastTurnState`** · `packages/harness-bridge/src/pi/catalogue.ts:39` · type · ×0 files · ×0 uses

```ts
export type LastTurnState
```
