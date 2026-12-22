# `src/pi/catalogue.ts`

Maps a Pi session id to its file and answers what each session file alone tells, incrementally indexed.

Facts (title, model, thinking, updatedAt, last turn) are read along the active branch (root to the last entry line by parentId), so a rewind's abandoned turns never count. A file whose entries name no parent at all is read in file order as the catalogue's own fallback. The title is the latest session_info name (blank counts as none), else the first user message's first line with a structured-output request stripped (an image-only first turn would otherwise be titled by the appended instructions). updatedAt is the timestamp of the last entry that is conversation activity: upkeep entries (Pi's `usage`) never move it. parent is the header's parentSession path when that file is a session the catalogue knows. fileAdded/fileRemoved take in or forget a file the engine wrote or removed; fileAdded refuses invalid_input a path outside the sessions directory or not ending in .jsonl. The index persists in <stateDir>/catalogue-index.json.

Consumes:
- <agentDir>/sessions/**/*.jsonl
- files.ts NEWLINE and writeFileByRename (the index)
- service/paths.ts isInside
- structuredOutput.ts splitOutputRequest (the title)
- transcriptItems.ts TURN_MARKER_TYPE, TURN_HANDLED_TYPE

Provides:
- SessionCatalogue.open/list/get/fileAdded/fileRemoved

Invariants:
- never writes below the sessions directory
- appended lines are scanned incrementally only while they chain onto the scanned leaf; otherwise the file is read whole
- INDEX_VERSION (5) must rise when ScanState changes shape or how a fact is derived from lines (2 added leafId and isLinked, 3 made a blank session_info name count as none, 4 made upkeep entries not move updatedAt, 5 strips the output request from the title)
- upkeep entries are skipped only for updatedAt; they still advance the leaf, so appended lines keep chaining onto it
- an appended chunk of only upkeep entries keeps the previous updatedAt

Facts:
- Last turn: a user message or turn marker starts it (unended); the last assistant message after it ends it by stopReason; a `harness-bridge.turn-handled` custom entry ends it as ended
- Upkeep entry types are `usage` only
- The index load keeps its own read that also takes ENOTDIR as missing

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/pi/files.ts`](files.ts.md)
- [`src/pi/service/paths.ts`](service/paths.ts.md)
- [`src/pi/structuredOutput.ts`](structuredOutput.ts.md)
- [`src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Imported by

- [`src/pi/service/fork.ts`](service/fork.ts.md)
- [`src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`src/pi/service/search.ts`](service/search.ts.md)
- [`src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`src/pi/service/writerLock.ts`](service/writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CatalogueEntry`](#interface-CatalogueEntry) | type | ×6 | ×12 | What one session file alone tells. | `src/pi/catalogue.ts:41-59` |
| [`SessionCatalogue`](#interface-SessionCatalogue) | class | ×2 | ×2 |  | `src/pi/catalogue.ts:454-631` |
| [`CatalogueReadCounts`](#interface-CatalogueReadCounts) | type | ×0 | ×0 | Reads of session files since the catalogue opened: a file counts once per read, its bytes as read. | `src/pi/catalogue.ts:62` |
| [`LastTurnState`](#interface-LastTurnState) | type | ×0 | ×0 |  | `src/pi/catalogue.ts:38` |

<a id="interface-CatalogueEntry"></a>

**`CatalogueEntry`** · `src/pi/catalogue.ts:41-59` · type · ×6 files · ×12 uses

```ts
export type CatalogueEntry
```

What one session file alone tells.

<a id="interface-SessionCatalogue"></a>

**`SessionCatalogue`** · `src/pi/catalogue.ts:454-631` · class · ×2 files · ×2 uses

```ts
export class SessionCatalogue
```

<a id="interface-CatalogueReadCounts"></a>

**`CatalogueReadCounts`** · `src/pi/catalogue.ts:62` · type · ×0 files · ×0 uses

```ts
export type CatalogueReadCounts
```

Reads of session files since the catalogue opened: a file counts once per read, its bytes as read.

<a id="interface-LastTurnState"></a>

**`LastTurnState`** · `src/pi/catalogue.ts:38` · type · ×0 files · ×0 uses

```ts
export type LastTurnState
```
