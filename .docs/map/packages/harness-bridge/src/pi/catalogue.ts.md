# `packages/harness-bridge/src/pi/catalogue.ts`

Index of all Pi sessions on disk: finds each session's file and reads its title, model, times and last turn state.

The Pi service lists and looks up sessions through this index, including sessions a terminal Pi started. Session files grow large, so it remembers what it read of each file and reads only what was appended since. The index is stored in the state dir, so a restarted service does not reread everything.

Consumes:
- Pi's JSONL session files below the sessions dir (default `<agentDir>/sessions`), whose first line is a session header
- Pi's key order in a line (type, id, parent id, timestamp, then the message role, or a custom message's `customType` before its content): lines are classified by their first 256 bytes, others are parsed whole
- The engine's turn marker, turn-handled, turn-interrupted, step-stop and injected-context records, pi-context-prune's prune note, and the output request text it strips from titles

Provides:
- The one mapping from a session id to its session file
- Per-session facts read along the active branch, so abandoned branches never show
- Hooks to take in a file the engine wrote or forget one it removed
- A lookup of a known session whose file is unchanged costs one file stat, however many sessions exist

Invariants:
- Never writes below the sessions directory; a state dir inside it is refused
- Only lines ending in a newline are scanned, so a line Pi is still writing is read once complete
- Appended lines are taken incrementally only when they chain onto the last scanned entry; else the whole file is reread
- Raise the index version when the stored scan state or its meaning changes: unchanged files are otherwise never reread
- Until the catalogue is closed, every change of a record schedules an index write and no answer waits for one

State:
- Per-file records in memory with the paths of each session id, persisted to `<stateDir>/catalogue-index.json`; an index of another version or sessions directory is discarded
- Looks are serialized, so they never interleave

Facts:
- How a turn ended is decided by `turnEnd.ts`, shared with `transcriptItems.ts`: a change of the rule belongs there, never in one reader
- The active branch is walked by `activeBranch` of `sessionFile.ts`, so entries that name no parent end the walk
- The index file lags the memory by up to the write interval (5 s); closing the catalogue writes what is pending, a crash only costs rereading the files changed since
- A failed timed index write is logged and not retried until the next change
- A lookup of an unknown id looks at every session file
- Two files with the same header id count as one session: the first in path order wins, and a parent link to the other one resolves to nothing
- `usage` entries, which Pi's cache warmer appends after a run, never move a session's updated time
- Running status and marks are not known here; the service adds them
- A last assistant message that stopped for a tool use leaves the turn without an end, unless a turn-handled, turn-interrupted or step-stop record follows it; so does a tool result after the last answer, also after one cut off by the token limit
- After a prune note the turn's assistant messages no longer count, until an injected context brings new work
- Only the start of a large line is read and at most the last assistant message of a turn is parsed: reading more slows the listing of all sessions, which holds gigabytes on a used machine
- Known gap: a turn whose answer misses its output schema is `failed` in the transcript (`output_invalid`, `output_missing`) but listed as `ended`; closing it needs answer validation while listing

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](files.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](piExtension.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/pi/turnEnd.ts`](turnEnd.ts.md)
- [`packages/harness-bridge/src/pi/wire/paths.ts`](wire/paths.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](service/recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](service/writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CatalogueEntry`](#interface-CatalogueEntry) | type | ×7 | ×23 |  | `packages/harness-bridge/src/pi/catalogue.ts:28-47` |
| [`SessionCatalogue`](#interface-SessionCatalogue) | class | ×2 | ×2 |  | `packages/harness-bridge/src/pi/catalogue.ts:495-672` |
| [`CatalogueReadCounts`](#interface-CatalogueReadCounts) | type | ×0 | ×0 | Reads of session files since the catalogue opened: a file counts once per read, its bytes as read. | `packages/harness-bridge/src/pi/catalogue.ts:50` |
| [`INDEX_WRITE_INTERVAL_MS`](#interface-INDEX_WRITE_INTERVAL_MS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/catalogue.ts:85` |
| [`LastTurnState`](#interface-LastTurnState) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/catalogue.ts:26` |

<a id="interface-CatalogueEntry"></a>

**`CatalogueEntry`** · `packages/harness-bridge/src/pi/catalogue.ts:28-47` · type · ×7 files · ×23 uses

```ts
export type CatalogueEntry
```

<a id="interface-SessionCatalogue"></a>

**`SessionCatalogue`** · `packages/harness-bridge/src/pi/catalogue.ts:495-672` · class · ×2 files · ×2 uses

```ts
export class SessionCatalogue
```

<a id="interface-CatalogueReadCounts"></a>

**`CatalogueReadCounts`** · `packages/harness-bridge/src/pi/catalogue.ts:50` · type · ×0 files · ×0 uses

```ts
export type CatalogueReadCounts
```

Reads of session files since the catalogue opened: a file counts once per read, its bytes as read.

<a id="interface-INDEX_WRITE_INTERVAL_MS"></a>

**`INDEX_WRITE_INTERVAL_MS`** · `packages/harness-bridge/src/pi/catalogue.ts:85` · constant · ×0 files · ×0 uses

```ts
export const INDEX_WRITE_INTERVAL_MS
```

<a id="interface-LastTurnState"></a>

**`LastTurnState`** · `packages/harness-bridge/src/pi/catalogue.ts:26` · type · ×0 files · ×0 uses

```ts
export type LastTurnState
```
