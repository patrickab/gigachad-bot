# `packages/harness-bridge/src/pi/service/recordedChange.ts`

Makes a change that Pi records in the session file, such as a new model or name, through whoever may write the file.

Changing the model and renaming a session both go through here, so they share one rule for who writes the file and when the writer lock is taken.

Consumes:
- The session's running Pi process when there is one, else the session file
- The per-session writer lock, which refuses a session open in another Pi and records the service's own writes

Provides:
- The change recorded the way Pi records it, and the session's new summary, announced
- Appending entries to a session file as Pi would, also used by the live session for the record of an interrupted turn
- Entry ids of the length Pi's own have, also used when session files are written elsewhere in the service

Invariants:
- With a running Pi process the change goes through it, since that process is the file's writer; the file is written directly only without one
- Outside a running turn the change holds the writer lock, and a Pi process that lacks entries of the file is restarted before it takes the change; otherwise the other writer's turns drop off the active branch
- The change through Pi has to send Pi a request: the lock then outlasts the start-up entries of a process started for it

Facts:
- While a turn runs the change takes no lock: the turn holds it until its end, so waiting would delay the change past the turn
- A change that arrives while a turn is still starting waits until the turn's Pi process holds the whole file, not for the turn's end; a process already running may still be replaced until then
- Whether Pi runs is decided once, under the lock, and a Pi found then is written through `writeThroughPiHoldingLock`, since `writeThroughPi` takes the lock itself and would deadlock
- Without a running process or turn none is started, also when an idle Pi closed while the change waited for the lock: the change is appended to the file and the next Pi reads it
- The entries appended directly hang on the file's last entry, on a new line also when a killed Pi left the last one unfinished

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/rename.ts`](rename.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyRecordedChange`](#interface-applyRecordedChange) | function | ×2 | ×2 | Applies `change` without waiting for a running turn to end, then announces the session; answers its summary. | `packages/harness-bridge/src/pi/service/recordedChange.ts:24-40` |
| [`RecordedChange`](#interface-RecordedChange) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/recordedChange.ts:16-21` |
| [`appendToSessionFile`](#interface-appendToSessionFile) | function | ×1 | ×1 | Appends `payloads` to the session file as Pi would. | `packages/harness-bridge/src/pi/service/recordedChange.ts:43-61` |
| [`newEntryId`](#interface-newEntryId) | function | ×1 | ×1 | An id for a session file's entry, of the length Pi's own ids have. | `packages/harness-bridge/src/pi/service/recordedChange.ts:64-66` |

<a id="interface-applyRecordedChange"></a>

**`applyRecordedChange`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:24-40` · function · ×2 files · ×2 uses

```ts
export async function applyRecordedChange(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  session: CatalogueEntry,
  change: RecordedChange,
): Promise<SessionSummary>
```

Applies `change` without waiting for a running turn to end, then announces the session; answers its summary.

<a id="interface-RecordedChange"></a>

**`RecordedChange`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:16-21` · type · ×1 files · ×1 uses

```ts
export type RecordedChange
```

<a id="interface-appendToSessionFile"></a>

**`appendToSessionFile`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:43-61` · function · ×1 files · ×1 uses

```ts
export async function appendToSessionFile(
  sessionFiles: SessionFileCache,
  file: string,
  payloads: RecordedChange["entries"],
): Promise<void>
```

Appends `payloads` to the session file as Pi would.

<a id="interface-newEntryId"></a>

**`newEntryId`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:64-66` · function · ×1 files · ×1 uses

```ts
export function newEntryId(): string
```

An id for a session file's entry, of the length Pi's own ids have.
