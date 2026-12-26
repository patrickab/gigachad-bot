# `packages/harness-bridge/src/pi/service/recordedChange.ts`

Makes a change that Pi records in the session file, such as a new model or name, through whoever may write the file.

Changing the model and renaming a session both go through here, so they share one rule for who writes the file and when the writer lock is taken.

Consumes:
- The session's running Pi process when there is one, else the session file
- The per-session writer lock, which refuses a session open in another Pi and records the service's own writes

Provides:
- The change recorded the way Pi records it, and the session's new summary, announced
- Appending entries to a session file as Pi would, also used by the live session for the record of an interrupted turn

Invariants:
- With a running Pi process the change goes through it, since that process is the file's writer; the file is written directly only without one
- Outside a running turn the change holds the writer lock, and a Pi process that lacks entries of the file is restarted before it takes the change; otherwise the other writer's turns drop off the active branch
- The change through Pi has to send Pi a request: the lock then outlasts the start-up entries of a process started for it

Facts:
- While a turn runs the change takes no lock: the turn holds it until its end, so waiting would delay the change past the turn
- A change that arrives while a turn is still starting waits until the turn's Pi process holds the whole file, not for the turn's end; a process already running may still be replaced until then
- For a process started while waiting for the lock, the change calls liveSessionHoldingFile of the sessions, since writeThroughPi takes the lock itself and would deadlock
- Without a process or a running turn none is started: the next one reads the change from the file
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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyRecordedChange`](#interface-applyRecordedChange) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/service/recordedChange.ts:34-48` |
| [`RecordedChange`](#interface-RecordedChange) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/recordedChange.ts:27-32` |
| [`appendToSessionFile`](#interface-appendToSessionFile) | function | ×1 | ×1 | Appends `payloads` as Pi would, on a line of their own also after a line a killed Pi left unfinished. | `packages/harness-bridge/src/pi/service/recordedChange.ts:61-78` |

<a id="interface-applyRecordedChange"></a>

**`applyRecordedChange`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:34-48` · function · ×2 files · ×2 uses

```ts
export async function applyRecordedChange(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  session: CatalogueEntry,
  change: RecordedChange,
): Promise<SessionSummary>
```

<a id="interface-RecordedChange"></a>

**`RecordedChange`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:27-32` · type · ×1 files · ×1 uses

```ts
export type RecordedChange
```

<a id="interface-appendToSessionFile"></a>

**`appendToSessionFile`** · `packages/harness-bridge/src/pi/service/recordedChange.ts:61-78` · function · ×1 files · ×1 uses

```ts
export async function appendToSessionFile(
  sessionFiles: SessionFileCache,
  file: string,
  payloads: RecordedChange["entries"],
): Promise<void>
```

Appends `payloads` as Pi would, on a line of their own also after a line a killed Pi left unfinished.
