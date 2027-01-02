# `packages/harness-bridge/src/pi/service/liveSession.ts`

Runs one session's Pi process: feeds it turns and turns its event stream into transcript events.

While a session's Pi process lives, this object keeps the parsed conversation in step with it, streams growing answers to clients and decides when a turn is over. The service's features send Pi their commands through it. A closed or crashed process is never revived: the session's next process gets a new object.

Consumes:
- Pi's RPC event stream and its answers to commands; events are taken strictly one after another
- The session file, stored setup and stored tool gate, read at every start; the file also stands in for Pi's entries once the process is gone
- The engine's own Pi extension, which writes turn markers, records of handled turns, and rewind records; a refused turn it only closes, without a record
- From the owner, the access of this one process to MCP servers with a sign-in, handed on to the launch

Provides:
- Turn start, end and item events whose items equal the ones later read from the file, ids included
- A streaming text that only grew is announced as `item.appended`, any other change as the whole item; at the message's end, also when Pi exits, each item that had text appended is announced whole again
- The items of the message still being written, handed to the event log for new subscribers
- A keyed prompt's message key goes as JSON into the marker command, so into the turn's marker, and not into the prompt the model reads
- Turns for runs Pi starts by itself, opened by the marker the engine's extension writes, unless the owner already runs a turn
- Steps run between two Pi events, so such a step never races the check that ends the turn
- Aborting a turn, also one whose prompt Pi has not accepted yet
- Detection of entries another writer appended to the file, after which the process must be restarted
- The test for Pi events that tell of an entry appended to the session file: an appended entry, a custom message or a successful compaction
- A `model.request` event per ended assistant message, after its items, equal to what the file's reading gives, also when Pi is gone before its entry was read
- Every Pi event to the observers, also one this session failed to take
- The resource figures of its Pi process, `null` once it exited
- Performance records of each model request of a turn, and once per turn of the wait from the prompt Pi took to the first model output

Invariants:
- A turn that ran ends only when Pi has settled and reports itself idle with nothing pending; a process exit or a refused prompt ends it too
- The turn's end event and telling the owner that it ended are one synchronous step: an await between them would let a client see the end and still be refused as running
- Slow work at a turn's end belongs into the owner's `ending` step, before the end event is logged
- Exit listeners run before the active turn is ended, so they can still see which turn it was
- A step run in event order must not wait for a later event: it would block forever
- The entry last taken must be kept up to date, since custom messages and compactions are looked up after it
- The record of a handled prompt is written before a requested stop is sent: the aborted run ends the turn, and only that record holds a keyed command's message
- The unfinished items are handed to the event log in the same step as the events that announce them, and emptied when the message ends

State:
- The kept conversation, the active turn, the streaming message, its items as last announced, which of them had text appended, and how far the file was looked at, for the life of the process

Facts:
- After an assistant answer that is no error or abort, Pi waits at turn end for the service's answer, so an unanswered `get_entries` while Pi lives blocks the whole run
- Pi sends only deltas of a streaming message, so the message is rebuilt here from its start and each delta
- Tool-call arguments are previewed as far as their unfinished JSON reads, and less often the longer they get
- Previews are limited to one per 250 ms unless a new item appears, because the event log stores every step of a growing item
- A block shown in a preview and missing in the final message stays announced: no event removes an item
- Pi restores model and thinking level only for a branch that holds a message, so for others they are passed at launch
- A prompt Pi handles without a run never settles; a record is written for it and the turn is ended explicitly
- A turn whose process dies before its marker was taken gets an end event without a start event
- After a rewind the conversation is read anew from the file, so nothing of an abandoned turn stays
- A compaction arrives without its stored entry, which is therefore fetched from Pi
- A file that shrank counts as changed from outside, although no outside entries are reported for it
- An event whose handling fails is logged to stderr and the next one is taken
- Pi's events are taken under the trace of the running turn, since the process whose output they are was started by an earlier call
- Text and thinking blocks open empty, so their start does not count as the first model output
- A turn Pi started by itself or handled without a run records no wait for the first output; nor does one that completed without any
- Pi's answer `handled` to a prompt does not mean that no run started, since the command that injects a context is answered so and starts one: after the turn-handled record a requested stop is still sent to Pi, and the turn is ended explicitly only if it is still active once the events already sent were taken
- How long a stopped turn may go on before its Pi is ended is the service setting `turnStopLimitMs` (default 30 s)
- A refused command that closes a refused turn in Pi is logged while Pi runs and ignored once it is gone; Pi is deliberately not closed, which would also end what the user's extensions do in it
- Relies on Pi marking a run active in the same step as `pi.sendMessage` starts it (seen only by reading Pi's `agent-session.js`), so an `abort` cannot come before that run: a Pi update can break this

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../../files.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/connectorRelay.ts`](connectorRelay.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/btw.ts`](btw.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/sendOnce.ts`](sendOnce.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/waitingAsks.ts`](waitingAsks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveSession`](#interface-LiveSession) | class | ×15 | ×56 |  | `packages/harness-bridge/src/pi/service/liveSession.ts:142-710` |
| [`TurnPrompt`](#interface-TurnPrompt) | type | ×4 | ×17 | `messageKey` goes into the turn's marker, never to the model. | `packages/harness-bridge/src/pi/service/liveSession.ts:67` |
| [`PromptDisposition`](#interface-PromptDisposition) | type | ×1 | ×2 | What Pi did with a prompt; `handled`: an extension took it, which may have started a run. | `packages/harness-bridge/src/pi/service/liveSession.ts:64` |
| [`TurnListener`](#interface-TurnListener) | type | ×1 | ×2 | What the owner of a running turn hears of it. | `packages/harness-bridge/src/pi/service/liveSession.ts:75-84` |
| [`isEntryAppend`](#interface-isEntryAppend) | function | ×1 | ×1 | Whether `event` tells of an entry Pi appended to the session file outside a prompt. | `packages/harness-bridge/src/pi/service/liveSession.ts:136-140` |
| [`piPromptCommand`](#interface-piPromptCommand) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/liveSession.ts:69-72` |
| [`PREVIEW_INTERVAL_MS`](#interface-PREVIEW_INTERVAL_MS) | constant | ×0 | ×0 | The shortest time between two previews of a streaming message, unless one shows a new item. | `packages/harness-bridge/src/pi/service/liveSession.ts:106` |
| [`PiEventObserver`](#interface-PiEventObserver) | type | ×0 | ×0 | Pi's next event waits until the observer is done. | `packages/harness-bridge/src/pi/service/liveSession.ts:125` |

<a id="interface-LiveSession"></a>

**`LiveSession`** · `packages/harness-bridge/src/pi/service/liveSession.ts:142-710` · class · ×15 files · ×56 uses

```ts
export class LiveSession
```

<a id="interface-TurnPrompt"></a>

**`TurnPrompt`** · `packages/harness-bridge/src/pi/service/liveSession.ts:67` · type · ×4 files · ×17 uses

```ts
export type TurnPrompt
```

`messageKey` goes into the turn's marker, never to the model.

<a id="interface-PromptDisposition"></a>

**`PromptDisposition`** · `packages/harness-bridge/src/pi/service/liveSession.ts:64` · type · ×1 files · ×2 uses

```ts
export type PromptDisposition
```

What Pi did with a prompt; `handled`: an extension took it, which may have started a run.

<a id="interface-TurnListener"></a>

**`TurnListener`** · `packages/harness-bridge/src/pi/service/liveSession.ts:75-84` · type · ×1 files · ×2 uses

```ts
export type TurnListener
```

What the owner of a running turn hears of it.

<a id="interface-isEntryAppend"></a>

**`isEntryAppend`** · `packages/harness-bridge/src/pi/service/liveSession.ts:136-140` · function · ×1 files · ×1 uses

```ts
export function isEntryAppend(event: PiRecord): boolean
```

Whether `event` tells of an entry Pi appended to the session file outside a prompt.

<a id="interface-piPromptCommand"></a>

**`piPromptCommand`** · `packages/harness-bridge/src/pi/service/liveSession.ts:69-72` · function · ×1 files · ×1 uses

```ts
export function piPromptCommand(prompt: TurnPrompt): PiRecord
```

<a id="interface-PREVIEW_INTERVAL_MS"></a>

**`PREVIEW_INTERVAL_MS`** · `packages/harness-bridge/src/pi/service/liveSession.ts:106` · constant · ×0 files · ×0 uses

```ts
export const PREVIEW_INTERVAL_MS
```

The shortest time between two previews of a streaming message, unless one shows a new item.

<a id="interface-PiEventObserver"></a>

**`PiEventObserver`** · `packages/harness-bridge/src/pi/service/liveSession.ts:125` · type · ×0 files · ×0 uses

```ts
export type PiEventObserver
```

Pi's next event waits until the observer is done.
