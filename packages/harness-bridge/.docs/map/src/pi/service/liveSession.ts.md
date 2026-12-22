# `src/pi/service/liveSession.ts`

One session's running Pi process in the service: its kept conversation, active turn and live Pi events.

The conversation is read from the file's active branch once at start, then fed by Pi's events (entry_appended, message_end, compaction_end). A rewind record the engine's extension appends after moving Pi's leaf makes it read the conversation from the file's active branch anew, so a running process's kept conversation never holds abandoned turns. A streaming assistant message is rebuilt from its message_start and the deltas of each message_update (Pi's RPC wire carries no message so far) and announced as coalesced previews.

Consumes:
- buildPiLaunch with extensions [piExtension.ts] and the session's stored tool gate
- toolHooks.ts readToolGate, read at every start
- REWIND_RECORD_TYPE and TURN_HANDLED_COMMAND of piExtension.ts
- TURN_HANDLED_WITHOUT_RUN of transcriptItems.ts
- get_entries to find outside entries
- PiProcess
- Pi's message_start message and message_update assistantMessageEvent (contentIndex with text_*, thinking_*, toolcall_start/_delta/_end)
- the prompt response's data.disposition (started, queued, handled)

Provides:
- LiveSession.start(api, session, setup)
- conversation (replaced on a rewind record, so read it anew each time instead of keeping a reference)
- request/send/observe/inEventOrder/close/takeOutsideEntries/isBehindFile/exited/onExit
- workspace and toolGate (undefined for an ungated session)
- PREVIEW_INTERVAL_MS: the preview rate limit

Invariants:
- takeOutsideEntries must run only while Pi writes nothing
- close() kills the process; the Sessions map then treats it as not alive
- every process of a gated session loads the tool hook extension
- the conversation is rebuilt before observers see the rewind record's entry_appended, so contextUsage announces the rewound usage
- previews take `at` from message_start's timestamp, which Pi keeps for the final message, so live and stored items are equal
- a previewed tool call shows empty arguments until its toolcall_end; *_end events replace a block with Pi's final content
- a prompt answered `handled` gets no agent_settled: the turn-handled record is appended (still under the turn's writer lock) and the turn is settled in event order, with the same result the stored reading gives

Facts:
- A block a preview showed that the final message lacks stays announced: no event removes an item
- Settling counts a Pi process that is gone as idle, since get_state cannot be asked and a gone process continues nothing
- takeOwnEvent handles only entry_appended, message_start, message_end, message_update, compaction_end and agent_settled: tool_execution_* events (a model-issued call's and nested calls') are ignored, but observers still see them
- a `system` message_end gives no item (feedEndedMessage); a `custom` entry that is no engine record is fed to the conversation and gives nothing, but still moves lastEntryId

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/files.ts`](../files.ts.md)
- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/launch.ts`](../launch.ts.md)
- [`src/pi/piExtension.ts`](../piExtension.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`src/pi/service/commands.ts`](commands.ts.md)
- [`src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`src/pi/service/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveSession`](#interface-LiveSession) | class | ×10 | ×35 |  | `src/pi/service/liveSession.ts:136-528` |
| [`TurnPrompt`](#interface-TurnPrompt) | type | ×3 | ×12 | What a user message gives Pi: its text and its images. | `src/pi/service/liveSession.ts:91` |
| [`piPromptCommand`](#interface-piPromptCommand) | function | ×1 | ×1 | Pi's `prompt` command for `prompt`; a prompt without images carries no `images` field. | `src/pi/service/liveSession.ts:94-97` |
| [`PREVIEW_INTERVAL_MS`](#interface-PREVIEW_INTERVAL_MS) | constant | ×0 | ×0 | The shortest time between two previews of a streaming message that only change items already announced. | `src/pi/service/liveSession.ts:118` |
| [`PiEventObserver`](#interface-PiEventObserver) | type | ×0 | ×0 | What an operation group hears of Pi's events; taken in order, the next event waits for it. | `src/pi/service/liveSession.ts:134` |
| [`TurnListener`](#interface-TurnListener) | type | ×0 | ×0 | What the owner of a running turn hears of it. | `src/pi/service/liveSession.ts:100-105` |

<a id="interface-LiveSession"></a>

**`LiveSession`** · `src/pi/service/liveSession.ts:136-528` · class · ×10 files · ×35 uses

```ts
export class LiveSession
```

<a id="interface-TurnPrompt"></a>

**`TurnPrompt`** · `src/pi/service/liveSession.ts:91` · type · ×3 files · ×12 uses

```ts
export type TurnPrompt
```

What a user message gives Pi: its text and its images.

<a id="interface-piPromptCommand"></a>

**`piPromptCommand`** · `src/pi/service/liveSession.ts:94-97` · function · ×1 files · ×1 uses

```ts
export function piPromptCommand(prompt: TurnPrompt): PiRecord
```

Pi's `prompt` command for `prompt`; a prompt without images carries no `images` field.

<a id="interface-PREVIEW_INTERVAL_MS"></a>

**`PREVIEW_INTERVAL_MS`** · `src/pi/service/liveSession.ts:118` · constant · ×0 files · ×0 uses

```ts
export const PREVIEW_INTERVAL_MS
```

The shortest time between two previews of a streaming message that only change items already announced.

<a id="interface-PiEventObserver"></a>

**`PiEventObserver`** · `src/pi/service/liveSession.ts:134` · type · ×0 files · ×0 uses

```ts
export type PiEventObserver
```

What an operation group hears of Pi's events; taken in order, the next event waits for it.

<a id="interface-TurnListener"></a>

**`TurnListener`** · `src/pi/service/liveSession.ts:100-105` · type · ×0 files · ×0 uses

```ts
export type TurnListener
```

What the owner of a running turn hears of it.
