# `packages/harness-bridge/src/pi/piExtension.ts`

Pi extension the service loads into its Pi processes to mark turns, inject context, rewind and ask side questions.

Pi's session files know messages, not the engine's turns, and the service needs actions that only code inside the Pi process can take. The service drives this extension through hidden slash commands. Most of them write records into the session file, so the file alone later tells which turn a message belongs to and where a conversation was rewound; a side question (`btw`) is answered into a separate file and leaves no record.

Consumes:
- Pi's extension API: commands, custom entries and messages, session tree navigation, active tools, the messages of each model request
- Commands the service sends as prompts, with a turn key or JSON as argument

Provides:
- Turn marker, turn-handled, steer and rewind records in the session file
- The model's answer to a side question, or its error, as JSON in the file the command names
- The names of the engine's own commands, which are hidden from consumers

Invariants:
- The record type names must equal those in the transcript mapping; they are repeated because the file cannot import them
- A command registered here must also be in the engine command set, else consumers see it
- The turn marker must be sent right before the prompt that starts the turn
- The `context` handler must run last: an extension with such a handler loaded after this one makes side questions miss its edits and the prompt cache

State:
- Whether a turn is opening, that is, whether the next message is its first and not a steer
- The last model request of this process, in memory, which a side question repeats

Facts:
- Only types and Pi's own packages may be imported, the latter only while a question is asked: Pi loads the file by path into its own process, where harness-bridge does not resolve, and the service imports it for its constants
- A side question repeats the session's last request with the same prompt, tools, model and level, so the provider's prompt cache is reused
- Before the first request of a process, or after a rewind or compaction, the question is built from the session file instead
- While a run goes on, a side question leaves out messages newer than the last request, since they can hold a tool call without its result
- A user message that is not the first after a marker is recorded as a steer, just before Pi appends the message
- The rewind record is what makes a move survive a reload, because Pi takes a file's last line as the current position
- Rewinding restores the active tools afterwards, since Pi's navigation brings back tools the session may no longer be granted
- A context injected while Pi is idle between two runs of a turn starts a run instead of steering

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/btw.ts`](service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](service/commands.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REWIND_RECORD_TYPE`](#interface-REWIND_RECORD_TYPE) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/piExtension.ts:59` |
| [`BTW_COMMAND`](#interface-BTW_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;BTW_COMMAND> &lt;BtwCommandInput as JSON>` makes Pi answer a question outside the conversation. | `packages/harness-bridge/src/pi/piExtension.ts:61` |
| [`BtwAnswer`](#interface-BtwAnswer) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/piExtension.ts:83` |
| [`BtwCommandInput`](#interface-BtwCommandInput) | type | ×1 | ×1 | `answerFile`: where the `BtwAnswer` goes, as JSON; it exists once the command's prompt is answered. | `packages/harness-bridge/src/pi/piExtension.ts:82` |
| [`ENGINE_COMMANDS`](#interface-ENGINE_COMMANDS) | constant | ×1 | ×1 | The commands this extension registers: the engine's own, never offered to a consumer. | `packages/harness-bridge/src/pi/piExtension.ts:63-69` |
| [`INJECT_COMMAND`](#interface-INJECT_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;INJECT_COMMAND> &lt;InjectCommandInput as JSON>` makes Pi take an injected context. | `packages/harness-bridge/src/pi/piExtension.ts:55` |
| [`InjectCommandInput`](#interface-InjectCommandInput) | type | ×1 | ×1 | `details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`. | `packages/harness-bridge/src/pi/piExtension.ts:79` |
| [`InjectDelivery`](#interface-InjectDelivery) | type | ×1 | ×2 | How the injected context reaches the agent. | `packages/harness-bridge/src/pi/piExtension.ts:77` |
| [`REWIND_COMMAND`](#interface-REWIND_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;REWIND_COMMAND> &lt;RewindCommandInput as JSON>` makes Pi move its leaf and record the move. | `packages/harness-bridge/src/pi/piExtension.ts:58` |
| [`RewindCommandInput`](#interface-RewindCommandInput) | type | ×1 | ×1 | `target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own. | `packages/harness-bridge/src/pi/piExtension.ts:72` |
| [`TURN_HANDLED_COMMAND`](#interface-TURN_HANDLED_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_HANDLED_COMMAND> &lt;key>` makes Pi append the turn-handled record of `key`. | `packages/harness-bridge/src/pi/piExtension.ts:51` |
| [`TURN_MARKER_COMMAND`](#interface-TURN_MARKER_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_MARKER_COMMAND> &lt;key>` makes Pi append the turn marker of `key`. | `packages/harness-bridge/src/pi/piExtension.ts:48` |
| [`RewindRecordData`](#interface-RewindRecordData) | type | ×0 | ×0 | The `data` of a rewind record. | `packages/harness-bridge/src/pi/piExtension.ts:74` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/piExtension.ts:112-174` |

<a id="interface-REWIND_RECORD_TYPE"></a>

**`REWIND_RECORD_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:59` · constant · ×2 files · ×2 uses

```ts
export const REWIND_RECORD_TYPE
```

<a id="interface-BTW_COMMAND"></a>

**`BTW_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:61` · constant · ×1 files · ×1 uses

```ts
export const BTW_COMMAND
```

The prompt `/<BTW_COMMAND> <BtwCommandInput as JSON>` makes Pi answer a question outside the conversation.

<a id="interface-BtwAnswer"></a>

**`BtwAnswer`** · `packages/harness-bridge/src/pi/piExtension.ts:83` · type · ×1 files · ×2 uses

```ts
export type BtwAnswer
```

<a id="interface-BtwCommandInput"></a>

**`BtwCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:82` · type · ×1 files · ×1 uses

```ts
export type BtwCommandInput
```

`answerFile`: where the `BtwAnswer` goes, as JSON; it exists once the command's prompt is answered.

<a id="interface-ENGINE_COMMANDS"></a>

**`ENGINE_COMMANDS`** · `packages/harness-bridge/src/pi/piExtension.ts:63-69` · constant · ×1 files · ×1 uses

```ts
export const ENGINE_COMMANDS: ReadonlySet<string>
```

The commands this extension registers: the engine's own, never offered to a consumer.

<a id="interface-INJECT_COMMAND"></a>

**`INJECT_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:55` · constant · ×1 files · ×1 uses

```ts
export const INJECT_COMMAND
```

The prompt `/<INJECT_COMMAND> <InjectCommandInput as JSON>` makes Pi take an injected context.

<a id="interface-InjectCommandInput"></a>

**`InjectCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:79` · type · ×1 files · ×1 uses

```ts
export type InjectCommandInput
```

`details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`.

<a id="interface-InjectDelivery"></a>

**`InjectDelivery`** · `packages/harness-bridge/src/pi/piExtension.ts:77` · type · ×1 files · ×2 uses

```ts
export type InjectDelivery
```

How the injected context reaches the agent.

<a id="interface-REWIND_COMMAND"></a>

**`REWIND_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:58` · constant · ×1 files · ×1 uses

```ts
export const REWIND_COMMAND
```

The prompt `/<REWIND_COMMAND> <RewindCommandInput as JSON>` makes Pi move its leaf and record the move.

<a id="interface-RewindCommandInput"></a>

**`RewindCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:72` · type · ×1 files · ×1 uses

```ts
export type RewindCommandInput
```

`target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own.

<a id="interface-TURN_HANDLED_COMMAND"></a>

**`TURN_HANDLED_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:51` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_COMMAND
```

The prompt `/<TURN_HANDLED_COMMAND> <key>` makes Pi append the turn-handled record of `key`.

<a id="interface-TURN_MARKER_COMMAND"></a>

**`TURN_MARKER_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:48` · constant · ×1 files · ×1 uses

```ts
export const TURN_MARKER_COMMAND
```

The prompt `/<TURN_MARKER_COMMAND> <key>` makes Pi append the turn marker of `key`.

<a id="interface-RewindRecordData"></a>

**`RewindRecordData`** · `packages/harness-bridge/src/pi/piExtension.ts:74` · type · ×0 files · ×0 uses

```ts
export type RewindRecordData
```

The `data` of a rewind record.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/piExtension.ts:112-174` · function · ×0 files · ×0 uses

```ts
export default function registerHarnessBridge(pi: PiExtensionApi): void
```
