# `packages/harness-bridge/src/pi/piExtension.ts`

Pi extension the service loads into its Pi processes to mark turns, inject context, rewind and ask side questions.

Pi's session files know messages, not the engine's turns, and the service needs actions that only code inside the Pi process can take. The service drives this extension through hidden slash commands, and the extension also reacts to Pi's own events. Most of its work ends as records in the session file, so the file alone later tells which turn a message belongs to and where a conversation was rewound; a side question (`btw`) is answered into a separate file and leaves no record.

Consumes:
- Pi's extension API: commands, custom entries and messages, session tree navigation, active tools, run and message events, the messages of each model request
- Commands the service sends as prompts, with a turn key, JSON or nothing as argument; the turn marker command may get a message key as JSON after the turn key
- The service's answer to the steer dialog, which ends Pi's wait; the service also gives it when it held no steer, kept its steers held or its time limit for handing them over passed

Provides:
- Turn marker, turn-handled, steer and rewind records in the session file
- A turn marker whose data is the turn key and, for a keyed message, its `messageKey`
- A turn marker with a key of its own for a run Pi starts by itself while no turn is open
- A pause after each model answer with its tool calls, in which the service can hand over held steers; none after a failed or aborted answer
- The model's answer to a side question, or its error, as JSON in the file the command names
- The names of the engine's own commands, which are hidden from consumers
- The step's tool calls in the steer dialog, for the step hook
- A step-stop record and an aborted run when the service answers that dialog with `stop`

Invariants:
- The types of the engine's turn, steer, step-stop, injected context and rewind records have their only home here; others import them, so this file imports nothing at run time but Pi's packages and Node modules, and Pi's only lazily
- A command registered here must also be in the engine command set, else consumers see it
- The service must send the turn marker right before the prompt that starts the turn
- The service must report a refused prompt behind a marker, else the turn stays open and the next run Pi starts by itself gets no marker
- The `context` handler must run last: an extension with such a handler loaded after this one makes side questions miss its edits and the prompt cache

State:
- Whether a turn is open, from its marker until Pi settles or the turn is closed without a run
- Whether a turn is opening, that is, whether the next message is its first and not a steer
- The last model request of this process, in memory, which a side question repeats

Facts:
- Runtime imports are limited to Pi's own packages and Node's file module, loaded only while a question is asked: Pi loads the file by path into its own process, where harness-bridge does not resolve, and the service imports it for its constants
- Pi waits after a model answer until the service answers the steer dialog or the run is aborted, because Pi reads steers right after that handler
- A side question repeats the session's last request with the same prompt and tools and with the session's current model and level, so the provider's prompt cache is reused unless model or level changed since
- Before the first request of a process, or after a rewind or compaction dropped what it held, the question is built from the session file instead
- A side question that repeats the last request while a run goes on leaves out newer messages, since they can hold a tool call without its result
- A user message that is not the first after a marker is recorded as a steer, just before Pi appends the message
- A system message neither opens a turn nor ends its opening, since Pi can emit one before the turn's user message
- The rewind record is what makes a move survive a reload, because Pi takes a file's last line as the current position; a move Pi refuses leaves no record
- Rewinding restores the active tools afterwards, since Pi's navigation brings back tools the session may no longer be granted
- A `running` delivery that finds Pi idle does nothing and stays unread: Pi is idle only after the turn's last run settled, so a run started then would go on with an ended turn. The service delivers it at the turn's end
- A run started from an `agent_settled` handler gets its marker, but the service counts it to the turn before
- A turn is ended by recording step-stop and aborting: Pi 1.11 lets a `turn_end` handler ask for more turns, not for an end
- Pi hands the results of a script's nested calls only to the script, so their images are kept in the script result's `details.nestedImages` (the latest 20, `nestedImagesLeftOut` counts the rest): shown to the user, never sent to the model
- Pi resizes a large image after the `tool_result` handler, so the script may hold a smaller copy than the one kept: both count as the same image

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](service/commands.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sendOnce.ts`](service/sendOnce.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TURN_MARKER_TYPE`](#interface-TURN_MARKER_TYPE) | constant | ×6 | ×6 |  | `packages/harness-bridge/src/pi/piExtension.ts:10` |
| [`INJECTED_CONTEXT_TYPE`](#interface-INJECTED_CONTEXT_TYPE) | constant | ×3 | ×5 |  | `packages/harness-bridge/src/pi/piExtension.ts:20` |
| [`TURN_HANDLED_TYPE`](#interface-TURN_HANDLED_TYPE) | constant | ×3 | ×3 |  | `packages/harness-bridge/src/pi/piExtension.ts:15` |
| [`REWIND_RECORD_TYPE`](#interface-REWIND_RECORD_TYPE) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/piExtension.ts:23` |
| [`STEP_STOP_TYPE`](#interface-STEP_STOP_TYPE) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/piExtension.ts:17` |
| [`BTW_COMMAND`](#interface-BTW_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;BTW_COMMAND> &lt;BtwCommandInput as JSON>` makes Pi answer a question outside the conversation. | `packages/harness-bridge/src/pi/piExtension.ts:25` |
| [`BtwAnswer`](#interface-BtwAnswer) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/piExtension.ts:57` |
| [`BtwCommandInput`](#interface-BtwCommandInput) | type | ×1 | ×1 | `answerFile`: where the `BtwAnswer` goes, as JSON; it exists once the command's prompt is answered. | `packages/harness-bridge/src/pi/piExtension.ts:56` |
| [`ENGINE_COMMANDS`](#interface-ENGINE_COMMANDS) | constant | ×1 | ×1 | Every command this extension registers: the engine's own, never offered to a consumer. | `packages/harness-bridge/src/pi/piExtension.ts:34-41` |
| [`INJECT_COMMAND`](#interface-INJECT_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;INJECT_COMMAND> &lt;InjectCommandInput as JSON>` makes Pi take an injected context. | `packages/harness-bridge/src/pi/piExtension.ts:19` |
| [`InjectCommandInput`](#interface-InjectCommandInput) | type | ×1 | ×1 | `details` are stored with the message as they are. | `packages/harness-bridge/src/pi/piExtension.ts:53` |
| [`InjectDelivery`](#interface-InjectDelivery) | type | ×1 | ×2 | How the injected context reaches the agent: `start` begins a run with it, `running` adds it to the run going on and… | `packages/harness-bridge/src/pi/piExtension.ts:51` |
| [`REWIND_COMMAND`](#interface-REWIND_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;REWIND_COMMAND> &lt;RewindCommandInput as JSON>` makes Pi move its leaf and record the move. | `packages/harness-bridge/src/pi/piExtension.ts:22` |
| [`RewindCommandInput`](#interface-RewindCommandInput) | type | ×1 | ×1 | `target`: the entry the conversation goes back to; `request`: names the rewind record of this call. | `packages/harness-bridge/src/pi/piExtension.ts:44` |
| [`STEER_MARK_TYPE`](#interface-STEER_MARK_TYPE) | constant | ×1 | ×2 |  | `packages/harness-bridge/src/pi/piExtension.ts:16` |
| [`STEER_OPENING_TITLE`](#interface-STEER_OPENING_TITLE) | constant | ×1 | ×1 | The title of the dialog that asks the service for the steers it holds. Its placeholder is the step's `StepCall[]` as… | `packages/harness-bridge/src/pi/piExtension.ts:30` |
| [`STEP_STOP_ANSWER`](#interface-STEP_STOP_ANSWER) | constant | ×1 | ×1 | The answer to a steer opening that ends the turn there. | `packages/harness-bridge/src/pi/piExtension.ts:32` |
| [`StepCall`](#interface-StepCall) | type | ×1 | ×1 | One tool call of a step, as `RunStep.calls` lists it. | `packages/harness-bridge/src/pi/piExtension.ts:69` |
| [`TURN_HANDLED_COMMAND`](#interface-TURN_HANDLED_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_HANDLED_COMMAND> &lt;key>` makes Pi append the turn-handled record of `key`. | `packages/harness-bridge/src/pi/piExtension.ts:12` |
| [`TURN_MARKER_COMMAND`](#interface-TURN_MARKER_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_MARKER_COMMAND> &lt;key> [&lt;message key as JSON>]` makes Pi append the turn marker of `key`. | `packages/harness-bridge/src/pi/piExtension.ts:9` |
| [`TURN_REFUSED_COMMAND`](#interface-TURN_REFUSED_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_REFUSED_COMMAND>` tells the extension that the marked turn starts no run. | `packages/harness-bridge/src/pi/piExtension.ts:14` |
| [`RewindRecordData`](#interface-RewindRecordData) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/piExtension.ts:45` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/piExtension.ts:110-231` |

<a id="interface-TURN_MARKER_TYPE"></a>

**`TURN_MARKER_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:10` · constant · ×6 files · ×6 uses

```ts
export const TURN_MARKER_TYPE
```

<a id="interface-INJECTED_CONTEXT_TYPE"></a>

**`INJECTED_CONTEXT_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:20` · constant · ×3 files · ×5 uses

```ts
export const INJECTED_CONTEXT_TYPE
```

<a id="interface-TURN_HANDLED_TYPE"></a>

**`TURN_HANDLED_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:15` · constant · ×3 files · ×3 uses

```ts
export const TURN_HANDLED_TYPE
```

<a id="interface-REWIND_RECORD_TYPE"></a>

**`REWIND_RECORD_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:23` · constant · ×2 files · ×2 uses

```ts
export const REWIND_RECORD_TYPE
```

<a id="interface-STEP_STOP_TYPE"></a>

**`STEP_STOP_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:17` · constant · ×2 files · ×2 uses

```ts
export const STEP_STOP_TYPE
```

<a id="interface-BTW_COMMAND"></a>

**`BTW_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:25` · constant · ×1 files · ×1 uses

```ts
export const BTW_COMMAND
```

The prompt `/<BTW_COMMAND> <BtwCommandInput as JSON>` makes Pi answer a question outside the conversation.

<a id="interface-BtwAnswer"></a>

**`BtwAnswer`** · `packages/harness-bridge/src/pi/piExtension.ts:57` · type · ×1 files · ×2 uses

```ts
export type BtwAnswer
```

<a id="interface-BtwCommandInput"></a>

**`BtwCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:56` · type · ×1 files · ×1 uses

```ts
export type BtwCommandInput
```

`answerFile`: where the `BtwAnswer` goes, as JSON; it exists once the command's prompt is answered.

<a id="interface-ENGINE_COMMANDS"></a>

**`ENGINE_COMMANDS`** · `packages/harness-bridge/src/pi/piExtension.ts:34-41` · constant · ×1 files · ×1 uses

```ts
export const ENGINE_COMMANDS: ReadonlySet<string>
```

Every command this extension registers: the engine's own, never offered to a consumer.

<a id="interface-INJECT_COMMAND"></a>

**`INJECT_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:19` · constant · ×1 files · ×1 uses

```ts
export const INJECT_COMMAND
```

The prompt `/<INJECT_COMMAND> <InjectCommandInput as JSON>` makes Pi take an injected context.

<a id="interface-InjectCommandInput"></a>

**`InjectCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:53` · type · ×1 files · ×1 uses

```ts
export type InjectCommandInput
```

`details` are stored with the message as they are.

<a id="interface-InjectDelivery"></a>

**`InjectDelivery`** · `packages/harness-bridge/src/pi/piExtension.ts:51` · type · ×1 files · ×2 uses

```ts
export type InjectDelivery
```

How the injected context reaches the agent: `start` begins a run with it, `running` adds it to the run going on and
does nothing once that run is over, `idle` appends it without a run.

<a id="interface-REWIND_COMMAND"></a>

**`REWIND_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:22` · constant · ×1 files · ×1 uses

```ts
export const REWIND_COMMAND
```

The prompt `/<REWIND_COMMAND> <RewindCommandInput as JSON>` makes Pi move its leaf and record the move.

<a id="interface-RewindCommandInput"></a>

**`RewindCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:44` · type · ×1 files · ×1 uses

```ts
export type RewindCommandInput
```

`target`: the entry the conversation goes back to; `request`: names the rewind record of this call.

<a id="interface-STEER_MARK_TYPE"></a>

**`STEER_MARK_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:16` · constant · ×1 files · ×2 uses

```ts
export const STEER_MARK_TYPE
```

<a id="interface-STEER_OPENING_TITLE"></a>

**`STEER_OPENING_TITLE`** · `packages/harness-bridge/src/pi/piExtension.ts:30` · constant · ×1 files · ×1 uses

```ts
export const STEER_OPENING_TITLE
```

The title of the dialog that asks the service for the steers it holds. Its placeholder is the step's `StepCall[]` as
JSON; its answer says the steers are queued in Pi, or is `STEP_STOP_ANSWER`.

<a id="interface-STEP_STOP_ANSWER"></a>

**`STEP_STOP_ANSWER`** · `packages/harness-bridge/src/pi/piExtension.ts:32` · constant · ×1 files · ×1 uses

```ts
export const STEP_STOP_ANSWER
```

The answer to a steer opening that ends the turn there.

<a id="interface-StepCall"></a>

**`StepCall`** · `packages/harness-bridge/src/pi/piExtension.ts:69` · type · ×1 files · ×1 uses

```ts
export type StepCall
```

One tool call of a step, as `RunStep.calls` lists it.

<a id="interface-TURN_HANDLED_COMMAND"></a>

**`TURN_HANDLED_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:12` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_COMMAND
```

The prompt `/<TURN_HANDLED_COMMAND> <key>` makes Pi append the turn-handled record of `key`.

<a id="interface-TURN_MARKER_COMMAND"></a>

**`TURN_MARKER_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:9` · constant · ×1 files · ×1 uses

```ts
export const TURN_MARKER_COMMAND
```

The prompt `/<TURN_MARKER_COMMAND> <key> [<message key as JSON>]` makes Pi append the turn marker of `key`.

<a id="interface-TURN_REFUSED_COMMAND"></a>

**`TURN_REFUSED_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:14` · constant · ×1 files · ×1 uses

```ts
export const TURN_REFUSED_COMMAND
```

The prompt `/<TURN_REFUSED_COMMAND>` tells the extension that the marked turn starts no run.

<a id="interface-RewindRecordData"></a>

**`RewindRecordData`** · `packages/harness-bridge/src/pi/piExtension.ts:45` · type · ×0 files · ×0 uses

```ts
export type RewindRecordData
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/piExtension.ts:110-231` · function · ×0 files · ×0 uses

```ts
export default function registerHarnessBridge(pi: PiExtensionApi): void
```
