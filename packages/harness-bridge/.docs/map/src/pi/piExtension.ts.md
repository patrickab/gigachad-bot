# `src/pi/piExtension.ts`

The engine's own Pi extension in every Pi process: turn marker, turn-handled record, steer mark, injections, rewind.

Pi loads it by path outside this package's module graph, so it imports nothing and declares the few extension API shapes it uses. The service imports its exported constants (command names, record types) and drives it by sending `/harness-bridge-*` prompts over RPC.

Consumes:
- Pi extension API: registerCommand, appendEntry, sendMessage, on("message_end"), getActiveTools, setActiveTools, command context isIdle and navigateTree

Provides:
- default factory registerHarnessBridge
- TURN_MARKER_COMMAND, TURN_HANDLED_COMMAND, INJECT_COMMAND, REWIND_COMMAND, ENGINE_COMMANDS, REWIND_RECORD_TYPE and the command input types

Invariants:
- import-free
- record type strings repeat those of transcriptItems.ts and must stay equal
- a command registered here must be listed in ENGINE_COMMANDS
- a rewind leaves the active tools as they were before the move: the session's setup (the launch's --tools) decides them, not the target branch's recorded loadout

Facts:
- Rewind moves the leaf with navigateTree and then appends a record whose parentId is the new leaf; a session file's leaf on load is its last entry, so the record makes the move survive a reload
- Pi 1.11's navigateTree re-activates the tool loadout the target branch's system messages recorded; the rewind command sets the tools active before the move back afterwards (checked on real pi 1.11 with --no-builtin-tools --tools +read)
- Pi emits a system message (prompt sections, tool changes) through message_end before a turn's user message; the steer-mark handler skips it so it neither opens a turn nor ends its opening
- `/harness-bridge-turn-handled <key>` appends custom entry `harness-bridge.turn-handled` with data { turn: key } and ends the turn's opening; the service sends it after a turn's prompt was answered `handled`
- A command run as an RPC prompt is awaited before the prompt is answered; a throwing handler shows only as extension_error and the prompt is still answered `handled`

## Directory

- [`src/pi/`](../pi.md)

## Imported by

- [`src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`src/pi/service/commands.ts`](service/commands.ts.md)
- [`src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`src/pi/service/liveSession.ts`](service/liveSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REWIND_RECORD_TYPE`](#interface-REWIND_RECORD_TYPE) | constant | ×2 | ×2 |  | `src/pi/piExtension.ts:47` |
| [`ENGINE_COMMANDS`](#interface-ENGINE_COMMANDS) | constant | ×1 | ×1 | The commands this extension registers: the engine's own, never offered to a consumer. | `src/pi/piExtension.ts:49-54` |
| [`INJECT_COMMAND`](#interface-INJECT_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;INJECT_COMMAND> &lt;InjectCommandInput as JSON>` makes Pi take an injected context. | `src/pi/piExtension.ts:43` |
| [`InjectCommandInput`](#interface-InjectCommandInput) | type | ×1 | ×1 | `details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`. | `src/pi/piExtension.ts:64` |
| [`InjectDelivery`](#interface-InjectDelivery) | type | ×1 | ×2 | How the injected context reaches the agent. | `src/pi/piExtension.ts:62` |
| [`REWIND_COMMAND`](#interface-REWIND_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;REWIND_COMMAND> &lt;RewindCommandInput as JSON>` makes Pi move its leaf and record the move. | `src/pi/piExtension.ts:46` |
| [`RewindCommandInput`](#interface-RewindCommandInput) | type | ×1 | ×1 | `target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own. | `src/pi/piExtension.ts:57` |
| [`TURN_HANDLED_COMMAND`](#interface-TURN_HANDLED_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_HANDLED_COMMAND> &lt;key>` makes Pi append the turn-handled record of `key`. | `src/pi/piExtension.ts:39` |
| [`TURN_MARKER_COMMAND`](#interface-TURN_MARKER_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_MARKER_COMMAND> &lt;key>` makes Pi append the turn marker of `key`. | `src/pi/piExtension.ts:36` |
| [`RewindRecordData`](#interface-RewindRecordData) | type | ×0 | ×0 | The `data` of a rewind record. | `src/pi/piExtension.ts:59` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/pi/piExtension.ts:87-130` |

<a id="interface-REWIND_RECORD_TYPE"></a>

**`REWIND_RECORD_TYPE`** · `src/pi/piExtension.ts:47` · constant · ×2 files · ×2 uses

```ts
export const REWIND_RECORD_TYPE
```

<a id="interface-ENGINE_COMMANDS"></a>

**`ENGINE_COMMANDS`** · `src/pi/piExtension.ts:49-54` · constant · ×1 files · ×1 uses

```ts
export const ENGINE_COMMANDS: ReadonlySet<string>
```

The commands this extension registers: the engine's own, never offered to a consumer.

<a id="interface-INJECT_COMMAND"></a>

**`INJECT_COMMAND`** · `src/pi/piExtension.ts:43` · constant · ×1 files · ×1 uses

```ts
export const INJECT_COMMAND
```

The prompt `/<INJECT_COMMAND> <InjectCommandInput as JSON>` makes Pi take an injected context.

<a id="interface-InjectCommandInput"></a>

**`InjectCommandInput`** · `src/pi/piExtension.ts:64` · type · ×1 files · ×1 uses

```ts
export type InjectCommandInput
```

`details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`.

<a id="interface-InjectDelivery"></a>

**`InjectDelivery`** · `src/pi/piExtension.ts:62` · type · ×1 files · ×2 uses

```ts
export type InjectDelivery
```

How the injected context reaches the agent.

<a id="interface-REWIND_COMMAND"></a>

**`REWIND_COMMAND`** · `src/pi/piExtension.ts:46` · constant · ×1 files · ×1 uses

```ts
export const REWIND_COMMAND
```

The prompt `/<REWIND_COMMAND> <RewindCommandInput as JSON>` makes Pi move its leaf and record the move.

<a id="interface-RewindCommandInput"></a>

**`RewindCommandInput`** · `src/pi/piExtension.ts:57` · type · ×1 files · ×1 uses

```ts
export type RewindCommandInput
```

`target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own.

<a id="interface-TURN_HANDLED_COMMAND"></a>

**`TURN_HANDLED_COMMAND`** · `src/pi/piExtension.ts:39` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_COMMAND
```

The prompt `/<TURN_HANDLED_COMMAND> <key>` makes Pi append the turn-handled record of `key`.

<a id="interface-TURN_MARKER_COMMAND"></a>

**`TURN_MARKER_COMMAND`** · `src/pi/piExtension.ts:36` · constant · ×1 files · ×1 uses

```ts
export const TURN_MARKER_COMMAND
```

The prompt `/<TURN_MARKER_COMMAND> <key>` makes Pi append the turn marker of `key`.

<a id="interface-RewindRecordData"></a>

**`RewindRecordData`** · `src/pi/piExtension.ts:59` · type · ×0 files · ×0 uses

```ts
export type RewindRecordData
```

The `data` of a rewind record.

<a id="interface-default"></a>

**`default`** · `src/pi/piExtension.ts:87-130` · function · ×0 files · ×0 uses

```ts
export default function registerHarnessBridge(pi: PiExtensionApi): void
```
