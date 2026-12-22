# `packages/harness-bridge/src/pi/piExtension.ts`

The Pi engine's own Pi extension, loaded into every Pi process the service starts (`--extension <this file>`).

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](service/commands.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REWIND_RECORD_TYPE`](#interface-REWIND_RECORD_TYPE) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/piExtension.ts:47` |
| [`ENGINE_COMMANDS`](#interface-ENGINE_COMMANDS) | constant | ×1 | ×1 | The commands this extension registers: the engine's own, never offered to a consumer. | `packages/harness-bridge/src/pi/piExtension.ts:49-54` |
| [`INJECT_COMMAND`](#interface-INJECT_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;INJECT_COMMAND> &lt;InjectCommandInput as JSON>` makes Pi take an injected context. | `packages/harness-bridge/src/pi/piExtension.ts:43` |
| [`InjectCommandInput`](#interface-InjectCommandInput) | type | ×1 | ×1 | `details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`. | `packages/harness-bridge/src/pi/piExtension.ts:64` |
| [`InjectDelivery`](#interface-InjectDelivery) | type | ×1 | ×2 | How the injected context reaches the agent. | `packages/harness-bridge/src/pi/piExtension.ts:62` |
| [`REWIND_COMMAND`](#interface-REWIND_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;REWIND_COMMAND> &lt;RewindCommandInput as JSON>` makes Pi move its leaf and record the move. | `packages/harness-bridge/src/pi/piExtension.ts:46` |
| [`RewindCommandInput`](#interface-RewindCommandInput) | type | ×1 | ×1 | `target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own. | `packages/harness-bridge/src/pi/piExtension.ts:57` |
| [`TURN_HANDLED_COMMAND`](#interface-TURN_HANDLED_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_HANDLED_COMMAND> &lt;key>` makes Pi append the turn-handled record of `key`. | `packages/harness-bridge/src/pi/piExtension.ts:39` |
| [`TURN_MARKER_COMMAND`](#interface-TURN_MARKER_COMMAND) | constant | ×1 | ×1 | The prompt `/&lt;TURN_MARKER_COMMAND> &lt;key>` makes Pi append the turn marker of `key`. | `packages/harness-bridge/src/pi/piExtension.ts:36` |
| [`RewindRecordData`](#interface-RewindRecordData) | type | ×0 | ×0 | The `data` of a rewind record. | `packages/harness-bridge/src/pi/piExtension.ts:59` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/piExtension.ts:87-130` |

<a id="interface-REWIND_RECORD_TYPE"></a>

**`REWIND_RECORD_TYPE`** · `packages/harness-bridge/src/pi/piExtension.ts:47` · constant · ×2 files · ×2 uses

```ts
export const REWIND_RECORD_TYPE
```

<a id="interface-ENGINE_COMMANDS"></a>

**`ENGINE_COMMANDS`** · `packages/harness-bridge/src/pi/piExtension.ts:49-54` · constant · ×1 files · ×1 uses

```ts
export const ENGINE_COMMANDS: ReadonlySet<string>
```

The commands this extension registers: the engine's own, never offered to a consumer.

<a id="interface-INJECT_COMMAND"></a>

**`INJECT_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:43` · constant · ×1 files · ×1 uses

```ts
export const INJECT_COMMAND
```

The prompt `/<INJECT_COMMAND> <InjectCommandInput as JSON>` makes Pi take an injected context.

<a id="interface-InjectCommandInput"></a>

**`InjectCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:64` · type · ×1 files · ×1 uses

```ts
export type InjectCommandInput
```

`details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`.

<a id="interface-InjectDelivery"></a>

**`InjectDelivery`** · `packages/harness-bridge/src/pi/piExtension.ts:62` · type · ×1 files · ×2 uses

```ts
export type InjectDelivery
```

How the injected context reaches the agent.

<a id="interface-REWIND_COMMAND"></a>

**`REWIND_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:46` · constant · ×1 files · ×1 uses

```ts
export const REWIND_COMMAND
```

The prompt `/<REWIND_COMMAND> <RewindCommandInput as JSON>` makes Pi move its leaf and record the move.

<a id="interface-RewindCommandInput"></a>

**`RewindCommandInput`** · `packages/harness-bridge/src/pi/piExtension.ts:57` · type · ×1 files · ×1 uses

```ts
export type RewindCommandInput
```

`target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own.

<a id="interface-TURN_HANDLED_COMMAND"></a>

**`TURN_HANDLED_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:39` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_COMMAND
```

The prompt `/<TURN_HANDLED_COMMAND> <key>` makes Pi append the turn-handled record of `key`.

<a id="interface-TURN_MARKER_COMMAND"></a>

**`TURN_MARKER_COMMAND`** · `packages/harness-bridge/src/pi/piExtension.ts:36` · constant · ×1 files · ×1 uses

```ts
export const TURN_MARKER_COMMAND
```

The prompt `/<TURN_MARKER_COMMAND> <key>` makes Pi append the turn marker of `key`.

<a id="interface-RewindRecordData"></a>

**`RewindRecordData`** · `packages/harness-bridge/src/pi/piExtension.ts:59` · type · ×0 files · ×0 uses

```ts
export type RewindRecordData
```

The `data` of a rewind record.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/piExtension.ts:87-130` · function · ×0 files · ×0 uses

```ts
export default function registerHarnessBridge(pi: PiExtensionApi): void
```
