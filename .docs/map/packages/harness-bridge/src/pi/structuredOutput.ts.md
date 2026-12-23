# `packages/harness-bridge/src/pi/structuredOutput.ts`

Structured output of the Pi engine, pure: how a turn asks the agent for a JSON value and how the turn's result is read…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitOutputRequest`](#interface-splitOutputRequest) | function | ×3 | ×4 | `text` without the instructions `outputRequestPrompt` appended, and the schema they hold. | `packages/harness-bridge/src/pi/structuredOutput.ts:43-51` |
| [`outputRequestPrompt`](#interface-outputRequestPrompt) | function | ×1 | ×1 | The prompt asking for a final message valid against `schema`; `invalid_input` for a schema that does not compile. | `packages/harness-bridge/src/pi/structuredOutput.ts:33-40` |
| [`structuredResultOf`](#interface-structuredResultOf) | function | ×1 | ×1 | The result of completed turn `turn` that asked for `schema`, from its last non-blank assistant text. | `packages/harness-bridge/src/pi/structuredOutput.ts:58-72` |
| [`OutputRequest`](#interface-OutputRequest) | type | ×0 | ×0 | A user message's text split into what the consumer sent and the schema the turn asked for, if any. | `packages/harness-bridge/src/pi/structuredOutput.ts:30` |

<a id="interface-splitOutputRequest"></a>

**`splitOutputRequest`** · `packages/harness-bridge/src/pi/structuredOutput.ts:43-51` · function · ×3 files · ×4 uses

```ts
export function splitOutputRequest(text: string): OutputRequest
```

`text` without the instructions `outputRequestPrompt` appended, and the schema they hold.

<a id="interface-outputRequestPrompt"></a>

**`outputRequestPrompt`** · `packages/harness-bridge/src/pi/structuredOutput.ts:33-40` · function · ×1 files · ×1 uses

```ts
export function outputRequestPrompt(text: string, schema: JsonSchema): string
```

The prompt asking for a final message valid against `schema`; `invalid_input` for a schema that does not compile.

<a id="interface-structuredResultOf"></a>

**`structuredResultOf`** · `packages/harness-bridge/src/pi/structuredOutput.ts:58-72` · function · ×1 files · ×1 uses

```ts
export function structuredResultOf(
  turn: TurnId,
  schema: JsonSchema,
  finalText: string | undefined,
  usage: TurnUsage,
): TurnResult
```

The result of completed turn `turn` that asked for `schema`, from its last non-blank assistant text.

`finalText` `undefined`: the turn gave no assistant text.

<a id="interface-OutputRequest"></a>

**`OutputRequest`** · `packages/harness-bridge/src/pi/structuredOutput.ts:30` · type · ×0 files · ×0 uses

```ts
export type OutputRequest
```

A user message's text split into what the consumer sent and the schema the turn asked for, if any.
