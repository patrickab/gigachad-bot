# `packages/harness-bridge/src/pi/structuredOutput.ts`

Lets a program get JSON of a given schema from a Pi agent: writes the request into the prompt and checks the answer.

The agent is asked to end its turn with JSON matching the schema. The schema travels inside the user message itself, so the session file alone tells which turn asked for what, and a service started later gives the same result. The request is taken off again wherever the user's message is shown. Side questions and handoffs use the same request and check.

Consumes:
- The turn's last non-blank assistant text, or the answer to a side question
- The JSON Schema validator of the MCP SDK

Provides:
- The prompt with the output request appended; `invalid_input` for a schema that does not compile
- The user's text and the schema split apart again
- A turn result with the output, or a failure `output_missing` or `output_invalid`

Invariants:
- The wording of the request is also the format the reader parses: changing it leaves the schema turns of existing files unread

State:
- Compiled validators per distinct schema text, kept for the process's life

Facts:
- Nothing is retried here: one invalid final message fails the turn; the role runner is what asks again
- One code fence around the whole answer is accepted; any other text around the JSON makes it invalid

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitOutputRequest`](#interface-splitOutputRequest) | function | ×3 | ×4 | `text` without the instructions `outputRequestPrompt` appended, and the schema they hold. | `packages/harness-bridge/src/pi/structuredOutput.ts:43-51` |
| [`outputRequestPrompt`](#interface-outputRequestPrompt) | function | ×2 | ×2 | The prompt asking for a final message valid against `schema`; `invalid_input` for a schema that does not compile. | `packages/harness-bridge/src/pi/structuredOutput.ts:33-40` |
| [`outputOf`](#interface-outputOf) | function | ×1 | ×1 | The JSON value of a final message when it is valid against `schema`, else why it is not. | `packages/harness-bridge/src/pi/structuredOutput.ts:97-111` |
| [`structuredResultOf`](#interface-structuredResultOf) | function | ×1 | ×1 | The result of completed turn `turn` that asked for `schema`, from its last non-blank assistant text. | `packages/harness-bridge/src/pi/structuredOutput.ts:58-72` |
| [`OutputRequest`](#interface-OutputRequest) | type | ×0 | ×0 | A user message's text split into what the consumer sent and the schema the turn asked for, if any. | `packages/harness-bridge/src/pi/structuredOutput.ts:30` |

<a id="interface-splitOutputRequest"></a>

**`splitOutputRequest`** · `packages/harness-bridge/src/pi/structuredOutput.ts:43-51` · function · ×3 files · ×4 uses

```ts
export function splitOutputRequest(text: string): OutputRequest
```

`text` without the instructions `outputRequestPrompt` appended, and the schema they hold.

<a id="interface-outputRequestPrompt"></a>

**`outputRequestPrompt`** · `packages/harness-bridge/src/pi/structuredOutput.ts:33-40` · function · ×2 files · ×2 uses

```ts
export function outputRequestPrompt(text: string, schema: JsonSchema): string
```

The prompt asking for a final message valid against `schema`; `invalid_input` for a schema that does not compile.

<a id="interface-outputOf"></a>

**`outputOf`** · `packages/harness-bridge/src/pi/structuredOutput.ts:97-111` · function · ×1 files · ×1 uses

```ts
export function outputOf(finalText: string, schema: JsonSchema): { value: Json } | { problem: string }
```

The JSON value of a final message when it is valid against `schema`, else why it is not.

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
