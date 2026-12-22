# `src/pi/structuredOutput.ts`

Pure logic for structured output: appends a JSON-schema request to a prompt and validates the final assistant text.

Pi 1.11 has no final-answer schema feature (its tool `outputSchema` and `constrainedSampling` apply to tools only), so the engine asks in the prompt text, then trims, strips one code fence and validates with the MCP SDK's Ajv validator; nothing is retried.

Consumes:
- Ajv validator from @modelcontextprotocol/sdk
- JsonSchema and TurnResult contract types

Provides:
- outputRequestPrompt, splitOutputRequest, structuredResultOf

Invariants:
- The instructions' wording is the format the reader parses; changing it leaves existing schema turns unread
- A schema that does not compile is refused invalid_input before sending

## Directory

- [`src/pi/`](../pi.md)

## Imported by

- [`src/pi/catalogue.ts`](catalogue.ts.md)
- [`src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`splitOutputRequest`](#interface-splitOutputRequest) | function | ×3 | ×4 | `text` without the instructions `outputRequestPrompt` appended, and the schema they hold. | `src/pi/structuredOutput.ts:42-50` |
| [`outputRequestPrompt`](#interface-outputRequestPrompt) | function | ×1 | ×1 | The prompt asking for a final message valid against `schema`; `invalid_input` for a schema that does not compile. | `src/pi/structuredOutput.ts:32-39` |
| [`structuredResultOf`](#interface-structuredResultOf) | function | ×1 | ×1 | The result of completed turn `turn` that asked for `schema`, from its last non-blank assistant text. | `src/pi/structuredOutput.ts:57-71` |
| [`OutputRequest`](#interface-OutputRequest) | type | ×0 | ×0 | A user message's text split into what the consumer sent and the schema the turn asked for, if any. | `src/pi/structuredOutput.ts:29` |

<a id="interface-splitOutputRequest"></a>

**`splitOutputRequest`** · `src/pi/structuredOutput.ts:42-50` · function · ×3 files · ×4 uses

```ts
export function splitOutputRequest(text: string): OutputRequest
```

`text` without the instructions `outputRequestPrompt` appended, and the schema they hold.

<a id="interface-outputRequestPrompt"></a>

**`outputRequestPrompt`** · `src/pi/structuredOutput.ts:32-39` · function · ×1 files · ×1 uses

```ts
export function outputRequestPrompt(text: string, schema: JsonSchema): string
```

The prompt asking for a final message valid against `schema`; `invalid_input` for a schema that does not compile.

<a id="interface-structuredResultOf"></a>

**`structuredResultOf`** · `src/pi/structuredOutput.ts:57-71` · function · ×1 files · ×1 uses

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

**`OutputRequest`** · `src/pi/structuredOutput.ts:29` · type · ×0 files · ×0 uses

```ts
export type OutputRequest
```

A user message's text split into what the consumer sent and the schema the turn asked for, if any.
