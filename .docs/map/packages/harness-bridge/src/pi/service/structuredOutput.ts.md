# `packages/harness-bridge/src/pi/service/structuredOutput.ts`

Declares that Pi sessions can answer a message in a requested output schema.

It holds no logic: turn control adds the schema to the prompt when the message is sent, and the turn's result is read from the live conversation while the turn runs, from the session file afterwards.

Consumes:
- Turn control, which carries the schema to the agent

Provides:
- The structured output capability of the plain Pi harness

Facts:
- It registers no method on purpose: the schema travels with the normal send

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/structuredOutput.ts:11` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/structuredOutput.ts:11` · unknown · ×1 files · ×1 uses
