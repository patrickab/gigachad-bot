# `packages/harness-bridge/src/pi/service/contextUsage.ts`

Answers how full a session's context window is and what fills it, and announces changes.

Consumes:
- The conversation's token count from its last counted assistant usage: the live one while a turn runs, else the file's
- The context window Pi lists for the session's current model
- The context usage widget a Pi extension sends, which is never written to the session file
- The session's stored agent definition, whose context files are read anew for each breakdown

Provides:
- Used and total tokens of a session; the total is null for a model Pi does not list
- A breakdown of the used tokens by part, estimated when no current widget report exists
- A usage event whenever a live session's used tokens change from the value last announced

Invariants:
- A widget report counts only while the turn in which it arrived is still the conversation's latest

State:
- The latest widget report per session, in the service's memory only; a restart falls back to estimates

Facts:
- The breakdown uses the stored definition, not the resolved launch one, which keeps no context file paths or skill names
- A session started in a terminal has no stored setup: without a widget all its tokens count as conversation
- The value at a Pi process's start counts as already announced, so no event is sent for it
- Built-in tools the definition's `toolLimit` excludes are left out of the estimate

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/contextBreakdown.ts`](../../contextBreakdown.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/contextUsage.ts:63` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/contextUsage.ts:63` · unknown · ×1 files · ×1 uses
