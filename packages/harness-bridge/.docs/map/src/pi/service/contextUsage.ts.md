# `src/pi/service/contextUsage.ts`

Operation group of contextUsage and contextBreakdown: used tokens from the conversation, window from Pi's model list.

Used tokens are Conversation.contextTokens (0 before any turn and after a compaction), live while Pi runs, else from the file. The breakdown combines the stored AgentDefinition, the latest context-usage widget (kept in memory only) and the transcript.

Consumes:
- Sessions.conversationOf, getSession, setupOf
- models list (contextWindow)
- Pi extension_ui_request setWidget with key context_usage
- src/contextBreakdown.ts

Provides:
- service methods context.usage, context.breakdown; capability contextUsage
- context.usage events when a live session's used tokens change

Invariants:
- the widget report counts only while its turn is still the conversation's latest
- windowTokens is null for a model Pi does not list

State:
- received widget reports per session, in memory; a service restart forgets them

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/contextBreakdown.ts`](../../contextBreakdown.ts.md)
- [`src/pi/definition.ts`](../definition.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONTEXT_USAGE_METHODS`](#interface-CONTEXT_USAGE_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; input `{ id }`. | `src/pi/service/contextUsage.ts:34-37` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/contextUsage.ts:71` |

<a id="interface-CONTEXT_USAGE_METHODS"></a>

**`CONTEXT_USAGE_METHODS`** · `src/pi/service/contextUsage.ts:34-37` · constant · ×1 files · ×2 uses

```ts
export const CONTEXT_USAGE_METHODS
```

The service methods of the `Engine` operations of the same name; input `{ id }`.

<a id="interface-default"></a>

**`default`** · `src/pi/service/contextUsage.ts:71` · unknown · ×1 files · ×1 uses
