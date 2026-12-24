# `src/frontend/features/chat/toolRun.tsx`

Converts a chat's tool call into the form agent sessions use, so both share one tool row.

Consumes:
- Tool call records of a chat, with status, summary and timed stages

Provides:
- The call, its run and a stage timeline with ticking timers

Invariants:
- A changed call must arrive as a new record object: the conversion is cached by record identity

State:
- A weak cache from record to its converted run

Facts:
- Old saved records have no status and keep their summary as the result
- A running stage's timer ticks locally but never shows less than the server's duration

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](toolRenderers.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chatToolRun`](#interface-chatToolRun) | function | ×1 | ×1 | `record` as a Pi tool call and run, built once per record. | `src/frontend/features/chat/toolRun.tsx:23-40` |
| [`ChatToolRun`](#interface-ChatToolRun) | interface | ×0 | ×0 | The chat's tool call as Pi's row reads it: the call, its run (the full record in `run.result.details`) and its stage… | `src/frontend/features/chat/toolRun.tsx:12-16` |

<a id="interface-chatToolRun"></a>

**`chatToolRun`** · `src/frontend/features/chat/toolRun.tsx:23-40` · function · ×1 files · ×1 uses

```tsx
export function chatToolRun(record: ToolCallRecord): ChatToolRun
```

`record` as a Pi tool call and run, built once per record.

<a id="interface-ChatToolRun"></a>

**`ChatToolRun`** · `src/frontend/features/chat/toolRun.tsx:12-16` · interface · ×0 files · ×0 uses

```tsx
export interface ChatToolRun
```

The chat's tool call as Pi's row reads it: the call, its run (the full record in `run.result.details`) and its stage timeline.
