# `src/frontend/features/mobile/thread/ThreadModelPicker.tsx`

Lets the phone user choose the model an agent thread runs on, grouped by harness.

A harness is the agent program that runs a thread, each with its own models.

Consumes:
- The catalog of harnesses and their models, shared with the desktop

Provides:
- Keeps the thinking level where the newly picked model offers it
- Lets the user change the thinking level when the current model is listed with more than one

Facts:
- Only available harnesses with models are offered; an unlisted current model shows but cannot be picked
- It is disabled until the thread's current model is known

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/features/mobile/ModelSheet.tsx`](../ModelSheet.tsx.md)
- [`src/frontend/features/threads/threadLists.ts`](../../threads/threadLists.ts.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../../../hooks/usePreviewModels.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/new/NewSession.tsx`](../new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadModelPicker`](#interface-ThreadModelPicker) | function | ×2 | ×2 |  | `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:15-44` |

<a id="interface-ThreadModelPicker"></a>

**`ThreadModelPicker`** · `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:15-44` · function · ×2 files · ×2 uses

```tsx
export function ThreadModelPicker({ current: stored, onChange }: { current: ModelRef | null; onChange: (model: ModelRef) => void })
```
