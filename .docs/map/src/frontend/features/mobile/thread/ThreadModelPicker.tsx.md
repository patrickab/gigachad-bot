# `src/frontend/features/mobile/thread/ThreadModelPicker.tsx`

The phone's model picker of an agent thread: a native select over the harness catalog's models, grouped by harness.

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/features/threads/threadLists.ts`](../../threads/threadLists.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadModelPicker`](#interface-ThreadModelPicker) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:14-43` |

<a id="interface-ThreadModelPicker"></a>

**`ThreadModelPicker`** · `src/frontend/features/mobile/thread/ThreadModelPicker.tsx:14-43` · function · ×1 files · ×1 uses

```tsx
export function ThreadModelPicker({ current, onChange }: { current: ModelRef | null; onChange: (model: ModelRef) => void })
```
