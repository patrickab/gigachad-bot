# `src/frontend/features/mobile/thread/ThreadFactory.tsx`

The phone thread view of the factory work a session supervises: its waves and the agents at work for it.

Consumes:
- The thread's factory work, handed in by the thread screen

Provides:
- Agents at work first, then open waves, then finished ones

Facts:
- Finished waves are listed, finished agents are not: only `activeAgents` is handed in
- An agent row shows its name and one-line description and opens nothing

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../factory/states.ts.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/useThreadWork.ts`](../../threads/useThreadWork.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadFactory`](#interface-ThreadFactory) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ThreadFactory.tsx:11-32` |

<a id="interface-ThreadFactory"></a>

**`ThreadFactory`** · `src/frontend/features/mobile/thread/ThreadFactory.tsx:11-32` · function · ×1 files · ×1 uses

```tsx
export function ThreadFactory({ work }: { work: ThreadWork })
```
