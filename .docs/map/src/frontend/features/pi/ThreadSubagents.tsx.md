# `src/frontend/features/pi/ThreadSubagents.tsx`

The subagents a thread started, ended ones included, and the report or error of one.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/ThreadAgents.tsx`](ThreadAgents.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSubagents`](#interface-useThreadSubagents) | function | ×2 | ×2 | Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works. | `src/frontend/features/pi/ThreadSubagents.tsx:35-50` |
| [`SubagentDetails`](#interface-SubagentDetails) | function | ×1 | ×1 |  | `src/frontend/features/pi/ThreadSubagents.tsx:55-58` |
| [`hasSubagentDetails`](#interface-hasSubagentDetails) | constant | ×1 | ×1 | Whether there is a report or an error to show. | `src/frontend/features/pi/ThreadSubagents.tsx:53` |

<a id="interface-useThreadSubagents"></a>

**`useThreadSubagents`** · `src/frontend/features/pi/ThreadSubagents.tsx:35-50` · function · ×2 files · ×2 uses

```tsx
export function useThreadSubagents(threadId: string): readonly Subagent[]
```

Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works.

<a id="interface-SubagentDetails"></a>

**`SubagentDetails`** · `src/frontend/features/pi/ThreadSubagents.tsx:55-58` · function · ×1 files · ×1 uses

```tsx
export function SubagentDetails({ threadId, subagent }: { threadId: string; subagent: Subagent })
```

<a id="interface-hasSubagentDetails"></a>

**`hasSubagentDetails`** · `src/frontend/features/pi/ThreadSubagents.tsx:53` · constant · ×1 files · ×1 uses

```tsx
export const hasSubagentDetails
```

Whether there is a report or an error to show.
