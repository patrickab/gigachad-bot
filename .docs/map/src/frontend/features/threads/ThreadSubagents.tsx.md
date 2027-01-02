# `src/frontend/features/threads/ThreadSubagents.tsx`

The report or error of a subagent a thread started.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/threads/ThreadAgents.tsx`](ThreadAgents.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SubagentDetails`](#interface-SubagentDetails) | function | ×1 | ×1 |  | `src/frontend/features/threads/ThreadSubagents.tsx:13-16` |
| [`hasSubagentDetails`](#interface-hasSubagentDetails) | constant | ×1 | ×1 | Whether there is a report or an error to show. | `src/frontend/features/threads/ThreadSubagents.tsx:11` |

<a id="interface-SubagentDetails"></a>

**`SubagentDetails`** · `src/frontend/features/threads/ThreadSubagents.tsx:13-16` · function · ×1 files · ×1 uses

```tsx
export function SubagentDetails({ threadId, subagent }: { threadId: string; subagent: Subagent })
```

<a id="interface-hasSubagentDetails"></a>

**`hasSubagentDetails`** · `src/frontend/features/threads/ThreadSubagents.tsx:11` · constant · ×1 files · ×1 uses

```tsx
export const hasSubagentDetails
```

Whether there is a report or an error to show.
