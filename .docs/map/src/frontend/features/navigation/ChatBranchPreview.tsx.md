# `src/frontend/features/navigation/ChatBranchPreview.tsx`

?

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](useDeleteChat.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../lib/domain/histories.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatBranchPreview`](#interface-ChatBranchPreview) | function | ×1 | ×1 | Show the active chat's branch genealogy before its standard tree row. | `src/frontend/features/navigation/ChatBranchPreview.tsx:142-150` |

<a id="interface-ChatBranchPreview"></a>

**`ChatBranchPreview`** · `src/frontend/features/navigation/ChatBranchPreview.tsx:142-150` · function · ×1 files · ×1 uses

```tsx
export function ChatBranchPreview({ file, activeFile, activeQaIndex }: Active & { file: string })
```

Show the active chat's branch genealogy before its standard tree row.
