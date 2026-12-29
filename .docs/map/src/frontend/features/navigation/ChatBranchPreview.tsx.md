# `src/frontend/features/navigation/ChatBranchPreview.tsx`

Draws the branch tree of the open chat above its sidebar row, with merge and delete per branch.

Shown only for a chat that has branches and is itself open or an ancestor of the open chat. Branches are grouped by the question they split off from; clicking a group opens the parent chat at that question.

Consumes:
- Branch metadata and the chat id index from the branch context
- The open chat file and the last revealed question of the tab in front

Provides:
- Navigation to a branch or a branch point, and merge and undoable delete of a branch
- The reason of a failed merge below the branch's row, until the next merge of that branch

Invariants:
- Merge is offered only while the branch's metadata does not say its parent has diverged

Facts:
- The divergence flag comes from the backend's last histories read and can lag behind another device, so a merge that is offered can still be refused
- Children whose chat id is not in the loaded metadata are left out of the tree
- A file visited twice becomes a leaf, which guards against cyclic metadata
- Children without a branch point are grouped under question 0

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](useDeleteChat.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/domain/histories.ts`](../../lib/domain/histories.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatBranchPreview`](#interface-ChatBranchPreview) | function | ×1 | ×1 | The branches of the chat `file`, while it or one of them is the active chat. | `src/frontend/features/navigation/ChatBranchPreview.tsx:137-145` |

<a id="interface-ChatBranchPreview"></a>

**`ChatBranchPreview`** · `src/frontend/features/navigation/ChatBranchPreview.tsx:137-145` · function · ×1 files · ×1 uses

```tsx
export function ChatBranchPreview({ file, activeFile, activeQaIndex }: Active & { file: string })
```

The branches of the chat `file`, while it or one of them is the active chat.
