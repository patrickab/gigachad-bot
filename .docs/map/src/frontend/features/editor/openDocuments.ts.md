# `src/frontend/features/editor/openDocuments.ts`

Saving the unsaved text of an open document editor before the document moves to another place, where a new editor reads…

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`saveOpenDocument`](#interface-saveOpenDocument) | function | ×2 | ×2 | Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is. | `src/frontend/features/editor/openDocuments.ts:22-25` |
| [`useSavesOnMove`](#interface-useSavesOnMove) | function | ×1 | ×1 | Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored. The editor tells the user… | `src/frontend/features/editor/openDocuments.ts:8-19` |

<a id="interface-saveOpenDocument"></a>

**`saveOpenDocument`** · `src/frontend/features/editor/openDocuments.ts:22-25` · function · ×2 files · ×2 uses

```ts
export async function saveOpenDocument(path: string): Promise<boolean>
```

Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is.

<a id="interface-useSavesOnMove"></a>

**`useSavesOnMove`** · `src/frontend/features/editor/openDocuments.ts:8-19` · function · ×1 files · ×1 uses

```ts
export function useSavesOnMove(path: string, save: () => Promise<boolean>)
```

Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored. The editor tells the user why.
