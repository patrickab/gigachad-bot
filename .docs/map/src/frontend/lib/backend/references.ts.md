# `src/frontend/lib/backend/references.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](api/index.ts.md)
- [`src/frontend/lib/backend/urls.ts`](urls.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/types.ts`](../domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/features/chat/attachToComposer.ts`](../../features/chat/attachToComposer.ts.md)
- [`src/frontend/features/chat/attachments.ts`](../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/composer/useDraftAttachments.ts`](../../features/chat/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachReference`](#interface-attachReference) | function | ×4 | ×5 | Attach any document as a live reference, re-read on every send. | `src/frontend/lib/backend/references.ts:21-26` |
| [`writeReference`](#interface-writeReference) | function | ×1 | ×1 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`). | `src/frontend/lib/backend/references.ts:34-52` |

<a id="interface-attachReference"></a>

**`attachReference`** · `src/frontend/lib/backend/references.ts:21-26` · function · ×4 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, re-read on every send.

- Mount files (absolute paths) and library PDFs (`PDFs/<name>`) go through the file roots, which follow moved files
- App documents (logical keys) are read by key, text only

<a id="interface-writeReference"></a>

**`writeReference`** · `src/frontend/lib/backend/references.ts:34-52` · function · ×1 files · ×1 uses

```ts
export async function writeReference(path: string, content: string): Promise<void>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`).

- Mount files in place, project documents (`project/<slug>/document/<name>`) and loose notes (`note/<name>`) by name, architecture sources in their workspace
- Throws for sources that are not text documents (PDFs, images), so a text edit never overwrites them
