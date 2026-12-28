# `src/frontend/lib/domain/fileContent.ts`

Decides from a text file's path and content what kind of content it is, so that every view treats a file alike.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](types.ts.md)
- [`src/frontend/lib/paths.ts`](../paths.ts.md)
- [`src/frontend/lib/utils.ts`](../utils.ts.md)

## Imported by

- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/useEditorView.ts`](../../features/editor/useEditorView.ts.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fileContentOf`](#interface-fileContentOf) | function | ×6 | ×6 |  | `src/frontend/lib/domain/fileContent.ts:52-59` |
| [`withoutToolHeading`](#interface-withoutToolHeading) | function | ×1 | ×1 | A diagram tool's document without its heading, for a view that has no room for it. | `src/frontend/lib/domain/fileContent.ts:43-45` |
| [`FileContent`](#interface-FileContent) | type | ×0 | ×0 |  | `src/frontend/lib/domain/fileContent.ts:9-17` |

<a id="interface-fileContentOf"></a>

**`fileContentOf`** · `src/frontend/lib/domain/fileContent.ts:52-59` · function · ×6 files · ×6 uses

```ts
export function fileContentOf(path: string, text: string): FileContent
```

<a id="interface-withoutToolHeading"></a>

**`withoutToolHeading`** · `src/frontend/lib/domain/fileContent.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function withoutToolHeading(text: string): string
```

A diagram tool's document without its heading, for a view that has no room for it.

<a id="interface-FileContent"></a>

**`FileContent`** · `src/frontend/lib/domain/fileContent.ts:9-17` · type · ×0 files · ×0 uses

```ts
export type FileContent
```
