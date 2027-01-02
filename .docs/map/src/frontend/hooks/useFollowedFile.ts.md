# `src/frontend/hooks/useFollowedFile.ts`

Reads a file for a read-only view and again whenever it changes, keeping the last content until the new one is read.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/hooks/useFollowFiles.ts`](useFollowFiles.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](useLoaded.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/domain/types.ts`](../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../features/mobile/files/MarkdownFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadRenderedDocument`](#interface-loadRenderedDocument) | function | ×2 | ×2 | The document at `path` as a read-only view renders it. | `src/frontend/hooks/useFollowedFile.ts:17-22` |
| [`useFollowedFile`](#interface-useFollowedFile) | function | ×2 | ×2 | What `load(path)` reads of the file, read again on each change unless `isFollowing` is off. `load` must be stable. | `src/frontend/hooks/useFollowedFile.ts:30-41` |
| [`RenderedDocument`](#interface-RenderedDocument) | type | ×1 | ×1 |  | `src/frontend/hooks/useFollowedFile.ts:12-14` |

<a id="interface-loadRenderedDocument"></a>

**`loadRenderedDocument`** · `src/frontend/hooks/useFollowedFile.ts:17-22` · function · ×2 files · ×2 uses

```ts
export async function loadRenderedDocument(path: string): Promise<RenderedDocument>
```

The document at `path` as a read-only view renders it.

<a id="interface-useFollowedFile"></a>

**`useFollowedFile`** · `src/frontend/hooks/useFollowedFile.ts:30-41` · function · ×2 files · ×2 uses

```ts
export function useFollowedFile<T>(path: string, load: (path: string) => Promise<T>, { isFollowing = true } = {}): { latest: T | null; error: unknown }
```

What `load(path)` reads of the file, read again on each change unless `isFollowing` is off. `load` must be stable.

- `latest` is the last value read of `path`, it also stays when a later read fails
- `error` is why the current read failed, else null

<a id="interface-RenderedDocument"></a>

**`RenderedDocument`** · `src/frontend/hooks/useFollowedFile.ts:12-14` · type · ×1 files · ×1 uses

```ts
export type RenderedDocument
```
