# `src/frontend/lib/client/api/references.ts`

Attaches any app or disk file to a chat as a live reference and saves text edits back to its source.

A live reference is an attachment without a copy: the file is read again on every send. A path's form decides which backend store it belongs to, for attaching as for saving. A save also reaches the open editors of the same document, which would otherwise write their old text back.

Consumes:
- The file-root, document and architecture calls of the API modules
- The path conventions of project documents, loose notes, library PDFs and architecture sources
- The in-page file change announcements and the shared architecture value

Provides:
- One attach and one save that work for every kind of file
- A saved stored document is announced to every open view on this device, and a saved architecture source also replaces the project's shared architecture value

Invariants:
- A PDF or image path throws on saving, so a text edit never overwrites it; any other extension counts as text
- A stored document is announced only after its write succeeded

Facts:
- This device's own change events are withheld from most listeners, so the announcement is what open editors hear; files on disk are left to the file watch
- Absolute paths and `PDFs/` keys go through the backend's attach route, which follows a mounted file that moved but not a library PDF; other keys are read by key
- An image or PDF under any other key is attached without asking the backend, so without extracted text
- A text save to an unrecognised key throws rather than guessing a target
- The MIME type is guessed from the extension and has to match the backend's guess for images, PDFs and markdown

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../paths.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachReference`](#interface-attachReference) | function | ×4 | ×5 | Attach any document as a live reference, re-read on every send. | `src/frontend/lib/client/api/references.ts:22-27` |
| [`writeReference`](#interface-writeReference) | function | ×1 | ×1 | Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`). | `src/frontend/lib/client/api/references.ts:35-53` |

<a id="interface-attachReference"></a>

**`attachReference`** · `src/frontend/lib/client/api/references.ts:22-27` · function · ×4 files · ×5 uses

```ts
export async function attachReference(path: string): Promise<Attachment>
```

Attach any document as a live reference, re-read on every send.

- Mount files (absolute paths) and library PDFs (`PDFs/<name>`) go through the file roots, which follow moved files
- App documents (logical keys) are read by key, text only

<a id="interface-writeReference"></a>

**`writeReference`** · `src/frontend/lib/client/api/references.ts:35-53` · function · ×1 files · ×1 uses

```ts
export async function writeReference(path: string, content: string): Promise<void>
```

Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`).

- Mount files in place, project documents (`project/<slug>/document/<name>`) and loose notes (`note/<name>`) by name, architecture sources in their workspace
- Throws for sources that are not text documents (PDFs, images), so a text edit never overwrites them
