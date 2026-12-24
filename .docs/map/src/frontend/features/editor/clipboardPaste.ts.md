# `src/frontend/features/editor/clipboardPaste.ts`

Pastes from the clipboard into LaTeX and Markdown files, storing screenshots as image files near them.

A document cannot hold a picture, so a pasted screenshot is saved in an `imgs/` folder, beside a Markdown file or in a LaTeX file's project folder, and the paste becomes a reference to that file.

Consumes:
- The backend route that stores the image and answers with its reference and the files it changed
- The browser clipboard, which needs the user's permission

Provides:
- Text wins over a picture; an empty result when the clipboard holds neither
- Every stored or changed file is announced to the app's file followers
- Failures reject with a message fit to show the user

Invariants:
- Images are stored only for absolute `.tex` or `.md` paths

Facts:
- Only PNG pictures are recognised

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/latex.ts`](../../lib/domain/latex.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readClipboardForPaste`](#interface-readClipboardForPaste) | function | ×1 | ×1 | What the browser clipboard pastes into the document at *path*: the plain text, else a PNG as its stored reference and a… | `src/frontend/features/editor/clipboardPaste.ts:24-35` |
| [`storeClipboardImage`](#interface-storeClipboardImage) | function | ×1 | ×1 | Store the PNG in `imgs/` next to the document at *path*, announce what changed, resolve to the stored image. Rejects… | `src/frontend/features/editor/clipboardPaste.ts:12-21` |

<a id="interface-readClipboardForPaste"></a>

**`readClipboardForPaste`** · `src/frontend/features/editor/clipboardPaste.ts:24-35` · function · ×1 files · ×1 uses

```ts
export async function readClipboardForPaste(path: string): Promise<string>
```

What the browser clipboard pastes into the document at *path*: the plain text, else a PNG as its stored reference and a newline. Rejects with a readable message.

<a id="interface-storeClipboardImage"></a>

**`storeClipboardImage`** · `src/frontend/features/editor/clipboardPaste.ts:12-21` · function · ×1 files · ×1 uses

```ts
export async function storeClipboardImage(path: string, image: Blob): Promise<StoredImage>
```

Store the PNG in `imgs/` next to the document at *path*, announce what changed, resolve to the stored image. Rejects with a readable message.
