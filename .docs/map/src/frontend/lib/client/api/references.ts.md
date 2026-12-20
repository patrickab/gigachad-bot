# `src/frontend/lib/client/api/references.ts`

Live chat references: attach any app or disk file by path, re-read on every send, and write a text reference back to…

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
