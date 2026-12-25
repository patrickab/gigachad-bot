# `src/frontend/lib/client/state/documentChanges.ts`

Deletes, renames and moves documents and updates open views and document lists to match.

Consumes:
- The document API requests, the file events and the shared document lists

Provides:
- One call per change that sends the request, announces removed, moved or rewritten files and reads the affected lists again

Invariants:
- Files are announced before any list is read, since an open editor saves to the old path until then
- A refused request announces nothing

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/documents.ts`](../api/documents.ts.md)
- [`src/frontend/lib/client/state/fileEvents.ts`](fileEvents.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renameDocument`](#interface-renameDocument) | function | ×3 | ×3 | Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. | `src/frontend/lib/client/state/documentChanges.ts:18-27` |
| [`deleteDocument`](#interface-deleteDocument) | function | ×2 | ×2 | Delete `path` from project `scope` (the loose notes for ""). | `src/frontend/lib/client/state/documentChanges.ts:12-15` |
| [`moveDocument`](#interface-moveDocument) | function | ×1 | ×1 | Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. | `src/frontend/lib/client/state/documentChanges.ts:30-34` |
| [`moveDocumentToFolder`](#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. | `src/frontend/lib/client/state/documentChanges.ts:37-42` |

<a id="interface-renameDocument"></a>

**`renameDocument`** · `src/frontend/lib/client/state/documentChanges.ts:18-27` · function · ×3 files · ×3 uses

```ts
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument>
```

Rename `path` of project `scope` (a note when empty) and resolve with the renamed document.

<a id="interface-deleteDocument"></a>

**`deleteDocument`** · `src/frontend/lib/client/state/documentChanges.ts:12-15` · function · ×2 files · ×2 uses

```ts
export async function deleteDocument(scope: string, path: string): Promise<void>
```

Delete `path` from project `scope` (the loose notes for "").

<a id="interface-moveDocument"></a>

**`moveDocument`** · `src/frontend/lib/client/state/documentChanges.ts:30-34` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromScope: string, toScope: string): Promise<void>
```

Move `path` from project `fromScope` into project `toScope`, "" being the loose notes.

<a id="interface-moveDocumentToFolder"></a>

**`moveDocumentToFolder`** · `src/frontend/lib/client/state/documentChanges.ts:37-42` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<void>
```

Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file.
