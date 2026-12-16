# `src/frontend/lib/backend/api/documents.ts`

Project document routes under /documents.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../domain/projects.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeDocument`](#interface-writeDocument) | function | ×5 | ×6 |  | `src/frontend/lib/backend/api/documents.ts:51-53` |
| [`writeBinaryDocument`](#interface-writeBinaryDocument) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/documents.ts:55-60` |
| [`removeDocument`](#interface-removeDocument) | function | ×2 | ×2 | Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only… | `src/frontend/lib/backend/api/documents.ts:31-33` |
| [`RenamedDocument`](#interface-RenamedDocument) | type | ×1 | ×1 | The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it). | `src/frontend/lib/backend/api/documents.ts:45` |
| [`addDocument`](#interface-addDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:26-28` |
| [`addRootFilesToProject`](#interface-addRootFilesToProject) | function | ×1 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/backend/api/documents.ts:10-12` |
| [`listAllDocuments`](#interface-listAllDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:18-20` |
| [`listNotes`](#interface-listNotes) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:22-24` |
| [`listProjectDocuments`](#interface-listProjectDocuments) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:14-16` |
| [`moveDocument`](#interface-moveDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:35-37` |
| [`moveDocumentToFolder`](#interface-moveDocumentToFolder) | function | ×1 | ×1 | Move the stored project file `path` into the file-root `folder`, every project then references the file on disk. | `src/frontend/lib/backend/api/documents.ts:40-42` |
| [`renameDocument`](#interface-renameDocument) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/documents.ts:47-49` |
| [`storeDrawing`](#interface-storeDrawing) | function | ×1 | ×1 | Store a rendered canvas (.jpg) as a database asset. | `src/frontend/lib/backend/api/documents.ts:63-65` |

<a id="interface-writeDocument"></a>

**`writeDocument`** · `src/frontend/lib/backend/api/documents.ts:51-53` · function · ×5 files · ×6 uses

```ts
export async function writeDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

<a id="interface-writeBinaryDocument"></a>

**`writeBinaryDocument`** · `src/frontend/lib/backend/api/documents.ts:55-60` · function · ×3 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

<a id="interface-removeDocument"></a>

**`removeDocument`** · `src/frontend/lib/backend/api/documents.ts:31-33` · function · ×2 files · ×2 uses

```ts
export async function removeDocument(slug: string, path: string): Promise<string[]>
```

Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only unlinked stays out).

<a id="interface-RenamedDocument"></a>

**`RenamedDocument`** · `src/frontend/lib/backend/api/documents.ts:45` · type · ×1 files · ×1 uses

```ts
export type RenamedDocument
```

The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it).

<a id="interface-addDocument"></a>

**`addDocument`** · `src/frontend/lib/backend/api/documents.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

<a id="interface-addRootFilesToProject"></a>

**`addRootFilesToProject`** · `src/frontend/lib/backend/api/documents.ts:10-12` · function · ×1 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

<a id="interface-listAllDocuments"></a>

**`listAllDocuments`** · `src/frontend/lib/backend/api/documents.ts:18-20` · function · ×1 files · ×1 uses

```ts
export async function listAllDocuments(): Promise<ProjectDocument[]>
```

<a id="interface-listNotes"></a>

**`listNotes`** · `src/frontend/lib/backend/api/documents.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function listNotes(signal?: AbortSignal): Promise<ProjectDocument[]>
```

<a id="interface-listProjectDocuments"></a>

**`listProjectDocuments`** · `src/frontend/lib/backend/api/documents.ts:14-16` · function · ×1 files · ×1 uses

```ts
export async function listProjectDocuments(slug: string, signal?: AbortSignal): Promise<ProjectDocument[]>
```

<a id="interface-moveDocument"></a>

**`moveDocument`** · `src/frontend/lib/backend/api/documents.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function moveDocument(path: string, fromSlug: string, toSlug: string): Promise<ProjectDocument>
```

<a id="interface-moveDocumentToFolder"></a>

**`moveDocumentToFolder`** · `src/frontend/lib/backend/api/documents.ts:40-42` · function · ×1 files · ×1 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<ProjectDocument>
```

Move the stored project file `path` into the file-root `folder`, every project then references the file on disk.

<a id="interface-renameDocument"></a>

**`renameDocument`** · `src/frontend/lib/backend/api/documents.ts:47-49` · function · ×1 files · ×1 uses

```ts
export async function renameDocument(slug: string, path: string, name: string): Promise<RenamedDocument>
```

<a id="interface-storeDrawing"></a>

**`storeDrawing`** · `src/frontend/lib/backend/api/documents.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function storeDrawing(filename: string, blob: Blob): Promise<void>
```

Store a rendered canvas (.jpg) as a database asset.
