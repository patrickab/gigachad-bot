# `src/frontend/lib/client/api/documents.ts`

Backend calls that list, create, move, rename and delete the documents of projects and loose notes.

Consumes:
- Backend routes under `/api/documents` and the file-root route that adds disk files to a project

Provides:
- Document lists per project, of loose notes and across all projects
- Text and binary writes that overwrite, and the creation of a text document that is refused for a taken name
- A text write that, given the text it was made from, merges with the stored changes and answers the stored text, or rejects with 409

Invariants:
- An empty project slug addresses loose notes outside any project when writing text, moving, renaming or deleting; binary writes and adding files need a project

Facts:
- A text write answers `content` only when a base was passed
- Deleting answers only the keys and paths that are really gone: a mounted file that was merely unlinked is not among them
- Renaming can rewrite other files that refer to the document; their paths come back in `changed` and need re-reading
- A folder holding a root `.tex` is added as one folder entry, other folders expand to their valid files
- File bodies are cast because the schema types a file part as a string while a form carries the bytes

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../domain/projects.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)
- [`src/frontend/lib/client/state/documentChanges.ts`](../state/documentChanges.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createDocument`](#interface-createDocument) | function | ×4 | ×3 | Store the new document `name`, rejected with 409 when the name is taken. | `src/frontend/lib/client/api/documents.ts:63-65` |
| [`writeBinaryDocument`](#interface-writeBinaryDocument) | function | ×4 | ×3 |  | `src/frontend/lib/client/api/documents.ts:78-81` |
| [`writeDocument`](#interface-writeDocument) | function | ×3 | ×3 | Save the document `name`, over the stored one when it exists. | `src/frontend/lib/client/api/documents.ts:72-76` |
| [`addDocument`](#interface-addDocument) | function | ×2 | ×1 |  | `src/frontend/lib/client/api/documents.ts:33-35` |
| [`addRootFilesToProject`](#interface-addRootFilesToProject) | function | ×2 | ×1 | Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders… | `src/frontend/lib/client/api/documents.ts:17-19` |
| [`listAllDocuments`](#interface-listAllDocuments) | function | ×2 | ×1 |  | `src/frontend/lib/client/api/documents.ts:25-27` |
| [`listNotes`](#interface-listNotes) | function | ×2 | ×1 |  | `src/frontend/lib/client/api/documents.ts:29-31` |
| [`listProjectDocuments`](#interface-listProjectDocuments) | function | ×2 | ×1 |  | `src/frontend/lib/client/api/documents.ts:21-23` |
| [`RenamedDocument`](#interface-RenamedDocument) | type | ×1 | ×0 | The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it). | `src/frontend/lib/client/api/documents.ts:55` |
| [`moveDocument`](#interface-moveDocument) | function | ×0 | ×0 |  | `src/frontend/lib/client/api/documents.ts:44-47` |
| [`moveDocumentToFolder`](#interface-moveDocumentToFolder) | function | ×0 | ×0 | Move the stored project file `path` into the file-root `folder`, every project then references the file on disk. | `src/frontend/lib/client/api/documents.ts:50-52` |
| [`removeDocument`](#interface-removeDocument) | function | ×0 | ×0 | Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only… | `src/frontend/lib/client/api/documents.ts:38-42` |
| [`renameDocument`](#interface-renameDocument) | function | ×0 | ×0 |  | `src/frontend/lib/client/api/documents.ts:57-60` |

<a id="interface-createDocument"></a>

**`createDocument`** · `src/frontend/lib/client/api/documents.ts:63-65` · function · ×4 files · ×3 uses

```ts
export async function createDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument>
```

Store the new document `name`, rejected with 409 when the name is taken.

<a id="interface-writeBinaryDocument"></a>

**`writeBinaryDocument`** · `src/frontend/lib/client/api/documents.ts:78-81` · function · ×4 files · ×3 uses

```ts
export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument>
```

<a id="interface-writeDocument"></a>

**`writeDocument`** · `src/frontend/lib/client/api/documents.ts:72-76` · function · ×3 files · ×3 uses

```ts
export async function writeDocument(slug: string, name: string, content: string, base: string | undefined): Promise<ProjectDocument & { content?: string }>
```

Save the document `name`, over the stored one when it exists.
- With `base`, the text `content` was made from, changes the document got since are merged in and the stored text is
  answered; an `ApiError` of status 409 when they cannot be, nothing is written then

<a id="interface-addDocument"></a>

**`addDocument`** · `src/frontend/lib/client/api/documents.ts:33-35` · function · ×2 files · ×1 uses

```ts
export async function addDocument(slug: string, path: string): Promise<ProjectDocument>
```

<a id="interface-addRootFilesToProject"></a>

**`addRootFilesToProject`** · `src/frontend/lib/client/api/documents.ts:17-19` · function · ×2 files · ×1 uses

```ts
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]>
```

Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files.

<a id="interface-listAllDocuments"></a>

**`listAllDocuments`** · `src/frontend/lib/client/api/documents.ts:25-27` · function · ×2 files · ×1 uses

```ts
export async function listAllDocuments(): Promise<ProjectDocument[]>
```

<a id="interface-listNotes"></a>

**`listNotes`** · `src/frontend/lib/client/api/documents.ts:29-31` · function · ×2 files · ×1 uses

```ts
export async function listNotes(signal?: AbortSignal): Promise<ProjectDocument[]>
```

<a id="interface-listProjectDocuments"></a>

**`listProjectDocuments`** · `src/frontend/lib/client/api/documents.ts:21-23` · function · ×2 files · ×1 uses

```ts
export async function listProjectDocuments(slug: string, signal?: AbortSignal): Promise<ProjectDocument[]>
```

<a id="interface-RenamedDocument"></a>

**`RenamedDocument`** · `src/frontend/lib/client/api/documents.ts:55` · type · ×1 files · ×0 uses

```ts
export type RenamedDocument
```

The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it).

<a id="interface-moveDocument"></a>

**`moveDocument`** · `src/frontend/lib/client/api/documents.ts:44-47` · function · ×0 files · ×0 uses

```ts
export async function moveDocument(path: string, fromSlug: string, toSlug: string): Promise<ProjectDocument>
```

<a id="interface-moveDocumentToFolder"></a>

**`moveDocumentToFolder`** · `src/frontend/lib/client/api/documents.ts:50-52` · function · ×0 files · ×0 uses

```ts
export async function moveDocumentToFolder(path: string, folder: string): Promise<ProjectDocument>
```

Move the stored project file `path` into the file-root `folder`, every project then references the file on disk.

<a id="interface-removeDocument"></a>

**`removeDocument`** · `src/frontend/lib/client/api/documents.ts:38-42` · function · ×0 files · ×0 uses

```ts
export async function removeDocument(slug: string, path: string): Promise<string[]>
```

Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only unlinked stays out).

<a id="interface-renameDocument"></a>

**`renameDocument`** · `src/frontend/lib/client/api/documents.ts:57-60` · function · ×0 files · ×0 uses

```ts
export async function renameDocument(slug: string, path: string, name: string): Promise<RenamedDocument>
```
