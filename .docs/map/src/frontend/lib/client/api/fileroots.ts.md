# `src/frontend/lib/client/api/fileroots.ts`

Backend calls for folders mounted from the backend's disk: listing, mounting, cloning, reading and writing files.

A file root is a folder on the backend host that the user mounted into the app. Its files are used in place, without a copy.

Consumes:
- Backend routes under `/api/fileroots` and the file viewer's text route

Provides:
- The mounts' file tree, optionally showing a git worktree in place of its clone
- The mounts' paths alone, for callers that show no files: the tree is slow and large
- A chat attachment that refers to a live file on disk
- A file write that, given the text it was made from, merges with the changes on disk and answers the stored text, or rejects with 409

Facts:
- Mounting, cloning and unmounting answer nothing: the caller reads the tree again
- Attaching throws when the answer has no path: the schema shares its model with uploads, where the path is optional
- Cloning puts the repository under `~/git` on the backend host
- A write without a base overwrites whatever the file holds
- With a base, a changed `.canvas` or `.ipynb` file is refused, not merged

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../domain/files.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadFileViewerText`](#interface-loadFileViewerText) | function | ×10 | ×17 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/client/api/fileroots.ts:67-70` |
| [`writeRootFile`](#interface-writeRootFile) | function | ×8 | ×8 | Write a mounted file. | `src/frontend/lib/client/api/fileroots.ts:61-64` |
| [`listRootFiles`](#interface-listRootFiles) | function | ×4 | ×4 |  | `src/frontend/lib/client/api/fileroots.ts:10-12` |
| [`addFileRoot`](#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/client/api/fileroots.ts:30-32` |
| [`attachRootFile`](#interface-attachRootFile) | function | ×1 | ×1 | Attach a FileRoots file as a live reference: no copy, content is read from the source. | `src/frontend/lib/client/api/fileroots.ts:73-85` |
| [`browseDirectories`](#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/client/api/fileroots.ts:45-47` |
| [`cloneFileRoot`](#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/client/api/fileroots.ts:35-37` |
| [`fileRootPaths`](#interface-fileRootPaths) | function | ×1 | ×1 | The absolute paths of the mounts that exist, without listing their files. | `src/frontend/lib/client/api/fileroots.ts:20-23` |
| [`fileRootTree`](#interface-fileRootTree) | function | ×1 | ×1 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/client/api/fileroots.ts:26-28` |
| [`fileRootsEnabled`](#interface-fileRootsEnabled) | function | ×1 | ×1 | Whether any file root is mounted, without listing its files. | `src/frontend/lib/client/api/fileroots.ts:15-17` |
| [`readFileRootRendered`](#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:49-52` |
| [`removeFileRoot`](#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/fileroots.ts:39-42` |

<a id="interface-loadFileViewerText"></a>

**`loadFileViewerText`** · `src/frontend/lib/client/api/fileroots.ts:67-70` · function · ×10 files · ×17 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

Read a file's text content (markdown / unknown-treated-as-text).

<a id="interface-writeRootFile"></a>

**`writeRootFile`** · `src/frontend/lib/client/api/fileroots.ts:61-64` · function · ×8 files · ×8 uses

```ts
export async function writeRootFile(path: string, content: string, base: string | undefined): Promise<string | undefined>
```

Write a mounted file.
- With `base`, the text `content` was made from, changes the file got since are merged in and the stored text is answered;
  an `ApiError` of status 409 when they cannot be, nothing is written then: they touch the same lines, or the file is a
  `.canvas` or `.ipynb`, which is never merged
- With `base` undefined, for a caller that does not know that text, the file is overwritten whatever it holds

<a id="interface-listRootFiles"></a>

**`listRootFiles`** · `src/frontend/lib/client/api/fileroots.ts:10-12` · function · ×4 files · ×4 uses

```ts
export async function listRootFiles(signal?: AbortSignal): Promise<{ enabled: boolean; files: RootFile[] }>
```

<a id="interface-addFileRoot"></a>

**`addFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:30-32` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<void>
```

<a id="interface-attachRootFile"></a>

**`attachRootFile`** · `src/frontend/lib/client/api/fileroots.ts:73-85` · function · ×1 files · ×1 uses

```ts
export async function attachRootFile(path: string): Promise<Attachment>
```

Attach a FileRoots file as a live reference: no copy, content is read from the source.

<a id="interface-browseDirectories"></a>

**`browseDirectories`** · `src/frontend/lib/client/api/fileroots.ts:45-47` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

<a id="interface-cloneFileRoot"></a>

**`cloneFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<void>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

<a id="interface-fileRootPaths"></a>

**`fileRootPaths`** · `src/frontend/lib/client/api/fileroots.ts:20-23` · function · ×1 files · ×1 uses

```ts
export async function fileRootPaths(): Promise<string[]>
```

The absolute paths of the mounts that exist, without listing their files.

<a id="interface-fileRootTree"></a>

**`fileRootTree`** · `src/frontend/lib/client/api/fileroots.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function fileRootTree(worktrees: string[] = [], signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

<a id="interface-fileRootsEnabled"></a>

**`fileRootsEnabled`** · `src/frontend/lib/client/api/fileroots.ts:15-17` · function · ×1 files · ×1 uses

```ts
export async function fileRootsEnabled(signal?: AbortSignal): Promise<{ enabled: boolean }>
```

Whether any file root is mounted, without listing its files.

<a id="interface-readFileRootRendered"></a>

**`readFileRootRendered`** · `src/frontend/lib/client/api/fileroots.ts:49-52` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

<a id="interface-removeFileRoot"></a>

**`removeFileRoot`** · `src/frontend/lib/client/api/fileroots.ts:39-42` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<void>
```
