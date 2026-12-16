# `src/frontend/lib/backend/api/fileroots.ts`

File root routes under /fileroots.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../domain/files.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../domain/types.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadFileViewerText`](#interface-loadFileViewerText) | function | ×8 | ×13 | Read a file's text content (markdown / unknown-treated-as-text). | `src/frontend/lib/backend/api/fileroots.ts:51-54` |
| [`writeRootFile`](#interface-writeRootFile) | function | ×6 | ×6 |  | `src/frontend/lib/backend/api/fileroots.ts:46-48` |
| [`addFileRoot`](#interface-addFileRoot) | function | ×2 | ×2 |  | `src/frontend/lib/backend/api/fileroots.ts:23-25` |
| [`fileRootTree`](#interface-fileRootTree) | function | ×2 | ×2 | Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. | `src/frontend/lib/backend/api/fileroots.ts:19-21` |
| [`attachRootFile`](#interface-attachRootFile) | function | ×1 | ×1 | Attach a FileRoots file as a live reference: no copy, content is read from the source. | `src/frontend/lib/backend/api/fileroots.ts:57-63` |
| [`browseDirectories`](#interface-browseDirectories) | function | ×1 | ×1 | List a backend directory for picking a workspace; `~` is the backend user's home. | `src/frontend/lib/backend/api/fileroots.ts:37-39` |
| [`cloneFileRoot`](#interface-cloneFileRoot) | function | ×1 | ×1 | Clone an https or ssh git link into `~/git/&lt;repository>` on the backend host and mount it. | `src/frontend/lib/backend/api/fileroots.ts:28-30` |
| [`fileRootsEnabled`](#interface-fileRootsEnabled) | function | ×1 | ×1 | Whether any file root is mounted, without listing its files. | `src/frontend/lib/backend/api/fileroots.ts:12-14` |
| [`listRootFiles`](#interface-listRootFiles) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:7-9` |
| [`readFileRootRendered`](#interface-readFileRootRendered) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:41-44` |
| [`removeFileRoot`](#interface-removeFileRoot) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/fileroots.ts:32-34` |

<a id="interface-loadFileViewerText"></a>

**`loadFileViewerText`** · `src/frontend/lib/backend/api/fileroots.ts:51-54` · function · ×8 files · ×13 uses

```ts
export async function loadFileViewerText(path: string): Promise<string>
```

Read a file's text content (markdown / unknown-treated-as-text).

<a id="interface-writeRootFile"></a>

**`writeRootFile`** · `src/frontend/lib/backend/api/fileroots.ts:46-48` · function · ×6 files · ×6 uses

```ts
export async function writeRootFile(path: string, content: string): Promise<void>
```

<a id="interface-addFileRoot"></a>

**`addFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:23-25` · function · ×2 files · ×2 uses

```ts
export async function addFileRoot(path: string): Promise<RootTree>
```

<a id="interface-fileRootTree"></a>

**`fileRootTree`** · `src/frontend/lib/backend/api/fileroots.ts:19-21` · function · ×2 files · ×2 uses

```ts
export async function fileRootTree(worktrees: string[] = [], signal?: AbortSignal): Promise<RootTree>
```

Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead.

<a id="interface-attachRootFile"></a>

**`attachRootFile`** · `src/frontend/lib/backend/api/fileroots.ts:57-63` · function · ×1 files · ×1 uses

```ts
export async function attachRootFile(path: string): Promise<Attachment>
```

Attach a FileRoots file as a live reference: no copy, content is read from the source.

<a id="interface-browseDirectories"></a>

**`browseDirectories`** · `src/frontend/lib/backend/api/fileroots.ts:37-39` · function · ×1 files · ×1 uses

```ts
export async function browseDirectories(path: string): Promise<DirectoryListing>
```

List a backend directory for picking a workspace; `~` is the backend user's home.

<a id="interface-cloneFileRoot"></a>

**`cloneFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function cloneFileRoot(url: string): Promise<RootTree>
```

Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it.

<a id="interface-fileRootsEnabled"></a>

**`fileRootsEnabled`** · `src/frontend/lib/backend/api/fileroots.ts:12-14` · function · ×1 files · ×1 uses

```ts
export async function fileRootsEnabled(signal?: AbortSignal): Promise<{ enabled: boolean }>
```

Whether any file root is mounted, without listing its files.

<a id="interface-listRootFiles"></a>

**`listRootFiles`** · `src/frontend/lib/backend/api/fileroots.ts:7-9` · function · ×1 files · ×1 uses

```ts
export async function listRootFiles(signal?: AbortSignal): Promise<{ enabled: boolean; files: RootFile[] }>
```

<a id="interface-readFileRootRendered"></a>

**`readFileRootRendered`** · `src/frontend/lib/backend/api/fileroots.ts:41-44` · function · ×1 files · ×1 uses

```ts
export async function readFileRootRendered(path: string): Promise<string>
```

<a id="interface-removeFileRoot"></a>

**`removeFileRoot`** · `src/frontend/lib/backend/api/fileroots.ts:32-34` · function · ×1 files · ×1 uses

```ts
export async function removeFileRoot(path: string): Promise<RootTree>
```
