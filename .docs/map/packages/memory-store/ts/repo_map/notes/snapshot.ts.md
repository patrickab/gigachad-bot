# `packages/memory-store/ts/repo_map/notes/snapshot.ts`

Reads the whole map of a repository in one call, or only its directories with their overviews.

Consumers that need everything at once, such as the run that fills the map and the map viewer, use the whole read. Readers of overviews alone use the directories read, which skips notes and source analysis and is therefore much cheaper. In both, the module tree is read once and shared by files and directories, so they describe the same state.

Consumes:
- The module tree of the working tree, or of a commit when one is given
- The file reads with headers, interface rows and parse diagnostics; for the directories read the headers alone
- The stored overview versions of each directory

Provides:
- Files and directories sorted by path, plus interface rows and the files that did not parse cleanly
- The directories alone, equal to those of the whole read at the same tree and store, with every file's header comment
- For each directory the overview version the tree shows, with its stale reasons on the same tree
- The module tree alone, of the working tree or a commit, for views of the test paths it leaves out

Invariants:
- The whole read reads every file once per call and analyses once each file of a language with a grammar
- The directories read opens no note log and analyses no source
- Creates nothing but the checkout record and, in the whole read, the parse cache

Facts:
- A malformed note log fails the whole read only, one outside the tree only while a file of the tree has no own note; a malformed overview log of a directory of the tree, or the older shared one, fails both
- The default is the working tree, while an overview write checks against HEAD by default: with uncommitted changes the two can show different overview versions and stale reasons
- Of the logs per directory only those of directories in the tree are opened, beside the older shared log, so overviews of removed directories do not appear

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](../pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](../checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](../explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](../module-map/test-support.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/render/render.ts`](../render/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readRepository`](#interface-readRepository) | function | ×9 | ×10 | The whole map of the working tree or of `options.commit`. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:19-29` |
| [`readDirectories`](#interface-readDirectories) | function | ×7 | ×11 | The directories of `readRepository` and every file's header comment; reads no note and analyses no source. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:32-41` |
| [`DirectoriesRead`](#interface-DirectoriesRead) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/notes/snapshot.ts:11-16` |
| [`readModuleTree`](#interface-readModuleTree) | function | ×1 | ×1 | The module tree of the working tree or of `commit`. | `packages/memory-store/ts/repo_map/notes/snapshot.ts:57-59` |

<a id="interface-readRepository"></a>

**`readRepository`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:19-29` · function · ×9 files · ×10 uses

```ts
export async function readRepository(repositoryDir: string, options: NotesReadOptions = {}): Promise<RepositorySnapshot>
```

The whole map of the working tree or of `options.commit`.

<a id="interface-readDirectories"></a>

**`readDirectories`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:32-41` · function · ×7 files · ×11 uses

```ts
export async function readDirectories(repositoryDir: string, options: NotesReadOptions = {}): Promise<DirectoriesRead>
```

The directories of `readRepository` and every file's header comment; reads no note and analyses no source.

<a id="interface-DirectoriesRead"></a>

**`DirectoriesRead`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:11-16` · interface · ×1 files · ×0 uses

```ts
export interface DirectoriesRead
```

<a id="interface-readModuleTree"></a>

**`readModuleTree`** · `packages/memory-store/ts/repo_map/notes/snapshot.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function readModuleTree(repositoryDir: string, commit: string | undefined): Promise<ModuleTree>
```

The module tree of the working tree or of `commit`.
