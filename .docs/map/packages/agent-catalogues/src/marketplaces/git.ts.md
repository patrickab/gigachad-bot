# `packages/agent-catalogues/src/marketplaces/git.ts`

Runs git on repositories of strangers, cut off from the user's and machine's settings and limited to https.

Consumes:
- The `git` program

Provides:
- Fetching one commit without history, listing and checking out trees

Invariants:
- `GIT_ALLOW_PROTOCOL=https` is the last guard on the https rule; `marketplace.ts` checks each address before git sees it

Facts:
- Git LFS files are delivered unresolved

## Directory

- [`packages/agent-catalogues/src/marketplaces/`](../marketplaces.md)

## Imported by

- [`packages/agent-catalogues/src/marketplaces/download.ts`](download.ts.md)
- [`packages/agent-catalogues/src/marketplaces/marketplace.ts`](marketplace.ts.md)
- [`packages/agent-catalogues/src/marketplaces/repositoryCache.ts`](repositoryCache.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FOLDER_MODE`](#interface-FOLDER_MODE) | constant | ×2 | ×3 |  | `packages/agent-catalogues/src/marketplaces/git.ts:21` |
| [`fetchCommit`](#interface-fetchCommit) | function | ×2 | ×2 | Fetches one commit without its history into the new repository `gitDirectory`. | `packages/agent-catalogues/src/marketplaces/git.ts:71-79` |
| [`listTree`](#interface-listTree) | function | ×2 | ×3 | Everything in a commit or tree, folders included; first itself, with the path `""`. | `packages/agent-catalogues/src/marketplaces/git.ts:82-93` |
| [`TreeEntry`](#interface-TreeEntry) | type | ×1 | ×1 | One file, link or folder of a commit; `path` has no leading `./`. | `packages/agent-catalogues/src/marketplaces/git.ts:33` |
| [`checkOutTree`](#interface-checkOutTree) | function | ×1 | ×1 | Writes the files of a folder's `tree` into the existing, empty `folder`. | `packages/agent-catalogues/src/marketplaces/git.ts:111-117` |
| [`git`](#interface-git) | function | ×1 | ×1 | The output of a git command. Rejects `EngineError`: `unavailable` with git's last words when it fails, `invalid_input`… | `packages/agent-catalogues/src/marketplaces/git.ts:39-68` |
| [`readTexts`](#interface-readTexts) | function | ×1 | ×1 | The texts of the files with these hashes, in their order. | `packages/agent-catalogues/src/marketplaces/git.ts:96-108` |
| [`GitOptions`](#interface-GitOptions) | type | ×0 | ×0 |  | `packages/agent-catalogues/src/marketplaces/git.ts:23-30` |

<a id="interface-FOLDER_MODE"></a>

**`FOLDER_MODE`** · `packages/agent-catalogues/src/marketplaces/git.ts:21` · constant · ×2 files · ×3 uses

```ts
export const FOLDER_MODE
```

<a id="interface-fetchCommit"></a>

**`fetchCommit`** · `packages/agent-catalogues/src/marketplaces/git.ts:71-79` · function · ×2 files · ×2 uses

```ts
export async function fetchCommit(
  request: { url: string; commit: string; gitDirectory: string; signal?: AbortSignal; isFetchingFilesLater?: boolean },
): Promise<void>
```

Fetches one commit without its history into the new repository `gitDirectory`.

<a id="interface-listTree"></a>

**`listTree`** · `packages/agent-catalogues/src/marketplaces/git.ts:82-93` · function · ×2 files · ×3 uses

```ts
export async function listTree(gitDirectory: string, commitOrTree: string): Promise<TreeEntry[]>
```

Everything in a commit or tree, folders included; first itself, with the path `""`.

<a id="interface-TreeEntry"></a>

**`TreeEntry`** · `packages/agent-catalogues/src/marketplaces/git.ts:33` · type · ×1 files · ×1 uses

```ts
export type TreeEntry
```

One file, link or folder of a commit; `path` has no leading `./`.

<a id="interface-checkOutTree"></a>

**`checkOutTree`** · `packages/agent-catalogues/src/marketplaces/git.ts:111-117` · function · ×1 files · ×1 uses

```ts
export async function checkOutTree(
  request: { gitDirectory: string; tree: string; folder: string; scratchFolder: string; signal?: AbortSignal },
): Promise<void>
```

Writes the files of a folder's `tree` into the existing, empty `folder`.

<a id="interface-git"></a>

**`git`** · `packages/agent-catalogues/src/marketplaces/git.ts:39-68` · function · ×1 files · ×1 uses

```ts
export async function git(args: string[], options: GitOptions = {}): Promise<Buffer>
```

The output of a git command. Rejects `EngineError`: `unavailable` with git's last words when it fails, `invalid_input`
when the repository asks for a login.

<a id="interface-readTexts"></a>

**`readTexts`** · `packages/agent-catalogues/src/marketplaces/git.ts:96-108` · function · ×1 files · ×1 uses

```ts
export async function readTexts(gitDirectory: string, hashes: string[]): Promise<string[]>
```

The texts of the files with these hashes, in their order.

<a id="interface-GitOptions"></a>

**`GitOptions`** · `packages/agent-catalogues/src/marketplaces/git.ts:23-30` · type · ×0 files · ×0 uses

```ts
export type GitOptions
```
