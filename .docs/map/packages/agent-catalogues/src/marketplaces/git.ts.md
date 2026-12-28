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
| [`FOLDER_MODE`](#interface-FOLDER_MODE) | constant | ×2 | ×3 |  | `packages/agent-catalogues/src/marketplaces/git.ts:18` |
| [`fetchCommit`](#interface-fetchCommit) | function | ×2 | ×2 | Fetches one commit without its history into the new repository `gitDirectory`. | `packages/agent-catalogues/src/marketplaces/git.ts:68-76` |
| [`listTree`](#interface-listTree) | function | ×2 | ×3 | Everything in a commit or tree, folders included, after its root with the path `""`. | `packages/agent-catalogues/src/marketplaces/git.ts:79-90` |
| [`TreeEntry`](#interface-TreeEntry) | type | ×1 | ×1 | `path` has no leading `./`. | `packages/agent-catalogues/src/marketplaces/git.ts:30` |
| [`checkOutTree`](#interface-checkOutTree) | function | ×1 | ×1 | Writes the files of `tree` into the existing, empty `folder`. | `packages/agent-catalogues/src/marketplaces/git.ts:107-113` |
| [`git`](#interface-git) | function | ×1 | ×1 | The output of a git command. Rejects `EngineError`: `invalid_input` when the repository asks for a login, else… | `packages/agent-catalogues/src/marketplaces/git.ts:36-65` |
| [`readTexts`](#interface-readTexts) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/git.ts:92-104` |
| [`GitOptions`](#interface-GitOptions) | type | ×0 | ×0 |  | `packages/agent-catalogues/src/marketplaces/git.ts:20-27` |

<a id="interface-FOLDER_MODE"></a>

**`FOLDER_MODE`** · `packages/agent-catalogues/src/marketplaces/git.ts:18` · constant · ×2 files · ×3 uses

```ts
export const FOLDER_MODE
```

<a id="interface-fetchCommit"></a>

**`fetchCommit`** · `packages/agent-catalogues/src/marketplaces/git.ts:68-76` · function · ×2 files · ×2 uses

```ts
export async function fetchCommit(
  request: { url: string; commit: string; gitDirectory: string; signal?: AbortSignal; isFetchingFilesLater?: boolean },
): Promise<void>
```

Fetches one commit without its history into the new repository `gitDirectory`.

<a id="interface-listTree"></a>

**`listTree`** · `packages/agent-catalogues/src/marketplaces/git.ts:79-90` · function · ×2 files · ×3 uses

```ts
export async function listTree(gitDirectory: string, commitOrTree: string): Promise<TreeEntry[]>
```

Everything in a commit or tree, folders included, after its root with the path `""`.

<a id="interface-TreeEntry"></a>

**`TreeEntry`** · `packages/agent-catalogues/src/marketplaces/git.ts:30` · type · ×1 files · ×1 uses

```ts
export type TreeEntry
```

`path` has no leading `./`.

<a id="interface-checkOutTree"></a>

**`checkOutTree`** · `packages/agent-catalogues/src/marketplaces/git.ts:107-113` · function · ×1 files · ×1 uses

```ts
export async function checkOutTree(
  request: { gitDirectory: string; tree: string; folder: string; scratchFolder: string; signal?: AbortSignal },
): Promise<void>
```

Writes the files of `tree` into the existing, empty `folder`.

<a id="interface-git"></a>

**`git`** · `packages/agent-catalogues/src/marketplaces/git.ts:36-65` · function · ×1 files · ×1 uses

```ts
export async function git(args: string[], options: GitOptions = {}): Promise<Buffer>
```

The output of a git command. Rejects `EngineError`: `invalid_input` when the repository asks for a login, else
`unavailable` with git's last words.

<a id="interface-readTexts"></a>

**`readTexts`** · `packages/agent-catalogues/src/marketplaces/git.ts:92-104` · function · ×1 files · ×1 uses

```ts
export async function readTexts(gitDirectory: string, hashes: string[]): Promise<string[]>
```

<a id="interface-GitOptions"></a>

**`GitOptions`** · `packages/agent-catalogues/src/marketplaces/git.ts:20-27` · type · ×0 files · ×0 uses

```ts
export type GitOptions
```
