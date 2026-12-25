# `packages/memory-store/ts/repo_map/cli/repository.ts`

Decides which repository a repo-map command means when given a name or a path.

Shared by the viewer, render, affected-tests and populate commands, so the same argument always selects the same repository and its store (the place its notes are kept).

Consumes:
- The list of repositories repo-map has recorded, with their last checkouts

Provides:
- The store name and, on demand, the checkout directory
- An error naming every known repository when the argument matches nothing

Invariants:
- A known name wins over a directory of the same name; `./<dir>` selects the directory

Facts:
- Giving a directory records its repository in the store as a side effect; it is an error when the store has no record afterwards, while a failed update of an older record goes unnoticed
- A known name selects the recorded checkout, not the worktree the caller stands in: pass a path to address a worktree
- A known repository whose checkout is gone fails, naming its last path

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/cli/populate.ts`](populate.ts.md)
- [`packages/memory-store/ts/repo_map/cli/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/cli/visualize.ts`](visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveRepositoryArgument`](#interface-resolveRepositoryArgument) | function | ×4 | ×4 | The repository `repositoryArgument` names: a known name first, then the repository of an existing directory. | `packages/memory-store/ts/repo_map/cli/repository.ts:28-40` |
| [`SelectedRepository`](#interface-SelectedRepository) | interface | ×0 | ×0 | The repository an argument selects: its store and its checkout's top level. | `packages/memory-store/ts/repo_map/cli/repository.ts:17-21` |

<a id="interface-resolveRepositoryArgument"></a>

**`resolveRepositoryArgument`** · `packages/memory-store/ts/repo_map/cli/repository.ts:28-40` · function · ×4 files · ×4 uses

```ts
export async function resolveRepositoryArgument(repositoryArgument: string): Promise<SelectedRepository>
```

The repository `repositoryArgument` names: a known name first, then the repository of an existing directory.

<a id="interface-SelectedRepository"></a>

**`SelectedRepository`** · `packages/memory-store/ts/repo_map/cli/repository.ts:17-21` · interface · ×0 files · ×0 uses

```ts
export interface SelectedRepository
```

The repository an argument selects: its store and its checkout's top level.
