# `packages/memory-store/ts/repo_map/cli/repository.ts`

The repository argument of the commands `repo-map [<name>|<path>]` and `repo-map render <name or path>`.

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/cli/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/cli/visualize.ts`](visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveRepositoryArgument`](#interface-resolveRepositoryArgument) | function | ×3 | ×3 | The repository `repositoryArgument` names: a known name first, then the repository of an existing directory. | `packages/memory-store/ts/repo_map/cli/repository.ts:27-39` |
| [`SelectedRepository`](#interface-SelectedRepository) | interface | ×0 | ×0 | The repository an argument selects: its store and its checkout's top level. | `packages/memory-store/ts/repo_map/cli/repository.ts:16-20` |

<a id="interface-resolveRepositoryArgument"></a>

**`resolveRepositoryArgument`** · `packages/memory-store/ts/repo_map/cli/repository.ts:27-39` · function · ×3 files · ×3 uses

```ts
export async function resolveRepositoryArgument(repositoryArgument: string): Promise<SelectedRepository>
```

The repository `repositoryArgument` names: a known name first, then the repository of an existing directory.

<a id="interface-SelectedRepository"></a>

**`SelectedRepository`** · `packages/memory-store/ts/repo_map/cli/repository.ts:16-20` · interface · ×0 files · ×0 uses

```ts
export interface SelectedRepository
```

The repository an argument selects: its store and its checkout's top level.
