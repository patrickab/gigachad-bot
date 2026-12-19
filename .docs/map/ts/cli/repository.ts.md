# `ts/cli/repository.ts`

Resolves a command's repository argument (a known name or a directory) to its store and checkout.

Shared by the viewer, render and affected-tests commands so all select repositories by one rule.

Consumes:
- listRepositories and resolveStore (ts/index.ts)
- repositoryRoot (ts/git.ts)
- findAvailableRepository (ts/visualize/graph.ts)

Provides:
- resolveRepositoryArgument(arg) -> {store, findRepositoryDir}
- SelectedRepository type

Invariants:
- A known name wins over a directory of the same name; `./<dir>` names the directory
- A known repository that is not available fails naming its last path
- An unknown argument fails listing every known name
- A directory is recorded through resolveStore and must then appear in the listing

Facts:
- Imports ts/visualize/graph.ts only for the availability rule, loading no other viewer code

## Directory

- [`ts/cli/`](../cli.md)

## Imports

- [`ts/git.ts`](../git.ts.md)
- [`ts/index.ts`](../index.ts.md)
- [`ts/visualize/graph.ts`](../visualize/graph.ts.md)

## Imported by

- [`ts/cli/affected-tests.ts`](affected-tests.ts.md)
- [`ts/cli/render.ts`](render.ts.md)
- [`ts/cli/visualize.ts`](visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveRepositoryArgument`](#interface-resolveRepositoryArgument) | function | ×3 | ×3 | The repository `repositoryArgument` names: a known name first, then the repository of an existing directory. | `ts/cli/repository.ts:27-39` |
| [`SelectedRepository`](#interface-SelectedRepository) | interface | ×0 | ×0 | The repository an argument selects: its store and its checkout's top level. | `ts/cli/repository.ts:16-20` |

<a id="interface-resolveRepositoryArgument"></a>

**`resolveRepositoryArgument`** · `ts/cli/repository.ts:27-39` · function · ×3 files · ×3 uses

```ts
export async function resolveRepositoryArgument(repositoryArgument: string): Promise<SelectedRepository>
```

The repository `repositoryArgument` names: a known name first, then the repository of an existing directory.

<a id="interface-SelectedRepository"></a>

**`SelectedRepository`** · `ts/cli/repository.ts:16-20` · interface · ×0 files · ×0 uses

```ts
export interface SelectedRepository
```

The repository an argument selects: its store and its checkout's top level.
