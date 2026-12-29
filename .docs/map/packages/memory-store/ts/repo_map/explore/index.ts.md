# `packages/memory-store/ts/repo_map/explore/index.ts`

Lists the code-exploring passes of `repo-map populate` in the order they run.

Consumes:
- The workflow, decoupling and explain passes

Provides:
- The one list a new exploring pass is added to, read by the populate run and its command

Invariants:
- The explain pass comes last, so that it sees what every finder of the run found

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLORING_PASSES`](#interface-EXPLORING_PASSES) | constant | ×2 | ×2 | The explainers come last, so that they see what every finder of the run found | `packages/memory-store/ts/repo_map/explore/index.ts:8` |

<a id="interface-EXPLORING_PASSES"></a>

**`EXPLORING_PASSES`** · `packages/memory-store/ts/repo_map/explore/index.ts:8` · constant · ×2 files · ×2 uses

```ts
export const EXPLORING_PASSES: readonly ExploringPass[]
```

The explainers come last, so that they see what every finder of the run found
