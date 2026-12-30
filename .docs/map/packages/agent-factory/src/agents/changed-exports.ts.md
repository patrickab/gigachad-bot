# `packages/agent-factory/src/agents/changed-exports.ts`

Adds to a reviewer's map which files and tests outside its diff use the exports the diff changed or removed, as they…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](map-use.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withChangedExports`](#interface-withChangedExports) | function | ×2 | ×2 | `map` with the usages of the exports `diff` changes added after its views; `dir` is a checkout of the diff's new side. | `packages/agent-factory/src/agents/changed-exports.ts:22-28` |

<a id="interface-withChangedExports"></a>

**`withChangedExports`** · `packages/agent-factory/src/agents/changed-exports.ts:22-28` · function · ×2 files · ×2 uses

```ts
export async function withChangedExports(map: MapContext, dir: string, diff: Pick<TaskDiff, "base" | "paths">): Promise<MapContext>
```

`map` with the usages of the exports `diff` changes added after its views; `dir` is a checkout of the diff's new side.
