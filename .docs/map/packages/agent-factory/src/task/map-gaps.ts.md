# `packages/agent-factory/src/task/map-gaps.ts`

The map gaps of a change (contract map-turn-check): changed code files without a header comment, and overviews the…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)

## Imported by

- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MapGaps`](#interface-MapGaps) | type | ×2 | ×3 |  | `packages/agent-factory/src/task/map-gaps.ts:19` |
| [`NO_MAP_GAPS`](#interface-NO_MAP_GAPS) | constant | ×1 | ×3 |  | `packages/agent-factory/src/task/map-gaps.ts:20` |
| [`confirmCarriedNotes`](#interface-confirmCarriedNotes) | function | ×1 | ×1 | Store under its new path the note each of `paths` carries from a moved file, checked against the working tree; the… | `packages/agent-factory/src/task/map-gaps.ts:51-58` |
| [`mapGaps`](#interface-mapGaps) | function | ×1 | ×1 | The gaps the change of `paths` leaves in the map of `repositoryDir` at `options.commit`. | `packages/agent-factory/src/task/map-gaps.ts:61-73` |
| [`staleNotes`](#interface-staleNotes) | function | ×1 | ×1 | The paths among `paths` whose note is stale, sorted; `options.commit` absent: the working tree. Paths that are no file… | `packages/agent-factory/src/task/map-gaps.ts:42-48` |
| [`StaleOverview`](#interface-StaleOverview) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/map-gaps.ts:18` |

<a id="interface-MapGaps"></a>

**`MapGaps`** · `packages/agent-factory/src/task/map-gaps.ts:19` · type · ×2 files · ×3 uses

```ts
export type MapGaps
```

<a id="interface-NO_MAP_GAPS"></a>

**`NO_MAP_GAPS`** · `packages/agent-factory/src/task/map-gaps.ts:20` · constant · ×1 files · ×3 uses

```ts
export const NO_MAP_GAPS: MapGaps
```

<a id="interface-confirmCarriedNotes"></a>

**`confirmCarriedNotes`** · `packages/agent-factory/src/task/map-gaps.ts:51-58` · function · ×1 files · ×1 uses

```ts
export async function confirmCarriedNotes(repositoryDir: string, paths: readonly string[], options: StoreOptions & { author: Author }): Promise<string[]>
```

Store under its new path the note each of `paths` carries from a moved file, checked against the working tree; the confirmed paths.

<a id="interface-mapGaps"></a>

**`mapGaps`** · `packages/agent-factory/src/task/map-gaps.ts:61-73` · function · ×1 files · ×1 uses

```ts
export async function mapGaps(repositoryDir: string, paths: string[], options: StoreOptions & { commit: string }): Promise<MapGaps>
```

The gaps the change of `paths` leaves in the map of `repositoryDir` at `options.commit`.

<a id="interface-staleNotes"></a>

**`staleNotes`** · `packages/agent-factory/src/task/map-gaps.ts:42-48` · function · ×1 files · ×1 uses

```ts
export async function staleNotes(repositoryDir: string, paths: readonly string[], options: StoreOptions & { commit?: string }): Promise<string[]>
```

The paths among `paths` whose note is stale, sorted; `options.commit` absent: the working tree.
Paths that are no file of the module tree (test files, excluded, deleted) are left out by `noteStates`.

<a id="interface-StaleOverview"></a>

**`StaleOverview`** · `packages/agent-factory/src/task/map-gaps.ts:18` · type · ×0 files · ×0 uses

```ts
export type StaleOverview
```
