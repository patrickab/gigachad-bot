# `packages/harness-bridge/src/places/layer.ts`

Defines the common in-memory shape every source of agent settings is read into before the sources are merged.

A place is one source of an agent thread's settings: the user's global file, a role file, a project file or the thread's own deviations. All of them are parsed into this one shape, so the merge step never has to know which kind of file a value came from.

Consumes:
- The engine contract's harness, model, tool and MCP server types

Provides:
- The hand-over format between reading place files and merging them; internal to the places directory, not part of the package entry

Invariants:
- Every path in a layer is already resolved: role and skill paths absolute, workspace context files relative to the workspace
- An absent scalar means "not set", so a lower layer's value shows through; an empty prompt body is absent, not an empty string
- Hidden context files are absolute paths or `workspace:<relative path>`

Facts:
- Defaults (harness, model, thinking) lie flat on the layer, while place and role files nest them under `defaults`
- `worktree` is a top-level setting, not one of the defaults

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](merge.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceLayer`](#interface-PlaceLayer) | type | ×4 | ×35 |  | `packages/harness-bridge/src/places/layer.ts:10-33` |
| [`ContextFileRef`](#interface-ContextFileRef) | type | ×3 | ×11 | The element type of `Role["contextFiles"]`. | `packages/harness-bridge/src/places/layer.ts:8` |

<a id="interface-PlaceLayer"></a>

**`PlaceLayer`** · `packages/harness-bridge/src/places/layer.ts:10-33` · type · ×4 files · ×35 uses

```ts
export type PlaceLayer
```

<a id="interface-ContextFileRef"></a>

**`ContextFileRef`** · `packages/harness-bridge/src/places/layer.ts:8` · type · ×3 files · ×11 uses

```ts
export type ContextFileRef
```

The element type of `Role["contextFiles"]`.
