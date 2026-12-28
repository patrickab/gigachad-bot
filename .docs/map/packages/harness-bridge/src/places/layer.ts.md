# `packages/harness-bridge/src/places/layer.ts`

Defines the common in-memory shape every source of agent settings is read into before the sources are merged.

A place is one source of an agent thread's settings: the user's global file, a role file, a project file, the agent the thread is or the thread's own deviations. All of them are parsed into this one shape, so the merge step treats them alike, except that it groups adjacent role layers when it orders context files.

Consumes:
- The engine contract's harness, model, tool and MCP server types

Provides:
- The hand-over format between reading place files and merging them; the role runner builds one too, but it is not part of the package entry

Invariants:
- Paths in a layer are already resolved, except those inside harness extras, which stay as written: role and skill paths absolute, workspace context files relative to the workspace
- An absent scalar means "not set", so a lower layer's value shows through; an empty prompt body is absent, not an empty string
- Hidden context files are absolute paths or `workspace:<relative path>`

Facts:
- Defaults (harness, model, thinking) lie flat on the layer, while place and role files nest them under `defaults`
- `worktree` is a top-level setting, not one of the defaults
- Only an agent or a thread's deviations can limit the tools of an MCP server by its name here; no place or role file sets that field

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](merge.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](../roles/loadRole.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceLayer`](#interface-PlaceLayer) | type | ×5 | ×38 |  | `packages/harness-bridge/src/places/layer.ts:8-30` |
| [`ContextFileRef`](#interface-ContextFileRef) | type | ×3 | ×11 | `path`: absolute for `role`, relative to the workspace for `workspace`. | `packages/harness-bridge/src/places/layer.ts:6` |

<a id="interface-PlaceLayer"></a>

**`PlaceLayer`** · `packages/harness-bridge/src/places/layer.ts:8-30` · type · ×5 files · ×38 uses

```ts
export type PlaceLayer
```

<a id="interface-ContextFileRef"></a>

**`ContextFileRef`** · `packages/harness-bridge/src/places/layer.ts:6` · type · ×3 files · ×11 uses

```ts
export type ContextFileRef
```

`path`: absolute for `role`, relative to the workspace for `workspace`.
