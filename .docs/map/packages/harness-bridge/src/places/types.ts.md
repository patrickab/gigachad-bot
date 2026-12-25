# `packages/harness-bridge/src/places/types.ts`

Public types of layered agent settings: a thread's deviations, the resolved result, its origins and errors.

A place is one source of an agent thread's settings: global, role, project or the thread itself. These are the shapes a consumer of the package passes in and gets back when it resolves them.

Consumes:
- The engine contract's agent definition, harness, model and tool types

Provides:
- The public contract of place resolution, exported whole from the package entry
- The error for a missing, invalid or unreadable place, listing the problems found

Invariants:
- Paths in a thread's deviations are absolute, except context files written `workspace:<path>`
- The resolved definition holds no tool server entries: the caller issues grants and appends their MCP servers after the definition's own

Facts:
- The config version is opaque: compare it only for equality
- A provenance entry with `hiddenBy` describes an item that is not in the definition
- `worktree` only tells the caller to start the thread in a workspace of its own; nothing in place resolution creates one

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](merge.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](piExtras.ts.md)
- [`packages/harness-bridge/src/places/projectFile.ts`](projectFile.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceError`](#interface-PlaceError) | class | ×4 | ×6 | A place file or role file a place needs that is missing, invalid or unreadable; `issues` lists every problem, each… | `packages/harness-bridge/src/places/types.ts:93-102` |
| [`PlaceHide`](#interface-PlaceHide) | type | ×4 | ×8 | `contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:&lt;path>`. | `packages/harness-bridge/src/places/types.ts:14-21` |
| [`ResolvedPlace`](#interface-ResolvedPlace) | type | ×4 | ×5 |  | `packages/harness-bridge/src/places/types.ts:66-81` |
| [`PlaceSource`](#interface-PlaceSource) | type | ×3 | ×8 |  | `packages/harness-bridge/src/places/types.ts:6-11` |
| [`ProvenanceEntry`](#interface-ProvenanceEntry) | type | ×2 | ×8 |  | `packages/harness-bridge/src/places/types.ts:45-64` |
| [`ResolveOptions`](#interface-ResolveOptions) | type | ×2 | ×3 |  | `packages/harness-bridge/src/places/types.ts:83-88` |
| [`ThreadDeviations`](#interface-ThreadDeviations) | type | ×2 | ×5 | A thread's own deviations; paths absolute, same merge rules as a file layer. | `packages/harness-bridge/src/places/types.ts:24-40` |
| [`ConfigVersion`](#interface-ConfigVersion) | type | ×1 | ×2 | Opaque; compare with === only. Deterministic hash of the committed layers. | `packages/harness-bridge/src/places/types.ts:43` |
| [`PlaceErrorCode`](#interface-PlaceErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/places/types.ts:90` |
| [`PlaceName`](#interface-PlaceName) | type | ×0 | ×0 |  | `packages/harness-bridge/src/places/types.ts:5` |

<a id="interface-PlaceError"></a>

**`PlaceError`** · `packages/harness-bridge/src/places/types.ts:93-102` · class · ×4 files · ×6 uses

```ts
export class PlaceError extends Error
```

A place file or role file a place needs that is missing, invalid or unreadable; `issues` lists every problem, each naming its field.

<a id="interface-PlaceHide"></a>

**`PlaceHide`** · `packages/harness-bridge/src/places/types.ts:14-21` · type · ×4 files · ×8 uses

```ts
export type PlaceHide
```

`contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:<path>`.

<a id="interface-ResolvedPlace"></a>

**`ResolvedPlace`** · `packages/harness-bridge/src/places/types.ts:66-81` · type · ×4 files · ×5 uses

```ts
export type ResolvedPlace
```

<a id="interface-PlaceSource"></a>

**`PlaceSource`** · `packages/harness-bridge/src/places/types.ts:6-11` · type · ×3 files · ×8 uses

```ts
export type PlaceSource
```

<a id="interface-ProvenanceEntry"></a>

**`ProvenanceEntry`** · `packages/harness-bridge/src/places/types.ts:45-64` · type · ×2 files · ×8 uses

```ts
export type ProvenanceEntry
```

<a id="interface-ResolveOptions"></a>

**`ResolveOptions`** · `packages/harness-bridge/src/places/types.ts:83-88` · type · ×2 files · ×3 uses

```ts
export type ResolveOptions
```

<a id="interface-ThreadDeviations"></a>

**`ThreadDeviations`** · `packages/harness-bridge/src/places/types.ts:24-40` · type · ×2 files · ×5 uses

```ts
export type ThreadDeviations
```

A thread's own deviations; paths absolute, same merge rules as a file layer.

<a id="interface-ConfigVersion"></a>

**`ConfigVersion`** · `packages/harness-bridge/src/places/types.ts:43` · type · ×1 files · ×2 uses

```ts
export type ConfigVersion
```

Opaque; compare with === only. Deterministic hash of the committed layers.

<a id="interface-PlaceErrorCode"></a>

**`PlaceErrorCode`** · `packages/harness-bridge/src/places/types.ts:90` · type · ×0 files · ×0 uses

```ts
export type PlaceErrorCode
```

<a id="interface-PlaceName"></a>

**`PlaceName`** · `packages/harness-bridge/src/places/types.ts:5` · type · ×0 files · ×0 uses

```ts
export type PlaceName
```
