# `src/places/types.ts`

Public types and `PlaceError` of contract `places`: place layers, thread deviations, the resolved place with its…

## Directory

- [`src/places/`](../places.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)
- [`src/places/layer.ts`](layer.ts.md)
- [`src/places/layerFile.ts`](layerFile.ts.md)
- [`src/places/merge.ts`](merge.ts.md)
- [`src/places/projectFile.ts`](projectFile.ts.md)
- [`src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`src/roles/role.ts`](../roles/role.ts.md)
- [`src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceError`](#interface-PlaceError) | class | ×4 | ×6 | A place file or role file a place needs that is missing, invalid or unreadable; `issues` lists every problem, each… | `src/places/types.ts:93-102` |
| [`PlaceHide`](#interface-PlaceHide) | type | ×4 | ×8 | `contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:&lt;path>`. | `src/places/types.ts:14-21` |
| [`PlaceSource`](#interface-PlaceSource) | type | ×3 | ×8 |  | `src/places/types.ts:6-11` |
| [`ResolvedPlace`](#interface-ResolvedPlace) | type | ×3 | ×4 |  | `src/places/types.ts:66-81` |
| [`ResolveOptions`](#interface-ResolveOptions) | type | ×2 | ×3 |  | `src/places/types.ts:83-88` |
| [`ThreadDeviations`](#interface-ThreadDeviations) | type | ×2 | ×5 | A thread's own deviations; paths absolute, same merge rules as a file layer. | `src/places/types.ts:24-40` |
| [`ConfigVersion`](#interface-ConfigVersion) | type | ×1 | ×2 | Opaque; compare with === only. Deterministic hash of the committed layers. | `src/places/types.ts:43` |
| [`ProvenanceEntry`](#interface-ProvenanceEntry) | type | ×1 | ×7 |  | `src/places/types.ts:45-64` |
| [`PlaceErrorCode`](#interface-PlaceErrorCode) | type | ×0 | ×0 |  | `src/places/types.ts:90` |
| [`PlaceName`](#interface-PlaceName) | type | ×0 | ×0 |  | `src/places/types.ts:5` |

<a id="interface-PlaceError"></a>

**`PlaceError`** · `src/places/types.ts:93-102` · class · ×4 files · ×6 uses

```ts
export class PlaceError extends Error
```

A place file or role file a place needs that is missing, invalid or unreadable; `issues` lists every problem, each naming its field.

<a id="interface-PlaceHide"></a>

**`PlaceHide`** · `src/places/types.ts:14-21` · type · ×4 files · ×8 uses

```ts
export type PlaceHide
```

`contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:<path>`.

<a id="interface-PlaceSource"></a>

**`PlaceSource`** · `src/places/types.ts:6-11` · type · ×3 files · ×8 uses

```ts
export type PlaceSource
```

<a id="interface-ResolvedPlace"></a>

**`ResolvedPlace`** · `src/places/types.ts:66-81` · type · ×3 files · ×4 uses

```ts
export type ResolvedPlace
```

<a id="interface-ResolveOptions"></a>

**`ResolveOptions`** · `src/places/types.ts:83-88` · type · ×2 files · ×3 uses

```ts
export type ResolveOptions
```

<a id="interface-ThreadDeviations"></a>

**`ThreadDeviations`** · `src/places/types.ts:24-40` · type · ×2 files · ×5 uses

```ts
export type ThreadDeviations
```

A thread's own deviations; paths absolute, same merge rules as a file layer.

<a id="interface-ConfigVersion"></a>

**`ConfigVersion`** · `src/places/types.ts:43` · type · ×1 files · ×2 uses

```ts
export type ConfigVersion
```

Opaque; compare with === only. Deterministic hash of the committed layers.

<a id="interface-ProvenanceEntry"></a>

**`ProvenanceEntry`** · `src/places/types.ts:45-64` · type · ×1 files · ×7 uses

```ts
export type ProvenanceEntry
```

<a id="interface-PlaceErrorCode"></a>

**`PlaceErrorCode`** · `src/places/types.ts:90` · type · ×0 files · ×0 uses

```ts
export type PlaceErrorCode
```

<a id="interface-PlaceName"></a>

**`PlaceName`** · `src/places/types.ts:5` · type · ×0 files · ×0 uses

```ts
export type PlaceName
```
