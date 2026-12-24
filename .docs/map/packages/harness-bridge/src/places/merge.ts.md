# `packages/harness-bridge/src/places/merge.ts`

Merges the layered agent settings into one agent definition and records which layer set each value.

Settings for an agent thread come from several layers: global, role, project and the thread itself. Running a role and resolving a thread's place both merge their layers here, so they follow the same rules; which layer's role pick wins is decided while resolving the place, and a loaded role's defaults and handoff while reading its chain. It also flattens a role and the base roles it includes into a single layer.

Consumes:
- Parsed layers with resolved paths, ordered lowest precedence first
- The workspace on disk, only to check whether `workspace:` context files exist

Provides:
- The agent definition for one harness, plus the origin of the values the layers set, except harness extras that are no mapping, and of every hidden item
- A role chain flattened to one layer whose hides still apply to the places below it

Invariants:
- Scalars: the highest layer that sets one wins; lists add up by item identity
- A repeated list item keeps its first position and takes the highest layer's value
- A layer's `hide` removes only items of lower layers; a layer above the hiding one can add the item again
- `worktree` is false when no layer sets it
- A merge without a harness or a model is refused

Facts:
- Context files follow place order, not layer order: adjacent role layers count as one place, their general lists before their harness-specific ones
- A `workspace:` context file missing from the workspace is dropped silently
- Harness extras merge per key only when every layer's block is a mapping; otherwise the highest block wins whole and has no provenance
- Flattening knows no workspace, so workspace files compare by relative path there and by absolute path in the full merge

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/expandHome.ts`](expandHome.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](../roles/loadRole.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`emptyLayer`](#interface-emptyLayer) | function | ×2 | ×2 | A layer that sets nothing, hides nothing and lists nothing. | `packages/harness-bridge/src/places/merge.ts:162-174` |
| [`resolveLayers`](#interface-resolveLayers) | function | ×2 | ×3 | Merge layers given in precedence order (lowest first) and build the definition for the resolved harness. Layers of… | `packages/harness-bridge/src/places/merge.ts:53-99` |
| [`roleLayer`](#interface-roleLayer) | function | ×2 | ×2 | A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`). | `packages/harness-bridge/src/places/merge.ts:139-159` |
| [`flattenLayers`](#interface-flattenLayers) | function | ×1 | ×1 | Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of… | `packages/harness-bridge/src/places/merge.ts:102-136` |

<a id="interface-emptyLayer"></a>

**`emptyLayer`** · `packages/harness-bridge/src/places/merge.ts:162-174` · function · ×2 files · ×2 uses

```ts
export function emptyLayer(source: PlaceSource): PlaceLayer
```

A layer that sets nothing, hides nothing and lists nothing.

<a id="interface-resolveLayers"></a>

**`resolveLayers`** · `packages/harness-bridge/src/places/merge.ts:53-99` · function · ×2 files · ×3 uses

```ts
export async function resolveLayers(
  layers: PlaceLayer[],
  workspace: string,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

Merge layers given in precedence order (lowest first) and build the definition for the resolved harness.
Layers of `source.place === "role"` standing next to each other are one place for the context file order.
Throws `PlaceError` `invalid` (path: `workspace`) when no layer sets harness or model.

<a id="interface-roleLayer"></a>

**`roleLayer`** · `packages/harness-bridge/src/places/merge.ts:139-159` · function · ×2 files · ×2 uses

```ts
export function roleLayer(role: Role): PlaceLayer
```

A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`).

<a id="interface-flattenLayers"></a>

**`flattenLayers`** · `packages/harness-bridge/src/places/merge.ts:102-136` · function · ×1 files · ×1 uses

```ts
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer
```

Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of lower places. No workspace is known: `workspace` context files compare by their relative path.
