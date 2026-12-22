# `src/places/merge.ts`

The one place where place layers become a definition (contract `places`, "Merge rules" and "Provenance"; shapes of…

## Directory

- [`src/places/`](../places.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/places/layer.ts`](layer.ts.md)
- [`src/places/types.ts`](types.ts.md)
- [`src/roles/role.ts`](../roles/role.ts.md)

## Imported by

- [`src/index.ts`](../index.ts.md)
- [`src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`src/roles/loadRole.ts`](../roles/loadRole.ts.md)
- [`src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`emptyLayer`](#interface-emptyLayer) | function | ×2 | ×2 | A layer that sets nothing, hides nothing and lists nothing. | `src/places/merge.ts:168-180` |
| [`resolveLayers`](#interface-resolveLayers) | function | ×2 | ×3 | Merge layers given in precedence order (lowest first) and build the definition for the resolved harness. Layers of… | `src/places/merge.ts:52-98` |
| [`roleLayer`](#interface-roleLayer) | function | ×2 | ×2 | A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`). | `src/places/merge.ts:138-158` |
| [`flattenLayers`](#interface-flattenLayers) | function | ×1 | ×1 | Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of… | `src/places/merge.ts:101-135` |
| [`roleAgentDefinition`](#interface-roleAgentDefinition) | function | ×1 | ×0 | The definition `runRole` builds from a loaded role (no grants), for callers that hold a `Role`. | `src/places/merge.ts:161-165` |

<a id="interface-emptyLayer"></a>

**`emptyLayer`** · `src/places/merge.ts:168-180` · function · ×2 files · ×2 uses

```ts
export function emptyLayer(source: PlaceSource): PlaceLayer
```

A layer that sets nothing, hides nothing and lists nothing.

<a id="interface-resolveLayers"></a>

**`resolveLayers`** · `src/places/merge.ts:52-98` · function · ×2 files · ×3 uses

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

**`roleLayer`** · `src/places/merge.ts:138-158` · function · ×2 files · ×2 uses

```ts
export function roleLayer(role: Role): PlaceLayer
```

A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`).

<a id="interface-flattenLayers"></a>

**`flattenLayers`** · `src/places/merge.ts:101-135` · function · ×1 files · ×1 uses

```ts
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer
```

Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of lower places. No workspace is known: `workspace` context files compare by their relative path.

<a id="interface-roleAgentDefinition"></a>

**`roleAgentDefinition`** · `src/places/merge.ts:161-165` · function · ×1 files · ×0 uses

```ts
export async function roleAgentDefinition(role: Role, harness: HarnessId, workspace: string): Promise<AgentDefinition>
```

The definition `runRole` builds from a loaded role (no grants), for callers that hold a `Role`.
