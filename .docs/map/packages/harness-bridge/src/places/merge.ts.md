# `packages/harness-bridge/src/places/merge.ts`

Merges place layers (global, role, project, thread) into one agent definition with provenance.

The one place where layers become a definition; also flattens a role's include chain and builds a role's own layer.

Consumes:
- PlaceLayer shapes from places/layer.ts and types.ts
- Role from roles/role.ts

Provides:
- resolveLayers, flattenLayers, roleLayer, emptyLayer
- roleAgentDefinition (re-exported by the main entry)

Invariants:
- Layers are given lowest precedence first

Facts:
- roleAgentDefinition has no caller in src, pi-host, gigachad-bot or agent-factory; only test/places/merge.test.ts and test/consumer/places.consumer.ts use it

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](../roles/loadRole.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`emptyLayer`](#interface-emptyLayer) | function | ×2 | ×2 | A layer that sets nothing, hides nothing and lists nothing. | `packages/harness-bridge/src/places/merge.ts:168-180` |
| [`resolveLayers`](#interface-resolveLayers) | function | ×2 | ×3 | Merge layers given in precedence order (lowest first) and build the definition for the resolved harness. Layers of… | `packages/harness-bridge/src/places/merge.ts:52-98` |
| [`roleLayer`](#interface-roleLayer) | function | ×2 | ×2 | A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`). | `packages/harness-bridge/src/places/merge.ts:138-158` |
| [`flattenLayers`](#interface-flattenLayers) | function | ×1 | ×1 | Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of… | `packages/harness-bridge/src/places/merge.ts:101-135` |
| [`roleAgentDefinition`](#interface-roleAgentDefinition) | function | ×1 | ×0 | The definition `runRole` builds from a loaded role (no grants), for callers that hold a `Role`. | `packages/harness-bridge/src/places/merge.ts:161-165` |

<a id="interface-emptyLayer"></a>

**`emptyLayer`** · `packages/harness-bridge/src/places/merge.ts:168-180` · function · ×2 files · ×2 uses

```ts
export function emptyLayer(source: PlaceSource): PlaceLayer
```

A layer that sets nothing, hides nothing and lists nothing.

<a id="interface-resolveLayers"></a>

**`resolveLayers`** · `packages/harness-bridge/src/places/merge.ts:52-98` · function · ×2 files · ×3 uses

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

**`roleLayer`** · `packages/harness-bridge/src/places/merge.ts:138-158` · function · ×2 files · ×2 uses

```ts
export function roleLayer(role: Role): PlaceLayer
```

A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`).

<a id="interface-flattenLayers"></a>

**`flattenLayers`** · `packages/harness-bridge/src/places/merge.ts:101-135` · function · ×1 files · ×1 uses

```ts
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer
```

Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of lower places. No workspace is known: `workspace` context files compare by their relative path.

<a id="interface-roleAgentDefinition"></a>

**`roleAgentDefinition`** · `packages/harness-bridge/src/places/merge.ts:161-165` · function · ×1 files · ×0 uses

```ts
export async function roleAgentDefinition(role: Role, harness: HarnessId, workspace: string): Promise<AgentDefinition>
```

The definition `runRole` builds from a loaded role (no grants), for callers that hold a `Role`.
