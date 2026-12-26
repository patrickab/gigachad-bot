# `packages/harness-bridge/src/places/merge.ts`

Merges the layered agent settings into one agent definition and records which layer set each value.

Settings for an agent thread come from several layers: global, role, project, the agent and the thread itself. Running a role and resolving a thread's place both merge their layers here, so they follow the same rules; which layer's role pick wins is decided while resolving the place, and a loaded role's defaults and handoff while reading its chain. It also flattens a role and the base roles it includes into a single layer, and does the same for the several layers an agent brings.

Consumes:
- Parsed layers with resolved paths, ordered lowest precedence first
- The workspace on disk, only to check whether `workspace:` context files exist
- The connectors' rule for which names are the same, to match tool limits to MCP servers

Provides:
- The agent definition for one harness, plus the origin of the values the layers set, except harness extras that are no mapping, and of every hidden item
- A role chain, or an agent's layers, flattened to one layer whose hides still apply to the places below it

Invariants:
- Scalars: the highest layer that sets one wins; lists add up by item identity
- A repeated list item keeps its first position and takes the highest layer's value
- A layer's `hide` removes only items of lower layers; a layer above the hiding one can add the item again
- `worktree` is false when no layer sets it
- A merge without a harness or a model is refused
- `"*"` in a hide list removes every item inherited there, for `serverTools` those of one server, and records each as if named; what the hiding layer lists itself stays
- A tool limit for an MCP server replaces the server's own `tools`, whichever layer brought the server; of several layers naming a server with the same spelling the highest wins
- A tool limit matches a server name with `-` and `_` counting as the same

Facts:
- Context files follow place order, not layer order: adjacent role layers count as one place, their general lists before their harness-specific ones
- A `workspace:` context file missing from the workspace is dropped silently
- Harness extras merge per key only when every layer's block is a mapping; otherwise the highest block wins whole and has no provenance
- Flattening knows no workspace, so workspace files compare by relative path there and by absolute path in the full merge
- In the hide lists of harness extras `"*"` is an ordinary item
- A tool limit for a server no layer brought is dropped here without a word; place resolution reports an agent's
- An item one layer of a flattened group brings and a higher one of the same group hides leaves no provenance entry
- Two MCP servers whose names differ only in `-` and `_` stay two servers in the merge but share a tool limit
- Limits under both spellings are kept apart by name; the spelling first named later in layer order applies

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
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
| [`emptyLayer`](#interface-emptyLayer) | function | ×2 | ×4 | A layer that sets nothing, hides nothing and lists nothing. | `packages/harness-bridge/src/places/merge.ts:177-189` |
| [`flattenLayers`](#interface-flattenLayers) | function | ×2 | ×2 | Merge the layers of one place (a role's chain, base first, or an agent's) into one with the last layer's `source`:… | `packages/harness-bridge/src/places/merge.ts:116-151` |
| [`resolveLayers`](#interface-resolveLayers) | function | ×2 | ×3 | Merge layers given in precedence order (lowest first) and build the definition for the resolved harness. Layers of… | `packages/harness-bridge/src/places/merge.ts:67-113` |
| [`roleLayer`](#interface-roleLayer) | function | ×2 | ×2 | A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`). | `packages/harness-bridge/src/places/merge.ts:154-174` |

<a id="interface-emptyLayer"></a>

**`emptyLayer`** · `packages/harness-bridge/src/places/merge.ts:177-189` · function · ×2 files · ×4 uses

```ts
export function emptyLayer(source: PlaceSource): PlaceLayer
```

A layer that sets nothing, hides nothing and lists nothing.

<a id="interface-flattenLayers"></a>

**`flattenLayers`** · `packages/harness-bridge/src/places/merge.ts:116-151` · function · ×2 files · ×2 uses

```ts
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer
```

Merge the layers of one place (a role's chain, base first, or an agent's) into one with the last layer's `source`: `hide` is what they hide of lower places. No workspace is known: `workspace` context files compare by their relative path.

<a id="interface-resolveLayers"></a>

**`resolveLayers`** · `packages/harness-bridge/src/places/merge.ts:67-113` · function · ×2 files · ×3 uses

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

**`roleLayer`** · `packages/harness-bridge/src/places/merge.ts:154-174` · function · ×2 files · ×2 uses

```ts
export function roleLayer(role: Role): PlaceLayer
```

A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`).
