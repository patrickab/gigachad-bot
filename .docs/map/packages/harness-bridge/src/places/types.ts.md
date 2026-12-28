# `packages/harness-bridge/src/places/types.ts`

Public types of layered agent settings: a thread's deviations, the resolved result, its origins and errors.

A place is one source of an agent thread's settings: global, role, project, agent or the thread itself. These are the shapes a consumer of the package passes in and gets back when it resolves them.

Consumes:
- The engine contract's agent definition, harness, model and tool types
- The agent reference, registry and issue types of `agents/types.ts`

Provides:
- The public contract of place resolution, exported whole from the package entry
- The error for a missing, invalid or unreadable place, listing the problems found

Invariants:
- Paths in a thread's deviations are absolute, except context files written `workspace:<path>`
- The resolved definition holds no tool server entries: the caller issues grants and appends their MCP servers after the definition's own

Facts:
- `ResolvedPlace.agentName` and `issues` are set only when an agent was given
- The config version is opaque: compare it only for equality
- A provenance entry with `hiddenBy` describes an item that is not in the definition
- `worktree` only tells the caller to start the thread in a workspace of its own; nothing in place resolution creates one
- A role run takes no agent: the type of its places refuses the option

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/agentRole.ts`](../agents/agentRole.ts.md)
- [`packages/harness-bridge/src/agents/layerKinds.ts`](../agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](../agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/agents/registry.ts`](../agents/registry.ts.md)
- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](../library/library.ts.md)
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
| [`PlaceError`](#interface-PlaceError) | class | ×9 | ×19 | A place file, role file or agent that is missing, invalid or unreadable; `issues` lists every problem, each naming its… | `packages/harness-bridge/src/places/types.ts:115-124` |
| [`PlaceSource`](#interface-PlaceSource) | type | ×5 | ×13 |  | `packages/harness-bridge/src/places/types.ts:8-15` |
| [`PlaceHide`](#interface-PlaceHide) | type | ×4 | ×9 | Items of lower layers to leave out; what the hiding layer lists itself stays. | `packages/harness-bridge/src/places/types.ts:24-31` |
| [`ResolvedPlace`](#interface-ResolvedPlace) | type | ×4 | ×7 |  | `packages/harness-bridge/src/places/types.ts:82-101` |
| [`ThreadDeviations`](#interface-ThreadDeviations) | type | ×4 | ×8 | What one thread sets itself, above every file. Paths are absolute. | `packages/harness-bridge/src/places/types.ts:34-52` |
| [`ResolveOptions`](#interface-ResolveOptions) | type | ×2 | ×4 |  | `packages/harness-bridge/src/places/types.ts:103-110` |
| [`ConfigVersion`](#interface-ConfigVersion) | type | ×1 | ×2 | Opaque; compare with === only. Changes when a layer is added, dropped or edited, but not when a file it refers to is… | `packages/harness-bridge/src/places/types.ts:58` |
| [`ProvenanceEntry`](#interface-ProvenanceEntry) | type | ×1 | ×7 | The entries of one list's items stand in the order of the definition, the hidden ones behind them. | `packages/harness-bridge/src/places/types.ts:61-80` |
| [`PlaceErrorCode`](#interface-PlaceErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/places/types.ts:112` |
| [`PlaceName`](#interface-PlaceName) | type | ×0 | ×0 | In precedence order, lowest first. | `packages/harness-bridge/src/places/types.ts:7` |

<a id="interface-PlaceError"></a>

**`PlaceError`** · `packages/harness-bridge/src/places/types.ts:115-124` · class · ×9 files · ×19 uses

```ts
export class PlaceError extends Error
```

A place file, role file or agent that is missing, invalid or unreadable; `issues` lists every problem, each naming its field.

<a id="interface-PlaceSource"></a>

**`PlaceSource`** · `packages/harness-bridge/src/places/types.ts:8-15` · type · ×5 files · ×13 uses

```ts
export type PlaceSource
```

<a id="interface-PlaceHide"></a>

**`PlaceHide`** · `packages/harness-bridge/src/places/types.ts:24-31` · type · ×4 files · ×9 uses

```ts
export type PlaceHide
```

Items of lower layers to leave out; what the hiding layer lists itself stays.
- `"*"` in `tools`, `mcpServers`, `skills`, `contextFiles` or a server's list of `serverTools` hides every such item
  (of that server); in `harness` it is an ordinary item
- `contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:<path>`; a place or role file cannot
  write `"*"` here

<a id="interface-ResolvedPlace"></a>

**`ResolvedPlace`** · `packages/harness-bridge/src/places/types.ts:82-101` · type · ×4 files · ×7 uses

```ts
export type ResolvedPlace
```

<a id="interface-ThreadDeviations"></a>

**`ThreadDeviations`** · `packages/harness-bridge/src/places/types.ts:34-52` · type · ×4 files · ×8 uses

```ts
export type ThreadDeviations
```

What one thread sets itself, above every file. Paths are absolute.

<a id="interface-ResolveOptions"></a>

**`ResolveOptions`** · `packages/harness-bridge/src/places/types.ts:103-110` · type · ×2 files · ×4 uses

```ts
export type ResolveOptions
```

<a id="interface-ConfigVersion"></a>

**`ConfigVersion`** · `packages/harness-bridge/src/places/types.ts:58` · type · ×1 files · ×2 uses

```ts
export type ConfigVersion
```

Opaque; compare with === only. Changes when a layer is added, dropped or edited, but not when a file it refers to is
edited, except the prompt files of the agent.

<a id="interface-ProvenanceEntry"></a>

**`ProvenanceEntry`** · `packages/harness-bridge/src/places/types.ts:61-80` · type · ×1 files · ×7 uses

```ts
export type ProvenanceEntry
```

The entries of one list's items stand in the order of the definition, the hidden ones behind them.

<a id="interface-PlaceErrorCode"></a>

**`PlaceErrorCode`** · `packages/harness-bridge/src/places/types.ts:112` · type · ×0 files · ×0 uses

```ts
export type PlaceErrorCode
```

<a id="interface-PlaceName"></a>

**`PlaceName`** · `packages/harness-bridge/src/places/types.ts:7` · type · ×0 files · ×0 uses

```ts
export type PlaceName
```

In precedence order, lowest first.
