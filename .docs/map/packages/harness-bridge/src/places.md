# `packages/harness-bridge/src/places`

?

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`layer.ts`](places/layer.ts.md)               | `PlaceLayer`: one place file's (or the thread deviations') contribution with every path resolved (contract… |
| [`layerFile.ts`](places/layerFile.ts.md)       | Place files and role files read into `PlaceLayer` values (contract `places-internals`, format of contract `places`).… |
| [`merge.ts`](places/merge.ts.md)               | Merges place layers (global, role, project, thread) into one agent definition with provenance. |
| [`piAgentDir.ts`](places/piAgentDir.ts.md)     | The user's Pi agent dir (contract `places`): where Pi keeps its settings, extensions and prompts. Pure apart from… |
| [`projectFile.ts`](places/projectFile.ts.md)   | The project place (contract `places`): which `.agents/place.md` applies to a cwd, read as committed on the default… |
| [`resolvePlace.ts`](places/resolvePlace.ts.md) | `resolvePlace` (contract `places`): gathers a thread's layers, merges them and stamps the result with its config… |
| [`types.ts`](places/types.ts.md)               | Public types and `PlaceError` of contract `places`: place layers, thread deviations, the resolved place with its… |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/roles/`](roles.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/pi/`](pi.md)
- [`packages/harness-bridge/src/roles/`](roles.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceHide`](places/types.ts.md#interface-PlaceHide) | type | ×1 | ×1 | `contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:&lt;path>`. | `packages/harness-bridge/src/places/types.ts:14-21` |
| [`PlaceLayer`](places/layer.ts.md#interface-PlaceLayer) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/layer.ts:10-33` |
| [`ResolveOptions`](places/types.ts.md#interface-ResolveOptions) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/types.ts:83-88` |
| [`ResolvedPlace`](places/types.ts.md#interface-ResolvedPlace) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/types.ts:66-81` |
| [`ThreadDeviations`](places/types.ts.md#interface-ThreadDeviations) | type | ×1 | ×1 | A thread's own deviations; paths absolute, same merge rules as a file layer. | `packages/harness-bridge/src/places/types.ts:24-40` |
| [`defaultBranch`](places/projectFile.ts.md#interface-defaultBranch) | function | ×1 | ×0 | The repo's default branch and its commit: origin/HEAD's branch, else main, else master; the local branch first, else… | `packages/harness-bridge/src/places/projectFile.ts:82-91` |
| [`defaultBranchCommit`](places/projectFile.ts.md#interface-defaultBranchCommit) | function | ×1 | ×0 | The commit of the repo's default branch (`defaultBranch`'s rule). | `packages/harness-bridge/src/places/projectFile.ts:94-96` |
| [`emptyLayer`](places/merge.ts.md#interface-emptyLayer) | function | ×1 | ×1 | A layer that sets nothing, hides nothing and lists nothing. | `packages/harness-bridge/src/places/merge.ts:168-180` |
| [`findProjectPlaceFile`](places/projectFile.ts.md#interface-findProjectPlaceFile) | function | ×1 | ×0 | The nearest `.agents/place.md` from `cwd` upward (at most the repo root) on the default branch's tree; `null` when… | `packages/harness-bridge/src/places/projectFile.ts:36-53` |
| [`flattenLayers`](places/merge.ts.md#interface-flattenLayers) | function | ×1 | ×1 | Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of… | `packages/harness-bridge/src/places/merge.ts:101-135` |
| [`piAgentDir`](places/piAgentDir.ts.md#interface-piAgentDir) | function | ×1 | ×1 | `PI_CODING_AGENT_DIR` when set and non-empty, else `~/.pi/agent`. | `packages/harness-bridge/src/places/piAgentDir.ts:7-10` |
| [`readCommittedFile`](places/projectFile.ts.md#interface-readCommittedFile) | function | ×1 | ×0 | The text of `absolutePath` (a file under `repoRoot`) as committed at `commit`; `null` when it is absent there. | `packages/harness-bridge/src/places/projectFile.ts:56-65` |
| [`readRoleChain`](places/layerFile.ts.md#interface-readRoleChain) | function | ×1 | ×1 | Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers `null`… | `packages/harness-bridge/src/places/layerFile.ts:129-161` |
| [`resolveLayers`](places/merge.ts.md#interface-resolveLayers) | function | ×1 | ×1 | Merge layers given in precedence order (lowest first) and build the definition for the resolved harness. Layers of… | `packages/harness-bridge/src/places/merge.ts:52-98` |
| [`resolvePlace`](places/resolvePlace.ts.md#interface-resolvePlace) | function | ×1 | ×0 |  | `packages/harness-bridge/src/places/resolvePlace.ts:34-48` |
| [`resolveRoleInPlaces`](places/resolvePlace.ts.md#interface-resolveRoleInPlaces) | function | ×1 | ×1 | `runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick… | `packages/harness-bridge/src/places/resolvePlace.ts:51-64` |
| [`roleAgentDefinition`](places/merge.ts.md#interface-roleAgentDefinition) | function | ×1 | ×0 | The definition `runRole` builds from a loaded role (no grants), for callers that hold a `Role`. | `packages/harness-bridge/src/places/merge.ts:161-165` |
| [`roleFromChain`](places/layerFile.ts.md#interface-roleFromChain) | function | ×1 | ×1 | Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one. Name, path and… | `packages/harness-bridge/src/places/layerFile.ts:167-188` |
| [`roleLayer`](places/merge.ts.md#interface-roleLayer) | function | ×1 | ×1 | A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`). | `packages/harness-bridge/src/places/merge.ts:138-158` |

**`PlaceHide`** · `packages/harness-bridge/src/places/types.ts:14-21` · type · ×1 files · ×1 uses

```ts
export type PlaceHide
```

`contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:<path>`.

**`PlaceLayer`** · `packages/harness-bridge/src/places/layer.ts:10-33` · type · ×1 files · ×1 uses

```ts
export type PlaceLayer
```

**`ResolveOptions`** · `packages/harness-bridge/src/places/types.ts:83-88` · type · ×1 files · ×1 uses

```ts
export type ResolveOptions
```

**`ResolvedPlace`** · `packages/harness-bridge/src/places/types.ts:66-81` · type · ×1 files · ×1 uses

```ts
export type ResolvedPlace
```

**`ThreadDeviations`** · `packages/harness-bridge/src/places/types.ts:24-40` · type · ×1 files · ×1 uses

```ts
export type ThreadDeviations
```

A thread's own deviations; paths absolute, same merge rules as a file layer.

**`defaultBranch`** · `packages/harness-bridge/src/places/projectFile.ts:82-91` · function · ×1 files · ×0 uses

```ts
export async function defaultBranch(repoRoot: string): Promise<{ branch: string; commit: string } | null>
```

The repo's default branch and its commit: origin/HEAD's branch, else main, else master; the local branch first, else origin/<name>. The one rule every consumer uses.

**`defaultBranchCommit`** · `packages/harness-bridge/src/places/projectFile.ts:94-96` · function · ×1 files · ×0 uses

```ts
export async function defaultBranchCommit(repoRoot: string): Promise<string | null>
```

The commit of the repo's default branch (`defaultBranch`'s rule).

**`emptyLayer`** · `packages/harness-bridge/src/places/merge.ts:168-180` · function · ×1 files · ×1 uses

```ts
export function emptyLayer(source: PlaceSource): PlaceLayer
```

A layer that sets nothing, hides nothing and lists nothing.

**`findProjectPlaceFile`** · `packages/harness-bridge/src/places/projectFile.ts:36-53` · function · ×1 files · ×0 uses

```ts
export async function findProjectPlaceFile(cwd: string): Promise<CommittedFile | null>
```

The nearest `.agents/place.md` from `cwd` upward (at most the repo root) on the default branch's tree; `null` when `cwd` is in no git repo, the repo has no default branch, or no folder up to the root has one there. Throws `PlaceError` `unreadable` when git fails otherwise.

**`flattenLayers`** · `packages/harness-bridge/src/places/merge.ts:101-135` · function · ×1 files · ×1 uses

```ts
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer
```

Merge a role's chain (base first) into one layer with the last layer's `source`: `hide` is what the chain hides of lower places. No workspace is known: `workspace` context files compare by their relative path.

**`piAgentDir`** · `packages/harness-bridge/src/places/piAgentDir.ts:7-10` · function · ×1 files · ×1 uses

```ts
export function piAgentDir(env: Record<string, string | undefined> = process.env): string
```

`PI_CODING_AGENT_DIR` when set and non-empty, else `~/.pi/agent`.

**`readCommittedFile`** · `packages/harness-bridge/src/places/projectFile.ts:56-65` · function · ×1 files · ×0 uses

```ts
export async function readCommittedFile(repoRoot: string, commit: string, absolutePath: string): Promise<string | null>
```

The text of `absolutePath` (a file under `repoRoot`) as committed at `commit`; `null` when it is absent there.

**`readRoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:129-161` · function · ×1 files · ×1 uses

```ts
export async function readRoleChain(
  path: string,
  readText: (absolutePath: string) => Promise<string | null> = readTextFromDisk,
): Promise<RoleChain>
```

Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers
`null` for a missing file. Throws `RoleError`: `not_found` (path: the missing file), `invalid` (a file's problems,
an include cycle, a chain that sets no `defaults.harness` or `defaults.model`).

**`resolveLayers`** · `packages/harness-bridge/src/places/merge.ts:52-98` · function · ×1 files · ×1 uses

```ts
export async function resolveLayers(
  layers: PlaceLayer[],
  workspace: string,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

Merge layers given in precedence order (lowest first) and build the definition for the resolved harness.
Layers of `source.place === "role"` standing next to each other are one place for the context file order.
Throws `PlaceError` `invalid` (path: `workspace`) when no layer sets harness or model.

**`resolvePlace`** · `packages/harness-bridge/src/places/resolvePlace.ts:34-48` · function · ×1 files · ×0 uses

```ts
export async function resolvePlace(
  cwd: string,
  deviations?: ThreadDeviations,
  options: ResolveOptions = {},
): Promise<ResolvedPlace>
```

**`resolveRoleInPlaces`** · `packages/harness-bridge/src/places/resolvePlace.ts:51-64` · function · ×1 files · ×1 uses

```ts
export async function resolveRoleInPlaces(
  role: Role,
  cwd: string,
  deviations: ThreadDeviations,
  options: ResolveOptions,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

`runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick applies.

**`roleAgentDefinition`** · `packages/harness-bridge/src/places/merge.ts:161-165` · function · ×1 files · ×0 uses

```ts
export async function roleAgentDefinition(role: Role, harness: HarnessId, workspace: string): Promise<AgentDefinition>
```

The definition `runRole` builds from a loaded role (no grants), for callers that hold a `Role`.

**`roleFromChain`** · `packages/harness-bridge/src/places/layerFile.ts:167-188` · function · ×1 files · ×1 uses

```ts
export function roleFromChain<H = unknown>(chain: RoleChain, layer: PlaceLayer): Role<H>
```

Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one.
Name, path and handoff are the chain's; defaults are the nearest of the chain; `worktree` is the layer's.

**`roleLayer`** · `packages/harness-bridge/src/places/merge.ts:138-158` · function · ×1 files · ×1 uses

```ts
export function roleLayer(role: Role): PlaceLayer
```

A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`).
