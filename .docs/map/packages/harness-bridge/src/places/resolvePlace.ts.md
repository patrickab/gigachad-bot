# `packages/harness-bridge/src/places/resolvePlace.ts`

Works out the full agent setup for a folder from the global, role, project and per-thread settings.

This is what turns a working folder plus a thread's own deviations into a ready agent definition. It gathers the layers, lets the merge step combine them and stamps the result with a version, so a caller can tell whether the configuration behind a thread changed. Running a role goes through it too when the caller asks for the places; otherwise a role is merged without them.

Consumes:
- The global place file, by default `~/.config/agents/place.md`
- The project's place file as committed on the default branch
- The role file the highest layer picks, with the roles it includes

Provides:
- The resolved harness, model, definition, tool server tools, provenance and list of layers read
- A config version that changes only when a layer is added, dropped or changes its bytes
- For a role run inside places: a definition whose Pi extras are already completed for the engine

Invariants:
- Layers from lowest to highest: global, role chain, project, thread
- The role is picked by the highest of thread, project and global that names one
- A role picked by the project file is read as committed for every chain file inside that repository; any other role comes from disk
- The version hashes neither the paths of the layers' files nor any referenced file's content, so a linked worktree shares its main checkout's version unless its deviations differ, such as in a path they name

Facts:
- A place resolved for a thread keeps the Pi extras as the files write them: its caller completes them before the engine gets the definition
- Empty deviations are a layer and missing deviations are none: the two give different versions
- A missing picked role is a `PlaceError`, a missing base role in its chain a `RoleError`
- When a loaded role is run inside places, no file's `role:` pick applies
- Workspace context files resolve against the given folder, not the repository root

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](merge.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](piExtras.ts.md)
- [`packages/harness-bridge/src/places/projectFile.ts`](projectFile.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](../roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolvePlace`](#interface-resolvePlace) | function | ×1 | ×0 |  | `packages/harness-bridge/src/places/resolvePlace.ts:37-51` |
| [`resolveRoleInPlaces`](#interface-resolveRoleInPlaces) | function | ×1 | ×1 | `runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick… | `packages/harness-bridge/src/places/resolvePlace.ts:54-68` |

<a id="interface-resolvePlace"></a>

**`resolvePlace`** · `packages/harness-bridge/src/places/resolvePlace.ts:37-51` · function · ×1 files · ×0 uses

```ts
export async function resolvePlace(
  cwd: string,
  deviations?: ThreadDeviations,
  options: ResolveOptions = {},
): Promise<ResolvedPlace>
```

<a id="interface-resolveRoleInPlaces"></a>

**`resolveRoleInPlaces`** · `packages/harness-bridge/src/places/resolvePlace.ts:54-68` · function · ×1 files · ×1 uses

```ts
export async function resolveRoleInPlaces(
  role: Role,
  cwd: string,
  deviations: ThreadDeviations,
  options: ResolveOptions,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

`runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick applies. The definition is ready for the engine but for tool server grants.
