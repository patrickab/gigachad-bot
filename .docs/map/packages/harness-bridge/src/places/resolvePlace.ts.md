# `packages/harness-bridge/src/places/resolvePlace.ts`

Works out the full agent setup for a folder from the global, role, project, agent and per-thread settings.

This is what turns a working folder plus a thread's own deviations into a ready agent definition. It gathers the layers, lets the merge step combine them and stamps the result with a version, so a caller can tell whether the configuration behind a thread changed. Running a role goes through it too when the caller asks for the places; otherwise a role is merged without them.

Consumes:
- The global place file, by default `~/.config/agents/place.md`
- The project's place file as committed on the default branch
- The role file the highest layer picks, with the roles it includes
- The agent registry a caller passes with an agent: it answers the agent's name, layers and issues for one harness
- The text of the context files an agent's layers name
- The connectors' rule for which names are the same, to tell whether a thread has a server an agent limits

Provides:
- The resolved harness, model, definition, tool server tools, provenance and list of layers read
- A config version that changes only when a layer is added, dropped or changes its bytes, or a prompt file of the agent changes its text
- For a role run inside places: a definition whose Pi extras are already completed for the engine
- With an agent: its name and issues, and one more issue per MCP server whose tools it names and the thread does not have, `-` and `_` counting as the same in the name, so a caller need not resolve the agent a second time

Invariants:
- Layers from lowest to highest: global, role chain, project, agent, thread
- The role is picked by the highest of thread, project and global that names one
- A role picked by the project file is read as committed for every chain file inside that repository; any other role comes from disk
- The version hashes neither the paths of the layers' files nor the content of files they refer to, except an agent's context files, so a linked worktree shares its main checkout's version unless its deviations differ, such as in a path they name
- Without an agent the hashed input stays as it is: a changed version rebuilds the setup of every running thread
- What one layer of an agent hides removes only what global, role and project brought, never what another layer of the same agent lists, whatever their order
- Overlapping `agentDirCopies` and `agentDirEntries` are refused `invalid_input`, in the thread's deviations and again in the merged extras before any file is copied: two layers can each be valid and overlap together

Facts:
- A place resolved for a thread keeps the Pi extras as the files write them: its caller completes them before the engine gets the definition
- Empty deviations are a layer and missing deviations are none: the two give different versions
- A missing picked role is a `PlaceError`, a missing base role in its chain a `RoleError`
- When a loaded role is run inside places, no file's `role:` pick applies
- Workspace context files resolve against the given folder, not the repository root
- The agent is resolved for the harness of the other layers, so a role pick in its layers has no effect and a harness there would be merged after the fact
- An agent's context file that is missing or unreadable is refused as `invalid` with the agent's id as path
- Running a loaded role ignores the agent option

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](../agents/types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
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
| [`resolvePlace`](#interface-resolvePlace) | function | ×1 | ×0 | The setup of a thread in `cwd`. The role is the one the highest of thread, project and global file names; the project… | `packages/harness-bridge/src/places/resolvePlace.ts:38-62` |
| [`resolveRoleInPlaces`](#interface-resolveRoleInPlaces) | function | ×1 | ×1 | As `resolvePlace` with `role` instead of the one the files name. The definition is ready for the engine but for tool… | `packages/harness-bridge/src/places/resolvePlace.ts:65-79` |

<a id="interface-resolvePlace"></a>

**`resolvePlace`** · `packages/harness-bridge/src/places/resolvePlace.ts:38-62` · function · ×1 files · ×0 uses

```ts
export async function resolvePlace(
  cwd: string,
  deviations?: ThreadDeviations,
  options: ResolveOptions = {},
): Promise<ResolvedPlace>
```

The setup of a thread in `cwd`. The role is the one the highest of thread, project and global file names; the project
file and a role it names in its own repository are read as committed on the default branch.
The definition's extras stay as the files write them: `completedDefinition` makes them ready for the engine.

<a id="interface-resolveRoleInPlaces"></a>

**`resolveRoleInPlaces`** · `packages/harness-bridge/src/places/resolvePlace.ts:65-79` · function · ×1 files · ×1 uses

```ts
export async function resolveRoleInPlaces(
  role: Role,
  cwd: string,
  deviations: ThreadDeviations,
  options: ResolveOptions,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

As `resolvePlace` with `role` instead of the one the files name. The definition is ready for the engine but for tool server grants.
