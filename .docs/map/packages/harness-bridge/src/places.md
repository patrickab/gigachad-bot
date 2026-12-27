# `packages/harness-bridge/src/places`

Works out an agent thread's full setup by merging global, role, project, agent and per-thread settings.

A place is one source of an agent's settings, such as its prompt, tools, skills and default model. Keeping the merge rules in one directory makes running a role (a reusable agent description in a file) and resolving a thread's folder follow the same rules, and lets a caller see which source set a value.

Resolution starts from a working folder plus the thread's own deviations and, if the caller gives one, the agent the thread is (a name, a prompt and optional settings, answered by a registry the caller passes). The global file and most role files are read from disk, while the project's file, and a role it picks from the same repository, are read as committed on the default branch, so uncommitted edits of those files do not affect a thread. Every source is brought into one common shape and then merged from global over role, project and agent up to the thread: the highest single value wins, lists add up, and a source can hide items of those below it. The result carries a version that changes when a source is added, dropped or edited, but not when a file it refers to changes, except the prompt files of the agent. Before the Pi engine gets the result, `piExtras.ts` makes its extension paths absolute and reads the files to copy from the user's Pi agent folder: a role run with places does this by itself, a caller that resolves a thread's folder asks for it. An invalid file or agent, or a merge that leaves no harness or model, fails instead of giving a partial setup.

## Boundaries

- Only resolves settings: it issues no tool access and creates no worktree, both are left to the caller
- The common in-memory shape of a source is internal and not part of the package entry

## Where to change

- Add a field to role files or place files: `packages/harness-bridge/src/places/layer.ts`, `packages/harness-bridge/src/places/layerFile.ts`, `packages/harness-bridge/src/places/merge.ts`
- Change which source wins or how lists and hidden items combine: `packages/harness-bridge/src/places/merge.ts`
- Add a source of settings or change the order of sources: `packages/harness-bridge/src/places/resolvePlace.ts`, `packages/harness-bridge/src/places/types.ts`
- Change how a repository's default branch (a rule the agent factory shares) or its settings file is found: `packages/harness-bridge/src/places/projectFile.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`expandHome.ts`](places/expandHome.ts.md)     | The package's one expansion of a leading `~`, used for place and role files, extras identities, the Pi agent dir and… |
| [`layer.ts`](places/layer.ts.md)               | Defines the common in-memory shape every source of agent settings is read into before the sources are merged. |
| [`layerFile.ts`](places/layerFile.ts.md)       | Reads and validates place files and role files, including the base roles a role file includes. |
| [`merge.ts`](places/merge.ts.md)               | Merges the layered agent settings into one agent definition and records which layer set each value. |
| [`piAgentDir.ts`](places/piAgentDir.ts.md)     | Finds the user's Pi agent folder, where Pi keeps its settings, extensions and prompts. |
| [`piExtras.ts`](places/piExtras.ts.md)         | Completes a place's Pi extras: turns what place and role files write into what the Pi engine takes. The one home of… |
| [`projectFile.ts`](places/projectFile.ts.md)   | Finds the project's agent settings file for a folder and reads it as committed on the default branch. |
| [`resolvePlace.ts`](places/resolvePlace.ts.md) | Works out the full agent setup for a folder from the global, role, project, agent and per-thread settings. |
| [`types.ts`](places/types.ts.md)               | Public types of layered agent settings: a thread's deviations, the resolved result, its origins and errors. |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/agents/`](agents.md)
- [`packages/harness-bridge/src/connectors/`](connectors.md)
- [`packages/harness-bridge/src/roles/`](roles.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/agents/`](agents.md)
- [`packages/harness-bridge/src/library/`](library.md)
- [`packages/harness-bridge/src/pi/`](pi.md)
- [`packages/harness-bridge/src/pi/service/`](pi/service.md)
- [`packages/harness-bridge/src/roles/`](roles.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceError`](places/types.ts.md#interface-PlaceError) | class | ×5 | ×10 | A place file or role file a place needs that is missing, invalid or unreadable; `issues` lists every problem, each… | `packages/harness-bridge/src/places/types.ts:112-121` |
| [`ThreadDeviations`](places/types.ts.md#interface-ThreadDeviations) | type | ×3 | ×4 | A thread's own deviations; paths absolute, same merge rules as a file layer. | `packages/harness-bridge/src/places/types.ts:35-53` |
| [`isThinkingLevel`](places/layerFile.ts.md#interface-isThinkingLevel) | function | ×2 | ×2 |  | `packages/harness-bridge/src/places/layerFile.ts:685-687` |
| [`splitFrontmatter`](places/layerFile.ts.md#interface-splitFrontmatter) | function | ×2 | ×3 | Split the file into its parsed frontmatter and the body without leading and trailing blank lines. | `packages/harness-bridge/src/places/layerFile.ts:295-324` |
| [`PlaceHide`](places/types.ts.md#interface-PlaceHide) | type | ×1 | ×1 | Items of lower layers to leave out; what the hiding layer lists itself stays. | `packages/harness-bridge/src/places/types.ts:25-32` |
| [`PlaceLayer`](places/layer.ts.md#interface-PlaceLayer) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/layer.ts:10-35` |
| [`ResolveOptions`](places/types.ts.md#interface-ResolveOptions) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/types.ts:100-107` |
| [`ResolvedPlace`](places/types.ts.md#interface-ResolvedPlace) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/types.ts:79-98` |
| [`THINKING_LEVELS`](places/layerFile.ts.md#interface-THINKING_LEVELS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:61-69` |
| [`completedDefinition`](places/piExtras.ts.md#interface-completedDefinition) | function | ×1 | ×0 | `place`'s definition as the engine takes it: `extensions` absolute, `agentDirCopies` replaced by `agentDirFiles`. | `packages/harness-bridge/src/places/piExtras.ts:22-33` |
| [`copiedAgentDirFiles`](places/piExtras.ts.md#interface-copiedAgentDirFiles) | function | ×1 | ×0 | The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent dir. | `packages/harness-bridge/src/places/piExtras.ts:36-51` |
| [`defaultBranch`](places/projectFile.ts.md#interface-defaultBranch) | function | ×1 | ×0 | The repo's default branch and its commit: origin/HEAD's branch, else main, else master; the local branch first, else… | `packages/harness-bridge/src/places/projectFile.ts:85-94` |
| [`emptyLayer`](places/merge.ts.md#interface-emptyLayer) | function | ×1 | ×1 | A layer that sets nothing, hides nothing and lists nothing. | `packages/harness-bridge/src/places/merge.ts:177-189` |
| [`expandHome`](places/expandHome.ts.md#interface-expandHome) | function | ×1 | ×1 | `path` with a leading `~` or `~/` replaced by the home directory; any other path, `~name` included, as written. | `packages/harness-bridge/src/places/expandHome.ts:9-12` |
| [`flattenLayers`](places/merge.ts.md#interface-flattenLayers) | function | ×1 | ×1 | Merge the layers of one place (a role's chain, base first, or an agent's) into one with the last layer's `source`:… | `packages/harness-bridge/src/places/merge.ts:116-151` |
| [`piAgentDir`](places/piAgentDir.ts.md#interface-piAgentDir) | function | ×1 | ×2 | `PI_CODING_AGENT_DIR` with a leading `~` expanded as Pi does when set and non-empty, else `~/.pi/agent`. | `packages/harness-bridge/src/places/piAgentDir.ts:9-12` |
| [`readCommittedFile`](places/projectFile.ts.md#interface-readCommittedFile) | function | ×1 | ×0 | The text of `absolutePath` (a file under `repoRoot`) as committed at `commit`; `null` when it is absent there. | `packages/harness-bridge/src/places/projectFile.ts:59-68` |
| [`readRoleChain`](places/layerFile.ts.md#interface-readRoleChain) | function | ×1 | ×1 | Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers `null`… | `packages/harness-bridge/src/places/layerFile.ts:139-173` |
| [`readTools`](places/layerFile.ts.md#interface-readTools) | function | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:374-385` |
| [`resolveLayers`](places/merge.ts.md#interface-resolveLayers) | function | ×1 | ×1 | Merge layers given in precedence order (lowest first) and build the definition for the resolved harness. Layers of… | `packages/harness-bridge/src/places/merge.ts:67-113` |
| [`resolvePlace`](places/resolvePlace.ts.md#interface-resolvePlace) | function | ×1 | ×0 |  | `packages/harness-bridge/src/places/resolvePlace.ts:47-71` |
| [`resolveRoleInPlaces`](places/resolvePlace.ts.md#interface-resolveRoleInPlaces) | function | ×1 | ×1 | `runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick… | `packages/harness-bridge/src/places/resolvePlace.ts:74-88` |
| [`roleFromChain`](places/layerFile.ts.md#interface-roleFromChain) | function | ×1 | ×1 | Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one. Name, path and… | `packages/harness-bridge/src/places/layerFile.ts:179-203` |
| [`roleLayer`](places/merge.ts.md#interface-roleLayer) | function | ×1 | ×1 | A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`). | `packages/harness-bridge/src/places/merge.ts:154-174` |

**`PlaceError`** · `packages/harness-bridge/src/places/types.ts:112-121` · class · ×5 files · ×10 uses

```ts
export class PlaceError extends Error
```

A place file or role file a place needs that is missing, invalid or unreadable; `issues` lists every problem, each naming its field.

**`ThreadDeviations`** · `packages/harness-bridge/src/places/types.ts:35-53` · type · ×3 files · ×4 uses

```ts
export type ThreadDeviations
```

A thread's own deviations; paths absolute, same merge rules as a file layer.

**`isThinkingLevel`** · `packages/harness-bridge/src/places/layerFile.ts:685-687` · function · ×2 files · ×2 uses

```ts
export function isThinkingLevel(value: unknown): value is ThinkingLevel
```

**`splitFrontmatter`** · `packages/harness-bridge/src/places/layerFile.ts:295-324` · function · ×2 files · ×3 uses

```ts
export function splitFrontmatter(
  text: string,
  kind: FileKind,
  invalid: InvalidFileError,
): { frontmatter: Record<string, unknown>; body: string }
```

Split the file into its parsed frontmatter and the body without leading and trailing blank lines.

**`PlaceHide`** · `packages/harness-bridge/src/places/types.ts:25-32` · type · ×1 files · ×1 uses

```ts
export type PlaceHide
```

Items of lower layers to leave out; what the hiding layer lists itself stays.
- `"*"` in `tools`, `mcpServers`, `skills`, `contextFiles` or a server's list of `serverTools` hides every such item
  (of that server); in `harness` it is an ordinary item
- `contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:<path>`; a place or role file cannot
  write `"*"` here

**`PlaceLayer`** · `packages/harness-bridge/src/places/layer.ts:10-35` · type · ×1 files · ×1 uses

```ts
export type PlaceLayer
```

**`ResolveOptions`** · `packages/harness-bridge/src/places/types.ts:100-107` · type · ×1 files · ×1 uses

```ts
export type ResolveOptions
```

**`ResolvedPlace`** · `packages/harness-bridge/src/places/types.ts:79-98` · type · ×1 files · ×1 uses

```ts
export type ResolvedPlace
```

**`THINKING_LEVELS`** · `packages/harness-bridge/src/places/layerFile.ts:61-69` · constant · ×1 files · ×1 uses

```ts
export const THINKING_LEVELS: Record<ThinkingLevel, true>
```

**`completedDefinition`** · `packages/harness-bridge/src/places/piExtras.ts:22-33` · function · ×1 files · ×0 uses

```ts
export async function completedDefinition(
  place: Pick<ResolvedPlace, "definition" | "provenance">,
): Promise<AgentDefinition>
```

`place`'s definition as the engine takes it: `extensions` absolute, `agentDirCopies` replaced by `agentDirFiles`.

**`copiedAgentDirFiles`** · `packages/harness-bridge/src/places/piExtras.ts:36-51` · function · ×1 files · ×0 uses

```ts
export async function copiedAgentDirFiles(extras: Json | undefined): Promise<Record<string, string>>
```

The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent dir.

**`defaultBranch`** · `packages/harness-bridge/src/places/projectFile.ts:85-94` · function · ×1 files · ×0 uses

```ts
export async function defaultBranch(repoRoot: string): Promise<{ branch: string; commit: string } | null>
```

The repo's default branch and its commit: origin/HEAD's branch, else main, else master; the local branch first, else origin/<name>. The one rule every consumer uses.

**`emptyLayer`** · `packages/harness-bridge/src/places/merge.ts:177-189` · function · ×1 files · ×1 uses

```ts
export function emptyLayer(source: PlaceSource): PlaceLayer
```

A layer that sets nothing, hides nothing and lists nothing.

**`expandHome`** · `packages/harness-bridge/src/places/expandHome.ts:9-12` · function · ×1 files · ×1 uses

```ts
export function expandHome(path: string): string
```

`path` with a leading `~` or `~/` replaced by the home directory; any other path, `~name` included, as written.

**`flattenLayers`** · `packages/harness-bridge/src/places/merge.ts:116-151` · function · ×1 files · ×1 uses

```ts
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer
```

Merge the layers of one place (a role's chain, base first, or an agent's) into one with the last layer's `source`: `hide` is what they hide of lower places. No workspace is known: `workspace` context files compare by their relative path.

**`piAgentDir`** · `packages/harness-bridge/src/places/piAgentDir.ts:9-12` · function · ×1 files · ×2 uses

```ts
export function piAgentDir(env: Record<string, string | undefined> = process.env): string
```

`PI_CODING_AGENT_DIR` with a leading `~` expanded as Pi does when set and non-empty, else `~/.pi/agent`.

**`readCommittedFile`** · `packages/harness-bridge/src/places/projectFile.ts:59-68` · function · ×1 files · ×0 uses

```ts
export async function readCommittedFile(repoRoot: string, commit: string, absolutePath: string): Promise<string | null>
```

The text of `absolutePath` (a file under `repoRoot`) as committed at `commit`; `null` when it is absent there.

**`readRoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:139-173` · function · ×1 files · ×1 uses

```ts
export async function readRoleChain(
  path: string,
  readText: (absolutePath: string) => Promise<string | null> = readTextFromDisk,
): Promise<RoleChain>
```

Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers
`null` for a missing file. Throws `RoleError`: `not_found` (path: the missing file), `invalid` (a file's problems,
an include cycle, a chain that sets no `defaults.harness` or `defaults.model`).

**`readTools`** · `packages/harness-bridge/src/places/layerFile.ts:374-385` · function · ×1 files · ×1 uses

```ts
export function readTools(value: unknown, issues: string[]): BuiltinTool[]
```

**`resolveLayers`** · `packages/harness-bridge/src/places/merge.ts:67-113` · function · ×1 files · ×1 uses

```ts
export async function resolveLayers(
  layers: PlaceLayer[],
  workspace: string,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

Merge layers given in precedence order (lowest first) and build the definition for the resolved harness.
Layers of `source.place === "role"` standing next to each other are one place for the context file order.
Throws `PlaceError` `invalid` (path: `workspace`) when no layer sets harness or model.

**`resolvePlace`** · `packages/harness-bridge/src/places/resolvePlace.ts:47-71` · function · ×1 files · ×0 uses

```ts
export async function resolvePlace(
  cwd: string,
  deviations?: ThreadDeviations,
  options: ResolveOptions = {},
): Promise<ResolvedPlace>
```

**`resolveRoleInPlaces`** · `packages/harness-bridge/src/places/resolvePlace.ts:74-88` · function · ×1 files · ×1 uses

```ts
export async function resolveRoleInPlaces(
  role: Role,
  cwd: string,
  deviations: ThreadDeviations,
  options: ResolveOptions,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

`runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick applies. The definition is ready for the engine but for tool server grants.

**`roleFromChain`** · `packages/harness-bridge/src/places/layerFile.ts:179-203` · function · ×1 files · ×1 uses

```ts
export function roleFromChain<H = unknown>(chain: RoleChain, layer: PlaceLayer): Role<H>
```

Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one.
Name, path and handoff are the chain's; defaults are the nearest of the chain; `worktree` is the layer's.

**`roleLayer`** · `packages/harness-bridge/src/places/merge.ts:154-174` · function · ×1 files · ×1 uses

```ts
export function roleLayer(role: Role): PlaceLayer
```

A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`).
