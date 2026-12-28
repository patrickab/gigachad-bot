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
| [`expandHome.ts`](places/expandHome.ts.md)     | Expands a leading `~` in a path to the home directory. |
| [`frontmatter.ts`](places/frontmatter.ts.md)   | Splits a Markdown file into its YAML frontmatter and body, by one rule for every file format of the package. |
| [`layer.ts`](places/layer.ts.md)               | Defines the common in-memory shape every source of agent settings is read into before the sources are merged. |
| [`layerFile.ts`](places/layerFile.ts.md)       | Reads and validates place files and role files, including the base roles a role file includes. |
| [`merge.ts`](places/merge.ts.md)               | Merges the layered agent settings into one agent definition and records which layer set each value. |
| [`ownerFolders.ts`](places/ownerFolders.ts.md) | Names the folders where the owner keeps agents, prompts and skills, used when a caller names no other. |
| [`piAgentDir.ts`](places/piAgentDir.ts.md)     | Finds the user's Pi agent folder, where Pi keeps its settings, extensions and prompts. |
| [`piExtras.ts`](places/piExtras.ts.md)         | Turns the Pi settings written in place and role files into what the Pi engine accepts. |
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
- [`packages/harness-bridge/src/skills/`](skills.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceError`](places/types.ts.md#interface-PlaceError) | class | ×5 | ×10 | A place file, role file or agent that is missing, invalid or unreadable; `issues` lists every problem, each naming its… | `packages/harness-bridge/src/places/types.ts:115-124` |
| [`ThreadDeviations`](places/types.ts.md#interface-ThreadDeviations) | type | ×3 | ×4 | What one thread sets itself, above every file. Paths are absolute. | `packages/harness-bridge/src/places/types.ts:34-52` |
| [`PlaceLayer`](places/layer.ts.md#interface-PlaceLayer) | type | ×2 | ×2 |  | `packages/harness-bridge/src/places/layer.ts:8-30` |
| [`isThinkingLevel`](places/layerFile.ts.md#interface-isThinkingLevel) | function | ×2 | ×2 |  | `packages/harness-bridge/src/places/layerFile.ts:586-588` |
| [`parseFrontmatter`](places/frontmatter.ts.md#interface-parseFrontmatter) | function | ×2 | ×3 | The fields of `yaml`, none when it is empty. Throws an `Error` naming what is wrong with it. | `packages/harness-bridge/src/places/frontmatter.ts:21-30` |
| [`splitFrontmatter`](places/frontmatter.ts.md#interface-splitFrontmatter) | function | ×2 | ×2 | null: the text has no frontmatter. The body comes without leading and trailing blank lines. | `packages/harness-bridge/src/places/frontmatter.ts:7-18` |
| [`OWNER_AGENTS_FOLDER`](places/ownerFolders.ts.md#interface-OWNER_AGENTS_FOLDER) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/ownerFolders.ts:8` |
| [`OWNER_DEPLOYED_SKILLS_FOLDER`](places/ownerFolders.ts.md#interface-OWNER_DEPLOYED_SKILLS_FOLDER) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/ownerFolders.ts:11` |
| [`OWNER_PROMPTS_FOLDER`](places/ownerFolders.ts.md#interface-OWNER_PROMPTS_FOLDER) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/ownerFolders.ts:9` |
| [`OWNER_SKILLS_FOLDER`](places/ownerFolders.ts.md#interface-OWNER_SKILLS_FOLDER) | constant | ×1 | ×3 |  | `packages/harness-bridge/src/places/ownerFolders.ts:10` |
| [`PlaceHide`](places/types.ts.md#interface-PlaceHide) | type | ×1 | ×1 | Items of lower layers to leave out; what the hiding layer lists itself stays. | `packages/harness-bridge/src/places/types.ts:24-31` |
| [`ResolveOptions`](places/types.ts.md#interface-ResolveOptions) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/types.ts:103-110` |
| [`ResolvedPlace`](places/types.ts.md#interface-ResolvedPlace) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/types.ts:82-101` |
| [`RoleChain`](places/layerFile.ts.md#interface-RoleChain) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:76-88` |
| [`THINKING_LEVELS`](places/layerFile.ts.md#interface-THINKING_LEVELS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:37-45` |
| [`completedDefinition`](places/piExtras.ts.md#interface-completedDefinition) | function | ×1 | ×0 | `place`'s definition with its `extensions` absolute and its `agentDirCopies` read into `agentDirFiles`. | `packages/harness-bridge/src/places/piExtras.ts:16-28` |
| [`copiedAgentDirFiles`](places/piExtras.ts.md#interface-copiedAgentDirFiles) | function | ×1 | ×0 | The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent dir.… | `packages/harness-bridge/src/places/piExtras.ts:34-49` |
| [`defaultBranch`](places/projectFile.ts.md#interface-defaultBranch) | function | ×1 | ×0 | The branch `origin/HEAD` names, else `main`, else `master`; its commit is the local one, else that of `origin`. | `packages/harness-bridge/src/places/projectFile.ts:80-89` |
| [`emptyLayer`](places/merge.ts.md#interface-emptyLayer) | function | ×1 | ×1 |  | `packages/harness-bridge/src/places/merge.ts:156-168` |
| [`expandHome`](places/expandHome.ts.md#interface-expandHome) | function | ×1 | ×1 | Any path but `~` and `~/...` stays as written, also `~name`. The result is not normalized. | `packages/harness-bridge/src/places/expandHome.ts:5-8` |
| [`flattenLayers`](places/merge.ts.md#interface-flattenLayers) | function | ×1 | ×1 | The layers of one place as one layer with the last one's `source`; its `hide` is all they hide of lower places. | `packages/harness-bridge/src/places/merge.ts:97-132` |
| [`piAgentDir`](places/piAgentDir.ts.md#interface-piAgentDir) | function | ×1 | ×2 | `PI_CODING_AGENT_DIR` when set, else `~/.pi/agent`. | `packages/harness-bridge/src/places/piAgentDir.ts:8-11` |
| [`readCommittedFile`](places/projectFile.ts.md#interface-readCommittedFile) | function | ×1 | ×0 | null when the file is not in `commit`. | `packages/harness-bridge/src/places/projectFile.ts:54-63` |
| [`readFrontmatter`](places/frontmatter.ts.md#interface-readFrontmatter) | function | ×1 | ×1 | Fields and body of a file that must have frontmatter. Throws the error `invalid` makes of what is wrong. | `packages/harness-bridge/src/places/frontmatter.ts:33-46` |
| [`readRoleChain`](places/layerFile.ts.md#interface-readRoleChain) | function | ×1 | ×1 | A role file and the base roles it includes. Rejects `RoleError`, also for an include cycle. `readText` replaces reading… | `packages/harness-bridge/src/places/layerFile.ts:114-148` |
| [`readTools`](places/layerFile.ts.md#interface-readTools) | function | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:285-296` |
| [`resolveLayers`](places/merge.ts.md#interface-resolveLayers) | function | ×1 | ×1 | The definition for the harness the layers set. Rejects `PlaceError` `invalid` when none sets a harness or a model. | `packages/harness-bridge/src/places/merge.ts:48-94` |
| [`resolvePlace`](places/resolvePlace.ts.md#interface-resolvePlace) | function | ×1 | ×0 | The setup of a thread in `cwd`. The role is the one the highest of thread, project and global file names; the project… | `packages/harness-bridge/src/places/resolvePlace.ts:38-62` |
| [`resolveRoleInPlaces`](places/resolvePlace.ts.md#interface-resolveRoleInPlaces) | function | ×1 | ×1 | As `resolvePlace` with `role` instead of the one the files name. The definition is ready for the engine but for tool… | `packages/harness-bridge/src/places/resolvePlace.ts:65-79` |
| [`roleLayer`](places/merge.ts.md#interface-roleLayer) | function | ×1 | ×1 |  | `packages/harness-bridge/src/places/merge.ts:134-154` |

**`PlaceError`** · `packages/harness-bridge/src/places/types.ts:115-124` · class · ×5 files · ×10 uses

```ts
export class PlaceError extends Error
```

A place file, role file or agent that is missing, invalid or unreadable; `issues` lists every problem, each naming its field.

**`ThreadDeviations`** · `packages/harness-bridge/src/places/types.ts:34-52` · type · ×3 files · ×4 uses

```ts
export type ThreadDeviations
```

What one thread sets itself, above every file. Paths are absolute.

**`PlaceLayer`** · `packages/harness-bridge/src/places/layer.ts:8-30` · type · ×2 files · ×2 uses

```ts
export type PlaceLayer
```

**`isThinkingLevel`** · `packages/harness-bridge/src/places/layerFile.ts:586-588` · function · ×2 files · ×2 uses

```ts
export function isThinkingLevel(value: unknown): value is ThinkingLevel
```

**`parseFrontmatter`** · `packages/harness-bridge/src/places/frontmatter.ts:21-30` · function · ×2 files · ×3 uses

```ts
export function parseFrontmatter(yaml: string): Record<string, unknown>
```

The fields of `yaml`, none when it is empty. Throws an `Error` naming what is wrong with it.

**`splitFrontmatter`** · `packages/harness-bridge/src/places/frontmatter.ts:7-18` · function · ×2 files · ×2 uses

```ts
export function splitFrontmatter(text: string): { yaml: string; body: string } | null
```

null: the text has no frontmatter. The body comes without leading and trailing blank lines.

**`OWNER_AGENTS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:8` · constant · ×1 files · ×1 uses

```ts
export const OWNER_AGENTS_FOLDER
```

**`OWNER_DEPLOYED_SKILLS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:11` · constant · ×1 files · ×1 uses

```ts
export const OWNER_DEPLOYED_SKILLS_FOLDER
```

**`OWNER_PROMPTS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:9` · constant · ×1 files · ×1 uses

```ts
export const OWNER_PROMPTS_FOLDER
```

**`OWNER_SKILLS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:10` · constant · ×1 files · ×3 uses

```ts
export const OWNER_SKILLS_FOLDER
```

**`PlaceHide`** · `packages/harness-bridge/src/places/types.ts:24-31` · type · ×1 files · ×1 uses

```ts
export type PlaceHide
```

Items of lower layers to leave out; what the hiding layer lists itself stays.
- `"*"` in `tools`, `mcpServers`, `skills`, `contextFiles` or a server's list of `serverTools` hides every such item
  (of that server); in `harness` it is an ordinary item
- `contextFiles`: absolute paths (the `item` of a provenance entry), or `workspace:<path>`; a place or role file cannot
  write `"*"` here

**`ResolveOptions`** · `packages/harness-bridge/src/places/types.ts:103-110` · type · ×1 files · ×1 uses

```ts
export type ResolveOptions
```

**`ResolvedPlace`** · `packages/harness-bridge/src/places/types.ts:82-101` · type · ×1 files · ×1 uses

```ts
export type ResolvedPlace
```

**`RoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:76-88` · type · ×1 files · ×1 uses

```ts
export type RoleChain
```

**`THINKING_LEVELS`** · `packages/harness-bridge/src/places/layerFile.ts:37-45` · constant · ×1 files · ×1 uses

```ts
export const THINKING_LEVELS: Record<ThinkingLevel, true>
```

**`completedDefinition`** · `packages/harness-bridge/src/places/piExtras.ts:16-28` · function · ×1 files · ×0 uses

```ts
export async function completedDefinition(
  place: Pick<ResolvedPlace, "definition" | "provenance">,
): Promise<AgentDefinition>
```

`place`'s definition with its `extensions` absolute and its `agentDirCopies` read into `agentDirFiles`.

**`copiedAgentDirFiles`** · `packages/harness-bridge/src/places/piExtras.ts:34-49` · function · ×1 files · ×0 uses

```ts
export async function copiedAgentDirFiles(extras: Json | undefined): Promise<Record<string, string>>
```

The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent
dir. A listed path that does not exist is skipped; one that is invalid or unreadable rejects `invalid_input`.

**`defaultBranch`** · `packages/harness-bridge/src/places/projectFile.ts:80-89` · function · ×1 files · ×0 uses

```ts
export async function defaultBranch(repoRoot: string): Promise<{ branch: string; commit: string } | null>
```

The branch `origin/HEAD` names, else `main`, else `master`; its commit is the local one, else that of `origin`.

**`emptyLayer`** · `packages/harness-bridge/src/places/merge.ts:156-168` · function · ×1 files · ×1 uses

```ts
export function emptyLayer(source: PlaceSource): PlaceLayer
```

**`expandHome`** · `packages/harness-bridge/src/places/expandHome.ts:5-8` · function · ×1 files · ×1 uses

```ts
export function expandHome(path: string): string
```

Any path but `~` and `~/...` stays as written, also `~name`. The result is not normalized.

**`flattenLayers`** · `packages/harness-bridge/src/places/merge.ts:97-132` · function · ×1 files · ×1 uses

```ts
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer
```

The layers of one place as one layer with the last one's `source`; its `hide` is all they hide of lower places.

**`piAgentDir`** · `packages/harness-bridge/src/places/piAgentDir.ts:8-11` · function · ×1 files · ×2 uses

```ts
export function piAgentDir(env: Record<string, string | undefined> = process.env): string
```

`PI_CODING_AGENT_DIR` when set, else `~/.pi/agent`.

**`readCommittedFile`** · `packages/harness-bridge/src/places/projectFile.ts:54-63` · function · ×1 files · ×0 uses

```ts
export async function readCommittedFile(repoRoot: string, commit: string, absolutePath: string): Promise<string | null>
```

null when the file is not in `commit`.

**`readFrontmatter`** · `packages/harness-bridge/src/places/frontmatter.ts:33-46` · function · ×1 files · ×1 uses

```ts
export function readFrontmatter(
  text: string,
  invalid: (issues: string[]) => Error,
): { fields: Record<string, unknown>; body: string }
```

Fields and body of a file that must have frontmatter. Throws the error `invalid` makes of what is wrong.

**`readRoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:114-148` · function · ×1 files · ×1 uses

```ts
export async function readRoleChain(
  path: string,
  readText: (absolutePath: string) => Promise<string | null> = readTextFromDisk,
): Promise<RoleChain>
```

A role file and the base roles it includes. Rejects `RoleError`, also for an include cycle.
`readText` replaces reading role files from disk and answers null for a missing one; files they refer to are always
read from disk.

**`readTools`** · `packages/harness-bridge/src/places/layerFile.ts:285-296` · function · ×1 files · ×1 uses

```ts
export function readTools(value: unknown, issues: string[]): BuiltinTool[]
```

**`resolveLayers`** · `packages/harness-bridge/src/places/merge.ts:48-94` · function · ×1 files · ×1 uses

```ts
export async function resolveLayers(
  layers: PlaceLayer[],
  workspace: string,
): Promise<Omit<ResolvedPlace, "layers" | "version">>
```

The definition for the harness the layers set. Rejects `PlaceError` `invalid` when none sets a harness or a model.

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

**`roleLayer`** · `packages/harness-bridge/src/places/merge.ts:134-154` · function · ×1 files · ×1 uses

```ts
export function roleLayer(role: Role): PlaceLayer
```
