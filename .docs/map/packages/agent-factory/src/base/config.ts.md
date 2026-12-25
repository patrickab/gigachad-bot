# `packages/agent-factory/src/base/config.ts`

Reads and checks a repository's factory.yaml and its role prompts, the rules a factory task is held to.

A repository tells the factory through `factory.yaml` which checks to run, which paths are protected, what happens around a merge and which settings apply. For a task the rules are read from its base commit, because the working tree is the coder's to edit and must not change the rules the coder is judged by; the settings that apply are read from the default branch's tip instead.

Consumes:
- `factory.yaml`, `.factory/agents/coder.md` and `.factory/agents/reviewer.md` as committed at a given base
- `factory.yaml` at the tip of the default branch, found by harness-bridge's default-branch rule, for the settings
- The strict check of the `settings` section, owned by the settings module
- repo-map's rule for which paths are rendered map files

Provides:
- A checked configuration with defaults: a missing or empty file means no hooks and no gates, with push, map rendering and gates at the task merge on and the committed changelog off
- A repository's committed settings and the branch and commit they come from
- The verdict which changed paths are protected
- Running of the `after_create` hooks in a new worktree, stopping at the first failure or timeout
- The tree of a conflicting merge with `factory.yaml` whole from one side, for commits that hold conflict markers

Invariants:
- An unknown top-level or `hooks` key is an error, so a misspelt gate key never passes unnoticed
- Rendered map files are protected whatever globs the repository sets
- `merge_gates` falls back to `gates` only when the key is absent; an explicit empty list means no merge gates
- A commit with conflict markers must take its tree from here: markers in `factory.yaml` make every reader of the file refuse it
- Working trees and other branches never supply settings, only the default branch's tip

Facts:
- `preview` belongs to the backend; only app names and descriptions are read from it, and only when `app_slots` is set
- `after_create` hooks come from the worktree's file on disk unless the caller passes them: a gate proof passes those of the commit it proves
- A new top-level key must be added to the known-keys list as well as to the parser

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/central/central-test-kit.ts`](../central/central-test-kit.ts.md)
- [`packages/agent-factory/src/central/land.ts`](../central/land.ts.md)
- [`packages/agent-factory/src/central/proof.ts`](../central/proof.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](../task/after-merge.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](../task/pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadTaskFiles`](#interface-loadTaskFiles) | function | ×13 | ×20 | `factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does… | `packages/agent-factory/src/base/config.ts:249-259` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×10 | ×20 |  | `packages/agent-factory/src/base/config.ts:20-62` |
| [`hookTimeoutMs`](#interface-hookTimeoutMs) | function | ×3 | ×5 | The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests. | `packages/agent-factory/src/base/config.ts:83-85` |
| [`CONFIG_PATH`](#interface-CONFIG_PATH) | constant | ×2 | ×11 |  | `packages/agent-factory/src/base/config.ts:236` |
| [`mergedTreeWithConfigOf`](#interface-mergedTreeWithConfigOf) | function | ×2 | ×4 | The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a… | `packages/agent-factory/src/base/config.ts:243-246` |
| [`parseFactoryYaml`](#interface-parseFactoryYaml) | function | ×2 | ×2 | `factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. | `packages/agent-factory/src/base/config.ts:203-211` |
| [`pathsMatching`](#interface-pathsMatching) | function | ×2 | ×2 | The paths of `paths` that one of `globs` matches. | `packages/agent-factory/src/base/config.ts:214-217` |
| [`protectedPaths`](#interface-protectedPaths) | function | ×2 | ×2 | The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs. | `packages/agent-factory/src/base/config.ts:220-223` |
| [`runAfterCreate`](#interface-runAfterCreate) | function | ×2 | ×2 | Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that… | `packages/agent-factory/src/base/config.ts:88-96` |
| [`AppSlots`](#interface-AppSlots) | interface | ×1 | ×2 | `command`: the pool's argv, its action and options appended; `apps`: each app's name and description. | `packages/agent-factory/src/base/config.ts:65-68` |
| [`ReviewPreview`](#interface-ReviewPreview) | interface | ×1 | ×4 |  | `packages/agent-factory/src/base/config.ts:70-75` |
| [`TaskFiles`](#interface-TaskFiles) | interface | ×1 | ×3 |  | `packages/agent-factory/src/base/config.ts:230-234` |
| [`parseFactoryConfig`](#interface-parseFactoryConfig) | function | ×1 | ×1 | `raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates. | `packages/agent-factory/src/base/config.ts:154-200` |
| [`DEFAULT_PROTECTED`](#interface-DEFAULT_PROTECTED) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/config.ts:80` |
| [`rolePromptText`](#interface-rolePromptText) | function | ×0 | ×0 | A role file's prompt: its text without a leading YAML frontmatter block. | `packages/agent-factory/src/base/config.ts:226-228` |

<a id="interface-loadTaskFiles"></a>

**`loadTaskFiles`** · `packages/agent-factory/src/base/config.ts:249-259` · function · ×13 files · ×20 uses

```ts
export async function loadTaskFiles(exec: Exec, root: string, base: string): Promise<TaskFiles>
```

`factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does not parse.

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `packages/agent-factory/src/base/config.ts:20-62` · interface · ×10 files · ×20 uses

```ts
export interface FactoryConfig
```

<a id="interface-hookTimeoutMs"></a>

**`hookTimeoutMs`** · `packages/agent-factory/src/base/config.ts:83-85` · function · ×3 files · ×5 uses

```ts
export function hookTimeoutMs(): number
```

The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests.

<a id="interface-CONFIG_PATH"></a>

**`CONFIG_PATH`** · `packages/agent-factory/src/base/config.ts:236` · constant · ×2 files · ×11 uses

```ts
export const CONFIG_PATH
```

<a id="interface-mergedTreeWithConfigOf"></a>

**`mergedTreeWithConfigOf`** · `packages/agent-factory/src/base/config.ts:243-246` · function · ×2 files · ×4 uses

```ts
export async function mergedTreeWithConfigOf(exec: Exec, repo: string, merged: { tree: string; conflicts: string[] }, side: string): Promise<string>
```

The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a commit)
holds it, absent when `side` has none; every other file keeps its markers.

<a id="interface-parseFactoryYaml"></a>

**`parseFactoryYaml`** · `packages/agent-factory/src/base/config.ts:203-211` · function · ×2 files · ×2 uses

```ts
export function parseFactoryYaml(text: string): FactoryConfig
```

`factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`.

<a id="interface-pathsMatching"></a>

**`pathsMatching`** · `packages/agent-factory/src/base/config.ts:214-217` · function · ×2 files · ×2 uses

```ts
export function pathsMatching(paths: string[], globs: string[]): string[]
```

The paths of `paths` that one of `globs` matches.

<a id="interface-protectedPaths"></a>

**`protectedPaths`** · `packages/agent-factory/src/base/config.ts:220-223` · function · ×2 files · ×2 uses

```ts
export function protectedPaths(paths: string[], globs: string[]): string[]
```

The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs.

<a id="interface-runAfterCreate"></a>

**`runAfterCreate`** · `packages/agent-factory/src/base/config.ts:88-96` · function · ×2 files · ×2 uses

```ts
export async function runAfterCreate(exec: Exec, worktree: string, hooks?: string[][]): Promise<void>
```

Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that fails.

<a id="interface-AppSlots"></a>

**`AppSlots`** · `packages/agent-factory/src/base/config.ts:65-68` · interface · ×1 files · ×2 uses

```ts
export interface AppSlots
```

`command`: the pool's argv, its action and options appended; `apps`: each app's name and description.

<a id="interface-ReviewPreview"></a>

**`ReviewPreview`** · `packages/agent-factory/src/base/config.ts:70-75` · interface · ×1 files · ×4 uses

```ts
export interface ReviewPreview
```

<a id="interface-TaskFiles"></a>

**`TaskFiles`** · `packages/agent-factory/src/base/config.ts:230-234` · interface · ×1 files · ×3 uses

```ts
export interface TaskFiles
```

<a id="interface-parseFactoryConfig"></a>

**`parseFactoryConfig`** · `packages/agent-factory/src/base/config.ts:154-200` · function · ×1 files · ×1 uses

```ts
export function parseFactoryConfig(raw: unknown): FactoryConfig
```

`raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates.

<a id="interface-DEFAULT_PROTECTED"></a>

**`DEFAULT_PROTECTED`** · `packages/agent-factory/src/base/config.ts:80` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_PROTECTED
```

<a id="interface-rolePromptText"></a>

**`rolePromptText`** · `packages/agent-factory/src/base/config.ts:226-228` · function · ×0 files · ×0 uses

```ts
export function rolePromptText(content: string): string
```

A role file's prompt: its text without a leading YAML frontmatter block.
