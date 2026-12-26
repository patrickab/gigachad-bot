# `packages/agent-factory/src/base/config.ts`

Reads and checks a repository's factory.yaml and its role prompts, the rules a factory task is held to.

A repository tells the factory through `factory.yaml` which checks to run, which paths are protected, what happens around a merge and which settings apply. For a task the rules are read from its base commit, because the working tree is the coder's to edit and must not change the rules the coder is judged by; the settings and the finding categories (what agents may report as a finding) that apply are read from the default branch's tip instead.

Consumes:
- `factory.yaml`, `.factory/agents/coder.md` and `.factory/agents/reviewer.md` as committed at a given base
- `factory.yaml` at the tip of the default branch, found by harness-bridge's default-branch rule, for the settings and finding categories
- The strict check of the `settings` section, owned by the settings module
- repo-map's rule for which paths are rendered map files

Provides:
- A checked configuration with defaults: a missing or empty file means no hooks and no gates, with push, map rendering and gates at the task merge on and the committed changelog off
- A repository's committed settings and the branch and commit they come from
- A repository's committed finding categories, undefined when it sets none
- The verdict which changed paths are protected
- Running of the `after_create` hooks in a new worktree, stopping at the first failure or timeout
- The tree of a conflicting merge with `factory.yaml` whole from one side, for commits that hold conflict markers

Invariants:
- An unknown top-level, `hooks` or `review_preview` key is an error, so a misspelt gate key never passes unnoticed
- Rendered map files are protected whatever globs the repository sets
- `merge_gates` falls back to `gates` only when the key is absent; an explicit empty list or `null` means no merge gates
- `null` stands for a key's default where it has one; `review_preview`, `app_slots` and `categories_findings` refuse `null`
- A commit with conflict markers must take its tree from here: markers in `factory.yaml` make every reader of the file refuse it
- Working trees and other branches never supply settings or finding categories, only the default branch's tip

Facts:
- A top-level key is declared once in the `KEYS` table with schema and default; its type goes into `Declared`, and rules between keys are code
- A wrong committed `factory.yaml` on the default branch makes reading settings or finding categories throw `invalid`
- Argv parts of hooks and gates are checked by a `not` schema because `num()` refuses `.nan` and `.inf`, which are accepted
- `preview` belongs to the backend and is accepted unchecked; only app names and descriptions are read from it, and only when `app_slots` is set
- `after_create` hooks come from the worktree's file on disk unless the caller passes them: a gate proof passes those of the commit it proves

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/central/central-test-kit.ts`](../central/central-test-kit.ts.md)
- [`packages/agent-factory/src/central/land.ts`](../central/land.ts.md)
- [`packages/agent-factory/src/central/proof.ts`](../central/proof.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](../task/after-merge.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](../task/pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadTaskFiles`](#interface-loadTaskFiles) | function | ×13 | ×20 | `factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does… | `packages/agent-factory/src/base/config.ts:253-263` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×10 | ×20 |  | `packages/agent-factory/src/base/config.ts:31-75` |
| [`loadSettings`](#interface-loadSettings) | function | ×8 | ×8 | `committedSettings` without its source: what every reader of a repo's settings resolves over. | `packages/agent-factory/src/base/config.ts:301-303` |
| [`hookTimeoutMs`](#interface-hookTimeoutMs) | function | ×3 | ×5 | The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests. | `packages/agent-factory/src/base/config.ts:95-97` |
| [`CONFIG_PATH`](#interface-CONFIG_PATH) | constant | ×2 | ×11 |  | `packages/agent-factory/src/base/config.ts:240` |
| [`mergedTreeWithConfigOf`](#interface-mergedTreeWithConfigOf) | function | ×2 | ×4 | The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a… | `packages/agent-factory/src/base/config.ts:247-250` |
| [`parseFactoryYaml`](#interface-parseFactoryYaml) | function | ×2 | ×2 | `factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. | `packages/agent-factory/src/base/config.ts:207-215` |
| [`pathsMatching`](#interface-pathsMatching) | function | ×2 | ×2 | The paths of `paths` that one of `globs` matches. | `packages/agent-factory/src/base/config.ts:218-221` |
| [`protectedPaths`](#interface-protectedPaths) | function | ×2 | ×2 | The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs. | `packages/agent-factory/src/base/config.ts:224-227` |
| [`runAfterCreate`](#interface-runAfterCreate) | function | ×2 | ×2 | Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that… | `packages/agent-factory/src/base/config.ts:100-108` |
| [`AppSlots`](#interface-AppSlots) | interface | ×1 | ×2 | `command`: the pool's argv, its action and options appended; `apps`: each app's name and description. | `packages/agent-factory/src/base/config.ts:78-81` |
| [`ReviewPreview`](#interface-ReviewPreview) | interface | ×1 | ×4 |  | `packages/agent-factory/src/base/config.ts:83-88` |
| [`TaskFiles`](#interface-TaskFiles) | interface | ×1 | ×3 |  | `packages/agent-factory/src/base/config.ts:234-238` |
| [`committedFindingCategories`](#interface-committedFindingCategories) | function | ×1 | ×1 | The `categories_findings` of the committed `factory.yaml` (`committedConfig`); undefined when not set. | `packages/agent-factory/src/base/config.ts:296-298` |
| [`committedSettings`](#interface-committedSettings) | function | ×1 | ×1 | The `settings` section of the committed `factory.yaml` (`committedConfig`); `{}` without the file or the section. | `packages/agent-factory/src/base/config.ts:287-293` |
| [`CommittedSettings`](#interface-CommittedSettings) | type | ×0 | ×0 | A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch. | `packages/agent-factory/src/base/config.ts:266` |
| [`DEFAULT_PROTECTED`](#interface-DEFAULT_PROTECTED) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/config.ts:92` |
| [`parseFactoryConfig`](#interface-parseFactoryConfig) | function | ×0 | ×0 | `raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates. | `packages/agent-factory/src/base/config.ts:191-204` |
| [`rolePromptText`](#interface-rolePromptText) | function | ×0 | ×0 | A role file's prompt: its text without a leading YAML frontmatter block. | `packages/agent-factory/src/base/config.ts:230-232` |

<a id="interface-loadTaskFiles"></a>

**`loadTaskFiles`** · `packages/agent-factory/src/base/config.ts:253-263` · function · ×13 files · ×20 uses

```ts
export async function loadTaskFiles(exec: Exec, root: string, base: string): Promise<TaskFiles>
```

`factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does not parse.

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `packages/agent-factory/src/base/config.ts:31-75` · interface · ×10 files · ×20 uses

```ts
export interface FactoryConfig
```

<a id="interface-loadSettings"></a>

**`loadSettings`** · `packages/agent-factory/src/base/config.ts:301-303` · function · ×8 files · ×8 uses

```ts
export async function loadSettings(repo: string): Promise<StoredSettings>
```

`committedSettings` without its source: what every reader of a repo's settings resolves over.

<a id="interface-hookTimeoutMs"></a>

**`hookTimeoutMs`** · `packages/agent-factory/src/base/config.ts:95-97` · function · ×3 files · ×5 uses

```ts
export function hookTimeoutMs(): number
```

The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests.

<a id="interface-CONFIG_PATH"></a>

**`CONFIG_PATH`** · `packages/agent-factory/src/base/config.ts:240` · constant · ×2 files · ×11 uses

```ts
export const CONFIG_PATH
```

<a id="interface-mergedTreeWithConfigOf"></a>

**`mergedTreeWithConfigOf`** · `packages/agent-factory/src/base/config.ts:247-250` · function · ×2 files · ×4 uses

```ts
export async function mergedTreeWithConfigOf(exec: Exec, repo: string, merged: { tree: string; conflicts: string[] }, side: string): Promise<string>
```

The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a commit)
holds it, absent when `side` has none; every other file keeps its markers.

<a id="interface-parseFactoryYaml"></a>

**`parseFactoryYaml`** · `packages/agent-factory/src/base/config.ts:207-215` · function · ×2 files · ×2 uses

```ts
export function parseFactoryYaml(text: string): FactoryConfig
```

`factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`.

<a id="interface-pathsMatching"></a>

**`pathsMatching`** · `packages/agent-factory/src/base/config.ts:218-221` · function · ×2 files · ×2 uses

```ts
export function pathsMatching(paths: string[], globs: string[]): string[]
```

The paths of `paths` that one of `globs` matches.

<a id="interface-protectedPaths"></a>

**`protectedPaths`** · `packages/agent-factory/src/base/config.ts:224-227` · function · ×2 files · ×2 uses

```ts
export function protectedPaths(paths: string[], globs: string[]): string[]
```

The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs.

<a id="interface-runAfterCreate"></a>

**`runAfterCreate`** · `packages/agent-factory/src/base/config.ts:100-108` · function · ×2 files · ×2 uses

```ts
export async function runAfterCreate(exec: Exec, worktree: string, hooks?: string[][]): Promise<void>
```

Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that fails.

<a id="interface-AppSlots"></a>

**`AppSlots`** · `packages/agent-factory/src/base/config.ts:78-81` · interface · ×1 files · ×2 uses

```ts
export interface AppSlots
```

`command`: the pool's argv, its action and options appended; `apps`: each app's name and description.

<a id="interface-ReviewPreview"></a>

**`ReviewPreview`** · `packages/agent-factory/src/base/config.ts:83-88` · interface · ×1 files · ×4 uses

```ts
export interface ReviewPreview
```

<a id="interface-TaskFiles"></a>

**`TaskFiles`** · `packages/agent-factory/src/base/config.ts:234-238` · interface · ×1 files · ×3 uses

```ts
export interface TaskFiles
```

<a id="interface-committedFindingCategories"></a>

**`committedFindingCategories`** · `packages/agent-factory/src/base/config.ts:296-298` · function · ×1 files · ×1 uses

```ts
export async function committedFindingCategories(repo: string): Promise<FindingCategories | undefined>
```

The `categories_findings` of the committed `factory.yaml` (`committedConfig`); undefined when not set.

<a id="interface-committedSettings"></a>

**`committedSettings`** · `packages/agent-factory/src/base/config.ts:287-293` · function · ×1 files · ×1 uses

```ts
export async function committedSettings(repo: string): Promise<CommittedSettings>
```

The `settings` section of the committed `factory.yaml` (`committedConfig`); `{}` without the file or the section.

<a id="interface-CommittedSettings"></a>

**`CommittedSettings`** · `packages/agent-factory/src/base/config.ts:266` · type · ×0 files · ×0 uses

```ts
export type CommittedSettings
```

A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch.

<a id="interface-DEFAULT_PROTECTED"></a>

**`DEFAULT_PROTECTED`** · `packages/agent-factory/src/base/config.ts:92` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_PROTECTED
```

<a id="interface-parseFactoryConfig"></a>

**`parseFactoryConfig`** · `packages/agent-factory/src/base/config.ts:191-204` · function · ×0 files · ×0 uses

```ts
export function parseFactoryConfig(raw: unknown): FactoryConfig
```

`raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates.

<a id="interface-rolePromptText"></a>

**`rolePromptText`** · `packages/agent-factory/src/base/config.ts:230-232` · function · ×0 files · ×0 uses

```ts
export function rolePromptText(content: string): string
```

A role file's prompt: its text without a leading YAML frontmatter block.
