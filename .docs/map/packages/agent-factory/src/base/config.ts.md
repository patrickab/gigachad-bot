# `packages/agent-factory/src/base/config.ts`

Reads and checks a repository's factory.yaml and its role prompts, the rules a factory task is held to.

A repository tells the factory through `factory.yaml` which checks to run, which paths are protected, what happens around a merge and which settings apply. For a task the rules are read from its base commit, because the working tree is the coder's to edit and must not change the rules the coder is judged by; the settings and the finding categories (what agents may report as a finding) that apply are read from the default branch's tip instead. Because a running wave can outlive its release (the factory code it started with), its processes can set aside keys that release does not know instead of refusing the file.

Consumes:
- `factory.yaml`, `.factory/agents/coder.md` and `.factory/agents/reviewer.md` as committed at a given base
- `factory.yaml` at the tip of the default branch, found by harness-bridge's default-branch rule, for the settings and finding categories
- The strict check of the `settings` section and the paths of its unknown keys, owned by the settings module
- Whether another release than the running code's is `current` (`release-roots.ts`)
- repo-map's rule for which paths are rendered map files

Provides:
- A checked configuration with defaults: a missing or empty file means no hooks and no gates, with push, map rendering and gates at the task merge on and the committed changelog off
- A repository's committed settings and the branch and commit they come from
- A repository's committed finding categories, undefined when it sets none
- The verdict which changed paths are protected
- Running of the `after_create` hooks in a new worktree, stopping at the first failure or timeout
- A lenient reading of committed files, used for task files, hooks, settings and finding categories: in a process that reports ignored keys and whose release is not `current`, unknown keys are dropped and reported
- A strict reading of a file's text, for places that check a file before writing it and for app claims (`pool/app-claims.ts`)

Invariants:
- An unknown key is an error, so a misspelt gate key never passes unnoticed, unless the process registered a place to report to and its release is not `current`
- Invalid values of known keys are refused by every reading
- Rendered map files are protected whatever globs the repository sets
- `merge_gates` falls back to `gates` only when the key is absent; an explicit empty list or `null` means no merge gates
- `null` stands for a key's default where it has one; `review_preview`, `app_slots` and `categories_findings` refuse `null`
- Working trees and other branches never supply settings or finding categories, only the default branch's tip

State:
- Per process: where ignored keys are reported (none at its start) and which reports were already sent

Facts:
- An ignored key may stand for a gate, which then does not run in that process
- Ignored keys are told once per set of names per process, and again after a failed report; the report is not awaited, since a config may be read under the log lock the report waits for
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
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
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
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadTaskFiles`](#interface-loadTaskFiles) | function | ×14 | ×21 | `factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does… | `packages/agent-factory/src/base/config.ts:365-375` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×11 | ×25 |  | `packages/agent-factory/src/base/config.ts:35-83` |
| [`loadSettings`](#interface-loadSettings) | function | ×9 | ×9 | `committedSettings` without its source: what every reader of a repo's settings resolves over. | `packages/agent-factory/src/base/config.ts:412-414` |
| [`hookTimeoutMs`](#interface-hookTimeoutMs) | function | ×3 | ×5 | The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests. | `packages/agent-factory/src/base/config.ts:103-105` |
| [`parseFactoryYaml`](#interface-parseFactoryYaml) | function | ×3 | ×3 | `factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. | `packages/agent-factory/src/base/config.ts:283-285` |
| [`pathsMatching`](#interface-pathsMatching) | function | ×2 | ×2 | The paths of `paths` that one of `globs` matches. | `packages/agent-factory/src/base/config.ts:340-343` |
| [`protectedPaths`](#interface-protectedPaths) | function | ×2 | ×2 | The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs. | `packages/agent-factory/src/base/config.ts:346-349` |
| [`reportIgnoredKeysTo`](#interface-reportIgnoredKeysTo) | function | ×2 | ×3 | Where this process tells which keys of `factory.yaml` it ignores, once per set of keys; null, as at its start: it… | `packages/agent-factory/src/base/config.ts:293-296` |
| [`runAfterCreate`](#interface-runAfterCreate) | function | ×2 | ×2 | Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that… | `packages/agent-factory/src/base/config.ts:108-116` |
| [`AppSlots`](#interface-AppSlots) | interface | ×1 | ×2 | `command`: the pool's argv, its action and options appended; `apps`: each app's name and description. | `packages/agent-factory/src/base/config.ts:86-89` |
| [`KEYS`](#interface-KEYS) | constant | ×1 | ×1 | Every top-level key of `factory.yaml`, once: its schema and its default, which also stands for `null`. Any other key is… | `packages/agent-factory/src/base/config.ts:135-215` |
| [`ReviewPreview`](#interface-ReviewPreview) | interface | ×1 | ×4 |  | `packages/agent-factory/src/base/config.ts:91-96` |
| [`TaskFiles`](#interface-TaskFiles) | interface | ×1 | ×3 |  | `packages/agent-factory/src/base/config.ts:356-360` |
| [`committedFindingCategories`](#interface-committedFindingCategories) | function | ×1 | ×1 | The `categories_findings` of the committed `factory.yaml` (`committedConfig`); undefined when not set. | `packages/agent-factory/src/base/config.ts:407-409` |
| [`committedSettings`](#interface-committedSettings) | function | ×1 | ×1 | The `settings` section of the committed `factory.yaml` (`committedConfig`); `{}` without the file or the section. | `packages/agent-factory/src/base/config.ts:398-404` |
| [`CommittedSettings`](#interface-CommittedSettings) | type | ×0 | ×0 | A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch. | `packages/agent-factory/src/base/config.ts:378` |
| [`DEFAULT_PROTECTED`](#interface-DEFAULT_PROTECTED) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/config.ts:100` |
| [`parseFactoryConfig`](#interface-parseFactoryConfig) | function | ×0 | ×0 | `raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates. | `packages/agent-factory/src/base/config.ts:259-272` |
| [`readFactoryConfig`](#interface-readFactoryConfig) | function | ×0 | ×0 | A committed `factory.yaml` as this process acts on it: checked as by `parseFactoryConfig`, except that a process which… | `packages/agent-factory/src/base/config.ts:323-332` |
| [`readFactoryYaml`](#interface-readFactoryYaml) | function | ×0 | ×0 | Committed `factory.yaml` text as `readFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. | `packages/agent-factory/src/base/config.ts:335-337` |
| [`rolePromptText`](#interface-rolePromptText) | function | ×0 | ×0 | A role file's prompt: its text without a leading YAML frontmatter block. | `packages/agent-factory/src/base/config.ts:352-354` |

<a id="interface-loadTaskFiles"></a>

**`loadTaskFiles`** · `packages/agent-factory/src/base/config.ts:365-375` · function · ×14 files · ×21 uses

```ts
export async function loadTaskFiles(exec: Exec, root: string, base: string): Promise<TaskFiles>
```

`factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does not parse.

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `packages/agent-factory/src/base/config.ts:35-83` · interface · ×11 files · ×25 uses

```ts
export interface FactoryConfig
```

<a id="interface-loadSettings"></a>

**`loadSettings`** · `packages/agent-factory/src/base/config.ts:412-414` · function · ×9 files · ×9 uses

```ts
export async function loadSettings(repo: string): Promise<StoredSettings>
```

`committedSettings` without its source: what every reader of a repo's settings resolves over.

<a id="interface-hookTimeoutMs"></a>

**`hookTimeoutMs`** · `packages/agent-factory/src/base/config.ts:103-105` · function · ×3 files · ×5 uses

```ts
export function hookTimeoutMs(): number
```

The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests.

<a id="interface-parseFactoryYaml"></a>

**`parseFactoryYaml`** · `packages/agent-factory/src/base/config.ts:283-285` · function · ×3 files · ×3 uses

```ts
export function parseFactoryYaml(text: string): FactoryConfig
```

`factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`.

<a id="interface-pathsMatching"></a>

**`pathsMatching`** · `packages/agent-factory/src/base/config.ts:340-343` · function · ×2 files · ×2 uses

```ts
export function pathsMatching(paths: string[], globs: string[]): string[]
```

The paths of `paths` that one of `globs` matches.

<a id="interface-protectedPaths"></a>

**`protectedPaths`** · `packages/agent-factory/src/base/config.ts:346-349` · function · ×2 files · ×2 uses

```ts
export function protectedPaths(paths: string[], globs: string[]): string[]
```

The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs.

<a id="interface-reportIgnoredKeysTo"></a>

**`reportIgnoredKeysTo`** · `packages/agent-factory/src/base/config.ts:293-296` · function · ×2 files · ×3 uses

```ts
export function reportIgnoredKeysTo(report: IgnoredKeysReport | null): void
```

Where this process tells which keys of `factory.yaml` it ignores, once per set of keys; null, as at its start: it ignores none and refuses the file.

<a id="interface-runAfterCreate"></a>

**`runAfterCreate`** · `packages/agent-factory/src/base/config.ts:108-116` · function · ×2 files · ×2 uses

```ts
export async function runAfterCreate(exec: Exec, worktree: string, hooks?: string[][]): Promise<void>
```

Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that fails.

<a id="interface-AppSlots"></a>

**`AppSlots`** · `packages/agent-factory/src/base/config.ts:86-89` · interface · ×1 files · ×2 uses

```ts
export interface AppSlots
```

`command`: the pool's argv, its action and options appended; `apps`: each app's name and description.

<a id="interface-KEYS"></a>

**`KEYS`** · `packages/agent-factory/src/base/config.ts:135-215` · constant · ×1 files · ×1 uses

```ts
export const KEYS: Record<string, { schema: Schema; default?: unknown; form: FormFields }>
```

Every top-level key of `factory.yaml`, once: its schema and its default, which also stands for `null`. Any other key
is an error (a misspelt `task_gates` must not pass unnoticed), but for `readFactoryConfig` in a reporting process of an older release.

<a id="interface-ReviewPreview"></a>

**`ReviewPreview`** · `packages/agent-factory/src/base/config.ts:91-96` · interface · ×1 files · ×4 uses

```ts
export interface ReviewPreview
```

<a id="interface-TaskFiles"></a>

**`TaskFiles`** · `packages/agent-factory/src/base/config.ts:356-360` · interface · ×1 files · ×3 uses

```ts
export interface TaskFiles
```

<a id="interface-committedFindingCategories"></a>

**`committedFindingCategories`** · `packages/agent-factory/src/base/config.ts:407-409` · function · ×1 files · ×1 uses

```ts
export async function committedFindingCategories(repo: string): Promise<FindingCategories | undefined>
```

The `categories_findings` of the committed `factory.yaml` (`committedConfig`); undefined when not set.

<a id="interface-committedSettings"></a>

**`committedSettings`** · `packages/agent-factory/src/base/config.ts:398-404` · function · ×1 files · ×1 uses

```ts
export async function committedSettings(repo: string): Promise<CommittedSettings>
```

The `settings` section of the committed `factory.yaml` (`committedConfig`); `{}` without the file or the section.

<a id="interface-CommittedSettings"></a>

**`CommittedSettings`** · `packages/agent-factory/src/base/config.ts:378` · type · ×0 files · ×0 uses

```ts
export type CommittedSettings
```

A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch.

<a id="interface-DEFAULT_PROTECTED"></a>

**`DEFAULT_PROTECTED`** · `packages/agent-factory/src/base/config.ts:100` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_PROTECTED
```

<a id="interface-parseFactoryConfig"></a>

**`parseFactoryConfig`** · `packages/agent-factory/src/base/config.ts:259-272` · function · ×0 files · ×0 uses

```ts
export function parseFactoryConfig(raw: unknown): FactoryConfig
```

`raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates.

<a id="interface-readFactoryConfig"></a>

**`readFactoryConfig`** · `packages/agent-factory/src/base/config.ts:323-332` · function · ×0 files · ×0 uses

```ts
export function readFactoryConfig(raw: unknown): { document: unknown; config: FactoryConfig }
```

A committed `factory.yaml` as this process acts on it: checked as by `parseFactoryConfig`, except that a process which
reports ignored keys and whose release is not the current one sets aside those it does not know. `document`: `raw` without them.

<a id="interface-readFactoryYaml"></a>

**`readFactoryYaml`** · `packages/agent-factory/src/base/config.ts:335-337` · function · ×0 files · ×0 uses

```ts
export function readFactoryYaml(text: string): FactoryConfig
```

Committed `factory.yaml` text as `readFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`.

<a id="interface-rolePromptText"></a>

**`rolePromptText`** · `packages/agent-factory/src/base/config.ts:352-354` · function · ×0 files · ×0 uses

```ts
export function rolePromptText(content: string): string
```

A role file's prompt: its text without a leading YAML frontmatter block.
