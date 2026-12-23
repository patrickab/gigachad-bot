# `packages/agent-factory/src/base/config.ts`

The repo's side of a factory task: `factory.yaml` and the role prompts `.factory/agents/<role>.md`, as the task's base…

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
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](../task/pipeline.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadTaskFiles`](#interface-loadTaskFiles) | function | ×11 | ×15 | `factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does… | `packages/agent-factory/src/base/config.ts:221-231` |
| [`FactoryConfig`](#interface-FactoryConfig) | interface | ×5 | ×10 |  | `packages/agent-factory/src/base/config.ts:18-55` |
| [`hookTimeoutMs`](#interface-hookTimeoutMs) | function | ×2 | ×3 | The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests. | `packages/agent-factory/src/base/config.ts:76-78` |
| [`parseFactoryYaml`](#interface-parseFactoryYaml) | function | ×2 | ×2 | `factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. | `packages/agent-factory/src/base/config.ts:190-198` |
| [`runAfterCreate`](#interface-runAfterCreate) | function | ×2 | ×2 | Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that… | `packages/agent-factory/src/base/config.ts:81-89` |
| [`AppSlots`](#interface-AppSlots) | interface | ×1 | ×2 | `command`: the pool's argv, its action and options appended; `apps`: each app's name and description. | `packages/agent-factory/src/base/config.ts:58-61` |
| [`ReviewPreview`](#interface-ReviewPreview) | interface | ×1 | ×4 |  | `packages/agent-factory/src/base/config.ts:63-68` |
| [`TaskFiles`](#interface-TaskFiles) | interface | ×1 | ×3 |  | `packages/agent-factory/src/base/config.ts:211-215` |
| [`parseFactoryConfig`](#interface-parseFactoryConfig) | function | ×1 | ×1 | `raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates. | `packages/agent-factory/src/base/config.ts:147-187` |
| [`protectedPaths`](#interface-protectedPaths) | function | ×1 | ×1 | The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs. | `packages/agent-factory/src/base/config.ts:201-204` |
| [`DEFAULT_PROTECTED`](#interface-DEFAULT_PROTECTED) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/config.ts:73` |
| [`rolePromptText`](#interface-rolePromptText) | function | ×0 | ×0 | A role file's prompt: its text without a leading YAML frontmatter block. | `packages/agent-factory/src/base/config.ts:207-209` |

<a id="interface-loadTaskFiles"></a>

**`loadTaskFiles`** · `packages/agent-factory/src/base/config.ts:221-231` · function · ×11 files · ×15 uses

```ts
export async function loadTaskFiles(exec: Exec, root: string, base: string): Promise<TaskFiles>
```

`factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does not parse.

<a id="interface-FactoryConfig"></a>

**`FactoryConfig`** · `packages/agent-factory/src/base/config.ts:18-55` · interface · ×5 files · ×10 uses

```ts
export interface FactoryConfig
```

<a id="interface-hookTimeoutMs"></a>

**`hookTimeoutMs`** · `packages/agent-factory/src/base/config.ts:76-78` · function · ×2 files · ×3 uses

```ts
export function hookTimeoutMs(): number
```

The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests.

<a id="interface-parseFactoryYaml"></a>

**`parseFactoryYaml`** · `packages/agent-factory/src/base/config.ts:190-198` · function · ×2 files · ×2 uses

```ts
export function parseFactoryYaml(text: string): FactoryConfig
```

`factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`.

<a id="interface-runAfterCreate"></a>

**`runAfterCreate`** · `packages/agent-factory/src/base/config.ts:81-89` · function · ×2 files · ×2 uses

```ts
export async function runAfterCreate(exec: Exec, worktree: string, hooks?: string[][]): Promise<void>
```

Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that fails.

<a id="interface-AppSlots"></a>

**`AppSlots`** · `packages/agent-factory/src/base/config.ts:58-61` · interface · ×1 files · ×2 uses

```ts
export interface AppSlots
```

`command`: the pool's argv, its action and options appended; `apps`: each app's name and description.

<a id="interface-ReviewPreview"></a>

**`ReviewPreview`** · `packages/agent-factory/src/base/config.ts:63-68` · interface · ×1 files · ×4 uses

```ts
export interface ReviewPreview
```

<a id="interface-TaskFiles"></a>

**`TaskFiles`** · `packages/agent-factory/src/base/config.ts:211-215` · interface · ×1 files · ×3 uses

```ts
export interface TaskFiles
```

<a id="interface-parseFactoryConfig"></a>

**`parseFactoryConfig`** · `packages/agent-factory/src/base/config.ts:147-187` · function · ×1 files · ×1 uses

```ts
export function parseFactoryConfig(raw: unknown): FactoryConfig
```

`raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates.

<a id="interface-protectedPaths"></a>

**`protectedPaths`** · `packages/agent-factory/src/base/config.ts:201-204` · function · ×1 files · ×1 uses

```ts
export function protectedPaths(paths: string[], globs: string[]): string[]
```

The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs.

<a id="interface-DEFAULT_PROTECTED"></a>

**`DEFAULT_PROTECTED`** · `packages/agent-factory/src/base/config.ts:73` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_PROTECTED
```

<a id="interface-rolePromptText"></a>

**`rolePromptText`** · `packages/agent-factory/src/base/config.ts:207-209` · function · ×0 files · ×0 uses

```ts
export function rolePromptText(content: string): string
```

A role file's prompt: its text without a leading YAML frontmatter block.
