# `packages/agent-factory/src/base/dependency-checkouts.ts`

Cross-repository dependencies of a plan wave as read-only shared checkouts, linked into every directory where the…

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`linkDependencies`](#interface-linkDependencies) | function | ×3 | ×3 | Makes `&lt;dir>/.deps/` hold exactly a link per dependency to its shared read-only checkout of `plan` (the plan name),… | `packages/agent-factory/src/base/dependency-checkouts.ts:28-37` |
| [`removePlanCheckouts`](#interface-removePlanCheckouts) | function | ×1 | ×1 | Removes every shared checkout of `plan` (git worktree remove in its repository, then the folder). | `packages/agent-factory/src/base/dependency-checkouts.ts:40-51` |

<a id="interface-linkDependencies"></a>

**`linkDependencies`** · `packages/agent-factory/src/base/dependency-checkouts.ts:28-37` · function · ×3 files · ×3 uses

```ts
export async function linkDependencies(dir: string, plan: string, dependencies: readonly WaveDependency[]): Promise<void>
```

Makes `<dir>/.deps/` hold exactly a link per dependency to its shared read-only checkout of `plan` (the plan name), creating checkouts that are missing.

<a id="interface-removePlanCheckouts"></a>

**`removePlanCheckouts`** · `packages/agent-factory/src/base/dependency-checkouts.ts:40-51` · function · ×1 files · ×1 uses

```ts
export async function removePlanCheckouts(plan: string): Promise<void>
```

Removes every shared checkout of `plan` (git worktree remove in its repository, then the folder).
