# `packages/agent-factory/src/base/release-roots.ts`

Which release of the factory runs: the release links and the factory roots runners start from.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`currentFactoryRoot`](#interface-currentFactoryRoot) | function | ×8 | ×11 | The factory root of the current release, also when its folder is gone (the start then fails naming it); without a… | `packages/agent-factory/src/base/release-roots.ts:28-33` |
| [`ownFactoryRoot`](#interface-ownFactoryRoot) | constant | ×7 | ×11 | The factory root of the running code. | `packages/agent-factory/src/base/release-roots.ts:25` |
| [`linkedCommit`](#interface-linkedCommit) | function | ×2 | ×6 | The commit the link `name` (`current`, `previous`) points at, null without one. | `packages/agent-factory/src/base/release-roots.ts:20-22` |
| [`taskFactoryRoot`](#interface-taskFactoryRoot) | function | ×2 | ×3 | The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's. | `packages/agent-factory/src/base/release-roots.ts:36-39` |
| [`WAVE_RUNNER_ENTRY`](#interface-WAVE_RUNNER_ENTRY) | constant | ×1 | ×1 | The entry of a wave's runner below its factory root. | `packages/agent-factory/src/base/release-roots.ts:42` |
| [`linkTarget`](#interface-linkTarget) | constant | ×1 | ×3 | What the link `name` (`current`, `previous`) points at, relative to the releases folder: `&lt;commit>` or… | `packages/agent-factory/src/base/release-roots.ts:17` |

<a id="interface-currentFactoryRoot"></a>

**`currentFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:28-33` · function · ×8 files · ×11 uses

```ts
export async function currentFactoryRoot(): Promise<string>
```

The factory root of the current release, also when its folder is gone (the start then fails naming it); without a `current` link the running code's.

<a id="interface-ownFactoryRoot"></a>

**`ownFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:25` · constant · ×7 files · ×11 uses

```ts
export const ownFactoryRoot: string
```

The factory root of the running code.

<a id="interface-linkedCommit"></a>

**`linkedCommit`** · `packages/agent-factory/src/base/release-roots.ts:20-22` · function · ×2 files · ×6 uses

```ts
export async function linkedCommit(name: string): Promise<string | null>
```

The commit the link `name` (`current`, `previous`) points at, null without one.

<a id="interface-taskFactoryRoot"></a>

**`taskFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:36-39` · function · ×2 files · ×3 uses

```ts
export async function taskFactoryRoot(wave: string | null): Promise<string>
```

The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's.

<a id="interface-WAVE_RUNNER_ENTRY"></a>

**`WAVE_RUNNER_ENTRY`** · `packages/agent-factory/src/base/release-roots.ts:42` · constant · ×1 files · ×1 uses

```ts
export const WAVE_RUNNER_ENTRY
```

The entry of a wave's runner below its factory root.

<a id="interface-linkTarget"></a>

**`linkTarget`** · `packages/agent-factory/src/base/release-roots.ts:17` · constant · ×1 files · ×3 uses

```ts
export const linkTarget
```

What the link `name` (`current`, `previous`) points at, relative to the releases folder: `<commit>` or `<commit>/<package dir>`.
