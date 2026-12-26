# `packages/agent-factory/src/base/release-roots.ts`

Which release of the factory runs: the release links, the factory roots runners start from, the release that holds a…

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-planner.ts`](../actions/actions-planner.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](base-test-kit.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/base/release-users.ts`](release-users.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`currentFactoryRoot`](#interface-currentFactoryRoot) | function | ×10 | ×14 | The factory root of the current release, also when its folder is gone (the start then fails naming it); without a… | `packages/agent-factory/src/base/release-roots.ts:58-63` |
| [`ownFactoryRoot`](#interface-ownFactoryRoot) | constant | ×8 | ×12 | The factory root of the running code. | `packages/agent-factory/src/base/release-roots.ts:55` |
| [`releaseOfPath`](#interface-releaseOfPath) | function | ×3 | ×3 | The commit of the release that holds `path`, null for a path outside every release. | `packages/agent-factory/src/base/release-roots.ts:27-29` |
| [`taskFactoryRoot`](#interface-taskFactoryRoot) | function | ×3 | ×4 | The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's. | `packages/agent-factory/src/base/release-roots.ts:66-69` |
| [`commitsBehindRelease`](#interface-commitsBehindRelease) | function | ×2 | ×2 | The commits of `head` that the release `current` lacks and that touch what the factory in `packageDir` runs on, newest… | `packages/agent-factory/src/base/release-roots.ts:43-52` |
| [`linkedCommit`](#interface-linkedCommit) | function | ×2 | ×6 | The commit the link `name` (`current`, `previous`) points at, null without one. | `packages/agent-factory/src/base/release-roots.ts:35-37` |
| [`RELEASE_NAME`](#interface-RELEASE_NAME) | constant | ×1 | ×1 | The folder name of a release: its full commit. | `packages/agent-factory/src/base/release-roots.ts:23` |
| [`WAVE_RUNNER_ENTRY`](#interface-WAVE_RUNNER_ENTRY) | constant | ×1 | ×1 | The entry of a wave's runner below its factory root. | `packages/agent-factory/src/base/release-roots.ts:72` |
| [`linkTarget`](#interface-linkTarget) | constant | ×1 | ×3 | What the link `name` (`current`, `previous`) points at, relative to the releases folder: `&lt;commit>` or… | `packages/agent-factory/src/base/release-roots.ts:32` |

<a id="interface-currentFactoryRoot"></a>

**`currentFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:58-63` · function · ×10 files · ×14 uses

```ts
export async function currentFactoryRoot(): Promise<string>
```

The factory root of the current release, also when its folder is gone (the start then fails naming it); without a `current` link the running code's.

<a id="interface-ownFactoryRoot"></a>

**`ownFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:55` · constant · ×8 files · ×12 uses

```ts
export const ownFactoryRoot: string
```

The factory root of the running code.

<a id="interface-releaseOfPath"></a>

**`releaseOfPath`** · `packages/agent-factory/src/base/release-roots.ts:27-29` · function · ×3 files · ×3 uses

```ts
export function releaseOfPath(path: string): string | null
```

The commit of the release that holds `path`, null for a path outside every release.

<a id="interface-taskFactoryRoot"></a>

**`taskFactoryRoot`** · `packages/agent-factory/src/base/release-roots.ts:66-69` · function · ×3 files · ×4 uses

```ts
export async function taskFactoryRoot(wave: string | null): Promise<string>
```

The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's.

<a id="interface-commitsBehindRelease"></a>

**`commitsBehindRelease`** · `packages/agent-factory/src/base/release-roots.ts:43-52` · function · ×2 files · ×2 uses

```ts
export async function commitsBehindRelease(repo: string, current: string | null, head: string, packageDir: string): Promise<{ hash: string; subject: string }[]>
```

The commits of `head` that the release `current` lacks and that touch what the factory in `packageDir` runs on, newest
first; without a release, all of `head`'s.

<a id="interface-linkedCommit"></a>

**`linkedCommit`** · `packages/agent-factory/src/base/release-roots.ts:35-37` · function · ×2 files · ×6 uses

```ts
export async function linkedCommit(name: string): Promise<string | null>
```

The commit the link `name` (`current`, `previous`) points at, null without one.

<a id="interface-RELEASE_NAME"></a>

**`RELEASE_NAME`** · `packages/agent-factory/src/base/release-roots.ts:23` · constant · ×1 files · ×1 uses

```ts
export const RELEASE_NAME
```

The folder name of a release: its full commit.

<a id="interface-WAVE_RUNNER_ENTRY"></a>

**`WAVE_RUNNER_ENTRY`** · `packages/agent-factory/src/base/release-roots.ts:72` · constant · ×1 files · ×1 uses

```ts
export const WAVE_RUNNER_ENTRY
```

The entry of a wave's runner below its factory root.

<a id="interface-linkTarget"></a>

**`linkTarget`** · `packages/agent-factory/src/base/release-roots.ts:32` · constant · ×1 files · ×3 uses

```ts
export const linkTarget
```

What the link `name` (`current`, `previous`) points at, relative to the releases folder: `<commit>` or `<commit>/<package dir>`.
