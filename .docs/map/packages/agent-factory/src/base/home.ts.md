# `packages/agent-factory/src/base/home.ts`

Says where the factory keeps its state on this machine and records which repositories are registered with it.

The factory home is a `factory` folder in Pi's agent directory; several areas build their folder, lock and log paths on it.

Consumes:
- Pi's agent directory as harness-bridge resolves it

Provides:
- The factory home with its links followed, and an environment pointing at the user's agent dir instead of a launched session's
- Paths of releases, waves, wave logs and locks, message marker files and a repository's sessions folder name
- Registering a repository and listing the registered ones

Invariants:
- It imports neither the settings nor the lock module: both build on these paths
- Wave and message paths live here because release-roots and every Pi session's notifier need them without loading most of the factory

State:
- One empty file per repository under `<factory home>/repos`, named after its URI-encoded path; its existence is the registration

Facts:
- A launched session has its own agent dir whose `factory` links to the user's; the link is followed because a socket below the long path exceeds the unix limit
- That launched dir is removed with its launch folder, so only one link is followed when restoring the user's dir

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`factory/preview_sample_plan.ts`](../../../../factory/preview_sample_plan.ts.md)
- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](base-test-kit.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](engine.ts.md)
- [`packages/agent-factory/src/base/job.ts`](job.ts.md)
- [`packages/agent-factory/src/base/landed-commits.ts`](landed-commits.ts.md)
- [`packages/agent-factory/src/base/models.ts`](models.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/base/release-users.ts`](release-users.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](../notify/notified.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](../pool/core-sizes.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/gate-progress.ts`](../task/gate-progress.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/stand-in-runners-test-kit.ts`](../wave/stand-in-runners-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-records.ts`](../workspace/workspace-records.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryHome`](#interface-factoryHome) | function | ×47 | ×58 | The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of… | `packages/agent-factory/src/base/home.ts:21-24` |
| [`waveLockPath`](#interface-waveLockPath) | function | ×7 | ×16 | The wave runner's lock: whoever holds it is the wave's one runner. | `packages/agent-factory/src/base/home.ts:64-66` |
| [`registerRepo`](#interface-registerRepo) | function | ×5 | ×5 | Registers `repo` (a primary checkout): its registration file, empty. | `packages/agent-factory/src/base/home.ts:83-85` |
| [`registeredRepos`](#interface-registeredRepos) | function | ×5 | ×8 | The registered repositories, sorted. | `packages/agent-factory/src/base/home.ts:88-93` |
| [`releasesDir`](#interface-releasesDir) | function | ×5 | ×20 | The factory's releases (`src/release.ts`): its link `current` names the commit every runner and Pi's plugin run. | `packages/agent-factory/src/base/home.ts:41-43` |
| [`repoDirName`](#interface-repoDirName) | function | ×5 | ×5 | Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it. | `packages/agent-factory/src/base/home.ts:69-71` |
| [`wavePath`](#interface-wavePath) | function | ×5 | ×13 | The wave's log, behind the link `&lt;wavesDir>/&lt;id>` to its home. | `packages/agent-factory/src/base/home.ts:51-53` |
| [`wavesDir`](#interface-wavesDir) | function | ×4 | ×18 | What runs of every wave: the links to the waves' homes, their runners' logs and locks, their markers. | `packages/agent-factory/src/base/home.ts:46-48` |
| [`messageMarksDir`](#interface-messageMarksDir) | function | ×3 | ×3 | Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers. | `packages/agent-factory/src/base/home.ts:56-58` |
| [`messageMark`](#interface-messageMark) | constant | ×2 | ×2 | The name of the session's marker in `messageMarksDir`. | `packages/agent-factory/src/base/home.ts:61` |
| [`withUserAgentDir`](#interface-withUserAgentDir) | function | ×1 | ×1 | `env` with the user's agent dir in place of a launched session's, which is removed with its launch folder: such a one… | `packages/agent-factory/src/base/home.ts:30-38` |

<a id="interface-factoryHome"></a>

**`factoryHome`** · `packages/agent-factory/src/base/home.ts:21-24` · function · ×47 files · ×58 uses

```ts
export function factoryHome(): string
```

The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of
its own whose `factory` links to the user's, and below that long path a socket exceeds the unix limit.

<a id="interface-waveLockPath"></a>

**`waveLockPath`** · `packages/agent-factory/src/base/home.ts:64-66` · function · ×7 files · ×16 uses

```ts
export function waveLockPath(id: string): string
```

The wave runner's lock: whoever holds it is the wave's one runner.

<a id="interface-registerRepo"></a>

**`registerRepo`** · `packages/agent-factory/src/base/home.ts:83-85` · function · ×5 files · ×5 uses

```ts
export async function registerRepo(repo: string): Promise<void>
```

Registers `repo` (a primary checkout): its registration file, empty.

<a id="interface-registeredRepos"></a>

**`registeredRepos`** · `packages/agent-factory/src/base/home.ts:88-93` · function · ×5 files · ×8 uses

```ts
export async function registeredRepos(): Promise<string[]>
```

The registered repositories, sorted.

<a id="interface-releasesDir"></a>

**`releasesDir`** · `packages/agent-factory/src/base/home.ts:41-43` · function · ×5 files · ×20 uses

```ts
export function releasesDir(): string
```

The factory's releases (`src/release.ts`): its link `current` names the commit every runner and Pi's plugin run.

<a id="interface-repoDirName"></a>

**`repoDirName`** · `packages/agent-factory/src/base/home.ts:69-71` · function · ×5 files · ×5 uses

```ts
export function repoDirName(repo: string): string
```

Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it.

<a id="interface-wavePath"></a>

**`wavePath`** · `packages/agent-factory/src/base/home.ts:51-53` · function · ×5 files · ×13 uses

```ts
export function wavePath(id: string): string
```

The wave's log, behind the link `<wavesDir>/<id>` to its home.

<a id="interface-wavesDir"></a>

**`wavesDir`** · `packages/agent-factory/src/base/home.ts:46-48` · function · ×4 files · ×18 uses

```ts
export function wavesDir(): string
```

What runs of every wave: the links to the waves' homes, their runners' logs and locks, their markers.

<a id="interface-messageMarksDir"></a>

**`messageMarksDir`** · `packages/agent-factory/src/base/home.ts:56-58` · function · ×3 files · ×3 uses

```ts
export function messageMarksDir(): string
```

Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers.

<a id="interface-messageMark"></a>

**`messageMark`** · `packages/agent-factory/src/base/home.ts:61` · constant · ×2 files · ×2 uses

```ts
export const messageMark
```

The name of the session's marker in `messageMarksDir`.

<a id="interface-withUserAgentDir"></a>

**`withUserAgentDir`** · `packages/agent-factory/src/base/home.ts:30-38` · function · ×1 files · ×1 uses

```ts
export function withUserAgentDir(env: Record<string, string | undefined>): Record<string, string | undefined>
```

`env` with the user's agent dir in place of a launched session's, which is removed with its launch folder: such a
one holds `factory` as a link into the user's. An agent dir without that link stays.
