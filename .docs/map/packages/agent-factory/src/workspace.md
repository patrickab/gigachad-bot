# `packages/agent-factory/src/workspace`

Gives agents outside the factory a long-lived branch and folder, keeps it current, reviews it and lands it.

An outside host such as gigachad opens a workspace, a prepared git worktree on a branch of its own, so that its agent works apart from others and still gets the factory's checks, reviewer and merge. The factory ends one only by a landing or an explicit release, never by age, because it may hold the only copy of its work.

One JSON record per workspace in the factory home holds its state and is changed only under its lock (`workspace-records.ts`). A request to land or review marks the record and starts a background process, except a review while the last approval still holds; if that process dies before the landing or review ended, the next `workspaces.get`, `workspaces.list` or `tasks.wait` on it outside a sandbox (an app's preview) starts it again. A review records its verdict with one line per finding, or a verdict of `changes` with one finding saying that the review failed. The record keeps only the latest review, so each reviewer run that returns without being cut short also adds a line to the workspace's review log (`workspace-review-log.ts`), which the exports for programs read; a failure to write that line never changes the verdict, and the judged tree is kept in git under `refs/factory/reviewed/`. A host can hand a review the findings of earlier ones with their answers: the reviewer says of each one no ruling closed whether it is settled, and an unsettled one stays among the review's findings. A landing merges after the blocking checks, which a request can skip. It commits the message stored for the workspace, else the one its thread gives when asked, and without either it is refused with the reason `message`. It records who made the landed commit, and the same process then follows the repository's full checks, if it has any, on that commit: a failing check there never undoes the landing, but on the default branch it starts a repair task unless one is unfinished or the environment caused the failure. When a branch moved or was proved, another background process (`target-moved-runner.ts`) has the shared sync of `central-worktree/` bring its tip to the open plans, building waves and resting workspaces that land on it, once it counts as green, and to those that list it as a source (a further branch they build on), then their tips to what builds on those; a workspace that was busy catches up between two steps of its turn or once its turn or review ended. Sessions with the factory's Pi extension mark their turns with lock files, which keep syncs from changing files under a running tool and make a landing or release fail as busy; an agent that marks no turns is not seen, and a workspace in which no session ever announced itself gets no automatic sync.

Apart from workspaces, the directory holds the setup form of a repository's `factory.yaml` (`config-form.ts`), whose save commits that file on the default branch and registers the repository.

## Boundaries

- May import base, central-worktree, pool, agents, task, wave and plan; those must not import it, except from tests and test kits
- Used by the factory's actions, Pi integration, views and statistics exports
- Every agent session in a worktree loads `workspace-turns.ts` and `workspace-records.ts` while it starts: the records load nothing beyond `base/` and the turns do not import `workspaces.ts` (`workspace-records.ts`, `workspace-turns.ts`)

## Where to change

- Change what is checked or repaired before a landing's merge, how its commit message is found or how a refusal is told: `packages/agent-factory/src/workspace/workspace-land.ts`
- Change which kinds of branches a move of a target branch brings up to date: `packages/agent-factory/src/workspace/target-moved-runner.ts`
- Change what an agent is told about conflicts and merged changes during its turn: `packages/agent-factory/src/workspace/workspace-sync.ts`
- Change when a turn may begin, or what a running turn keeps out: `packages/agent-factory/src/workspace/workspace-turns.ts`, `packages/agent-factory/src/workspace/workspaces.ts`
- Change what the reviewer is given or how its verdict is recorded: `packages/agent-factory/src/workspace/workspace-review-log.ts`, `packages/agent-factory/src/workspace/workspace-review-runner.ts`
- Add a field to the workspace record or its published view: `packages/agent-factory/src/workspace/workspace-records.ts`, `packages/agent-factory/src/workspace/workspaces.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                                    | Description |
| ----------------------------------------------------------------------- | --- |
| [`config-form.ts`](workspace/config-form.ts.md)                         | The setup form of a repository's `factory.yaml`: what it shows and how saving commits it to the default branch. |
| [`runner-test-kit.ts`](workspace/runner-test-kit.ts.md)                 | Test helper that runs the factory's background processes inside the test process, so tests need not boot them. |
| [`target-moved-runner.ts`](workspace/target-moved-runner.ts.md)         | Background process started when a branch moved; syncs the plans, waves and workspaces that build on it. |
| [`workspace-full-run.ts`](workspace/workspace-full-run.ts.md)           | Runs the repository's full checks after a workspace landed and starts a repair task when they fail. |
| [`workspace-land-runner.ts`](workspace/workspace-land-runner.ts.md)     | Background process that lands one workspace on its target branch and then follows the full checks to their end. |
| [`workspace-land.ts`](workspace/workspace-land.ts.md)                   | Lands a workspace's work on its target branch: checks, commit message, merge, push and release. |
| [`workspace-records.ts`](workspace/workspace-records.ts.md)             | The records of the workspaces on disk and where their locks lie: read all or one, change one under its lock. |
| [`workspace-review-log.ts`](workspace/workspace-review-log.ts.md)       | Keeps the history of a workspace's code reviews, one line per finished review. |
| [`workspace-review-runner.ts`](workspace/workspace-review-runner.ts.md) | Background process that lets the factory's reviewer agent judge one workspace's changes and records the outcome. |
| [`workspace-review.ts`](workspace/workspace-review.ts.md)               | Starts the review of a workspace's changes by the factory's reviewer agent. |
| [`workspace-sync.ts`](workspace/workspace-sync.ts.md)                   | Merges new commits of the target branch into a workspace's worktree without disturbing a running agent. |
| [`workspace-turns.ts`](workspace/workspace-turns.ts.md)                 | Marks which agent sessions work in a workspace right now, so no sync, landing or release interferes with them. |
| [`workspaces.ts`](workspace/workspaces.ts.md)                           | Opens, views, renames and releases workspaces: long-lived worktrees for agents outside the factory. |

## Entry points

- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](workspace/target-moved-runner.ts.md) — Detached process that syncs the dependents of a moved target branch
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](workspace/workspace-land-runner.ts.md) — Detached process of one workspace landing
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace/workspace-review-runner.ts.md) — Detached process of one workspace review

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listWorkspaces`](workspace/workspaces.ts.md#interface-listWorkspaces) | function | ×2 | ×2 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:116-121` |
| [`openWorkspace`](workspace/workspaces.ts.md#interface-openWorkspace) | function | ×2 | ×2 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks… | `packages/agent-factory/src/workspace/workspaces.ts:225-270` |
| [`readWorkspace`](workspace/workspace-land.ts.md#interface-readWorkspace) | function | ×2 | ×3 | The view of the workspace `id` (or a unique prefix) for a caller; its interrupted land or review starts again first. | `packages/agent-factory/src/workspace/workspace-land.ts:144-148` |
| [`workspaceView`](workspace/workspaces.ts.md#interface-workspaceView) | function | ×2 | ×8 | The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as… | `packages/agent-factory/src/workspace/workspaces.ts:124-130` |
| [`RecordedWorkspaceReview`](workspace/workspace-review-log.ts.md#interface-RecordedWorkspaceReview) | type | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-review-log.ts:13-32` |
| [`committedText`](workspace/config-form.ts.md#interface-committedText) | function | ×1 | ×1 | The `factory.yaml` committed on `repo`'s default branch, null without one: a save with another branch checked out… | `packages/agent-factory/src/workspace/config-form.ts:254-257` |
| [`findWorkspace`](workspace/workspaces.ts.md#interface-findWorkspace) | function | ×1 | ×1 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:111-113` |
| [`readAllWorkspaceReviews`](workspace/workspace-review-log.ts.md#interface-readAllWorkspaceReviews) | function | ×1 | ×1 | The recorded reviews of every workspace, landed and released ones included, each workspace's oldest first. | `packages/agent-factory/src/workspace/workspace-review-log.ts:53-60` |
| [`readForm`](workspace/config-form.ts.md#interface-readForm) | function | ×1 | ×1 | The form of `repo`, a primary checkout. Reads only. | `packages/agent-factory/src/workspace/config-form.ts:260-267` |
| [`releaseWorkspace`](workspace/workspaces.ts.md#interface-releaseWorkspace) | function | ×1 | ×1 | Frees the workspace's slot; its open work committed onto its branch first. The branch stays while it holds commits its… | `packages/agent-factory/src/workspace/workspaces.ts:303-309` |
| [`renameCentralBranch`](workspace/workspaces.ts.md#interface-renameCentralBranch) | function | ×1 | ×1 | Renames the workspace's central branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed… | `packages/agent-factory/src/workspace/workspaces.ts:348-360` |
| [`reviewSessionDir`](workspace/workspace-review-log.ts.md#interface-reviewSessionDir) | constant | ×1 | ×1 | The folder of a workspace's reviewer sessions, which keeps the diff of every review. | `packages/agent-factory/src/workspace/workspace-review-log.ts:37` |
| [`saveForm`](workspace/config-form.ts.md#interface-saveForm) | function | ×1 | ×1 | Commits `changes` to the file `text`, the one the form showed, and registers the repository. | `packages/agent-factory/src/workspace/config-form.ts:293-302` |
| [`startLand`](workspace/workspace-land.ts.md#interface-startLand) | function | ×1 | ×1 | Puts the workspace in state `landing` at once and starts its land job; `busy` while an agent's turn runs in it. | `packages/agent-factory/src/workspace/workspace-land.ts:102-128` |
| [`startReview`](workspace/workspace-review.ts.md#interface-startReview) | function | ×1 | ×1 | Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`… | `packages/agent-factory/src/workspace/workspace-review.ts:69-105` |
| [`storeChangelog`](workspace/workspaces.ts.md#interface-storeChangelog) | function | ×1 | ×1 | Stores who words the workspace's landing: the changelog entry `text`, `thread` to ask for what is not written yet. Each… | `packages/agent-factory/src/workspace/workspaces.ts:376-385` |
| [`storeCommitMessage`](workspace/workspaces.ts.md#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:363-370` |
| [`syncWorkspace`](workspace/workspace-sync.ts.md#interface-syncWorkspace) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-sync.ts:51-60` |
| [`workspaceCentral`](workspace/workspaces.ts.md#interface-workspaceCentral) | constant | ×1 | ×1 | The workspace's central branch as the shared code of `central-worktree/` takes it. | `packages/agent-factory/src/workspace/workspaces.ts:57` |
| [`workspaceOfRoot`](workspace/workspace-turns.ts.md#interface-workspaceOfRoot) | function | ×1 | ×1 | The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none. A… | `packages/agent-factory/src/workspace/workspace-turns.ts:24-33` |
| [`workspaceReviewDiffFile`](workspace/workspace-review-log.ts.md#interface-workspaceReviewDiffFile) | constant | ×1 | ×1 | The diff (`{paths, patch}`) the reviewer of `session` was given. | `packages/agent-factory/src/workspace/workspace-review-log.ts:40` |
| [`workspaceTargets`](workspace/workspaces.ts.md#interface-workspaceTargets) | function | ×1 | ×1 | The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked… | `packages/agent-factory/src/workspace/workspaces.ts:174-186` |
| [`workspacesDir`](workspace/workspace-records.ts.md#interface-workspacesDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-records.ts:55` |
| [`workspacesDir`](workspace/workspace-records.ts.md#interface-workspacesDir) | re-export | ×1 | ×1 | from packages/agent-factory/src/workspace/workspace-records.ts | `packages/agent-factory/src/workspace/workspaces.ts:43` |

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:116-121` · function · ×2 files · ×2 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:225-270` · function · ×2 files · ×2 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string; target?: string; from?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks from and lands on.
`from`, an ended workspace, is gone on with: a released one on its branch (`continuedBranch`), a landed one afresh from `target`.

**`readWorkspace`** · `packages/agent-factory/src/workspace/workspace-land.ts:144-148` · function · ×2 files · ×3 uses

```ts
export async function readWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceView>
```

The view of the workspace `id` (or a unique prefix) for a caller; its interrupted land or review starts again first.

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:124-130` · function · ×2 files · ×8 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

**`RecordedWorkspaceReview`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:13-32` · type · ×1 files · ×1 uses

```ts
export type RecordedWorkspaceReview
```

**`committedText`** · `packages/agent-factory/src/workspace/config-form.ts:254-257` · function · ×1 files · ×1 uses

```ts
export async function committedText(repo: string): Promise<string | null>
```

The `factory.yaml` committed on `repo`'s default branch, null without one: a save with another branch checked out writes only there.

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:111-113` · function · ×1 files · ×1 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

**`readAllWorkspaceReviews`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:53-60` · function · ×1 files · ×1 uses

```ts
export async function readAllWorkspaceReviews(): Promise<(RecordedWorkspaceReview & { workspace: string })[]>
```

The recorded reviews of every workspace, landed and released ones included, each workspace's oldest first.

**`readForm`** · `packages/agent-factory/src/workspace/config-form.ts:260-267` · function · ×1 files · ×1 uses

```ts
export async function readForm(repo: string): Promise<ConfigForm>
```

The form of `repo`, a primary checkout. Reads only.

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:303-309` · function · ×1 files · ×1 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first. The branch stays while it holds commits its
target lacks. Idempotent; refused while it lands, `busy` while an agent's turn runs in it.
Under the record's lock: no land and no turn starts meanwhile.

**`renameCentralBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:348-360` · function · ×1 files · ×1 uses

```ts
export async function renameCentralBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's central branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

**`reviewSessionDir`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:37` · constant · ×1 files · ×1 uses

```ts
export const reviewSessionDir
```

The folder of a workspace's reviewer sessions, which keeps the diff of every review.

**`saveForm`** · `packages/agent-factory/src/workspace/config-form.ts:293-302` · function · ×1 files · ×1 uses

```ts
export async function saveForm(repo: string, text: string, changes: readonly FormChange[]): Promise<{ repo: string; branch: string; commit: string }>
```

Commits `changes` to the file `text`, the one the form showed, and registers the repository.

**`startLand`** · `packages/agent-factory/src/workspace/workspace-land.ts:102-128` · function · ×1 files · ×1 uses

```ts
export async function startLand(id: string, env: RunnerEnv, { skipsGates = false } = {}): Promise<WorkspaceRecord>
```

Puts the workspace in state `landing` at once and starts its land job; `busy` while an agent's turn runs in it.

**`startReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:69-105` · function · ×1 files · ×1 uses

```ts
export async function startReview(id: string, { brief, earlier }: ReviewRequest, env: RunnerEnv): Promise<WorkspaceRecord>
```

Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`
counts as none. Answers the open workspace as it is while its approval still holds.

**`storeChangelog`** · `packages/agent-factory/src/workspace/workspaces.ts:376-385` · function · ×1 files · ×1 uses

```ts
export async function storeChangelog(id: string, { text, thread }: { text?: string; thread?: string }): Promise<WorkspaceRecord>
```

Stores who words the workspace's landing: the changelog entry `text`, `thread` to ask for what is not written yet. Each
replaces an earlier one. Refused while it lands and once it ended.

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:363-370` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

**`syncWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:51-60` · function · ×1 files · ×1 uses

```ts
export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync>
```

**`workspaceCentral`** · `packages/agent-factory/src/workspace/workspaces.ts:57` · constant · ×1 files · ×1 uses

```ts
export const workspaceCentral
```

The workspace's central branch as the shared code of `central-worktree/` takes it.

**`workspaceOfRoot`** · `packages/agent-factory/src/workspace/workspace-turns.ts:24-33` · function · ×1 files · ×1 uses

```ts
export async function workspaceOfRoot(root: string): Promise<WorkspaceRecord | undefined>
```

The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none.
A release cut short after the unpin leaves a record on a slot another workspace then gets: one that has not landed comes
first, and among those the one the slot is pinned to.

**`workspaceReviewDiffFile`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:40` · constant · ×1 files · ×1 uses

```ts
export const workspaceReviewDiffFile
```

The diff (`{paths, patch}`) the reviewer of `session` was given.

**`workspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:174-186` · function · ×1 files · ×1 uses

```ts
export async function workspaceTargets(repo: string): Promise<WorkspaceTargets>
```

The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked
out: they belong to a running task or workspace. `current` is the primary checkout's branch, else the default branch.
The backend remembers this answer by what is read here (`list_targets` in factory_workspaces.py): change both.

**`workspacesDir`** · `packages/agent-factory/src/workspace/workspace-records.ts:55` · constant · ×1 files · ×1 uses

```ts
export const workspacesDir
```

**`workspacesDir`** · `packages/agent-factory/src/workspace/workspaces.ts:43` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/workspace/workspace-records.ts`](workspace/workspace-records.ts.md#interface-workspacesDir)
