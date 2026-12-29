# `packages/agent-factory/src/workspace/workspace-review-log.ts`

Keeps the history of a workspace's code reviews, one line per finished review.

The workspace record holds only the latest review, so this log is where earlier ones remain, with their findings, cost and the commit reviewed against. A review is recorded once its reviewer ran to its end, and the reviews of all workspaces can be read together.

Consumes:
- The workspace's review folder, where the log and the reviewer sessions lie
- The reviewer's way of naming the diff file of a session

Provides:
- Reviews of one workspace, oldest first
- Reviews of every workspace, landed and released ones included, each tagged with its workspace
- Where the diff a reviewer session was given lies

Invariants:
- Every workspace's review folder is a sibling under one parent, which reading all reviews lists

State:
- `reviews.jsonl` in the workspace's review folder, appended to; reviewer sessions and diffs under `session/` beside it

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/figures-export.ts`](../stats/figures-export.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reviewSessionDir`](#interface-reviewSessionDir) | constant | ×2 | ×2 | The folder of a workspace's reviewer sessions, which keeps the diff of every review. | `packages/agent-factory/src/workspace/workspace-review-log.ts:37` |
| [`RecordedWorkspaceReview`](#interface-RecordedWorkspaceReview) | type | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-review-log.ts:13-32` |
| [`appendWorkspaceReview`](#interface-appendWorkspaceReview) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-review-log.ts:42-45` |
| [`readAllWorkspaceReviews`](#interface-readAllWorkspaceReviews) | function | ×1 | ×1 | The recorded reviews of every workspace, landed and released ones included, each workspace's oldest first. | `packages/agent-factory/src/workspace/workspace-review-log.ts:53-60` |
| [`workspaceReviewDiffFile`](#interface-workspaceReviewDiffFile) | constant | ×1 | ×1 | The diff (`{paths, patch}`) the reviewer of `session` was given. | `packages/agent-factory/src/workspace/workspace-review-log.ts:40` |
| [`readWorkspaceReviews`](#interface-readWorkspaceReviews) | function | ×0 | ×0 | Oldest first. | `packages/agent-factory/src/workspace/workspace-review-log.ts:48-50` |

<a id="interface-reviewSessionDir"></a>

**`reviewSessionDir`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:37` · constant · ×2 files · ×2 uses

```ts
export const reviewSessionDir
```

The folder of a workspace's reviewer sessions, which keeps the diff of every review.

<a id="interface-RecordedWorkspaceReview"></a>

**`RecordedWorkspaceReview`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:13-32` · type · ×1 files · ×1 uses

```ts
export type RecordedWorkspaceReview
```

<a id="interface-appendWorkspaceReview"></a>

**`appendWorkspaceReview`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:42-45` · function · ×1 files · ×1 uses

```ts
export async function appendWorkspaceReview(workspaceId: string, review: RecordedWorkspaceReview): Promise<void>
```

<a id="interface-readAllWorkspaceReviews"></a>

**`readAllWorkspaceReviews`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:53-60` · function · ×1 files · ×1 uses

```ts
export async function readAllWorkspaceReviews(): Promise<(RecordedWorkspaceReview & { workspace: string })[]>
```

The recorded reviews of every workspace, landed and released ones included, each workspace's oldest first.

<a id="interface-workspaceReviewDiffFile"></a>

**`workspaceReviewDiffFile`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:40` · constant · ×1 files · ×1 uses

```ts
export const workspaceReviewDiffFile
```

The diff (`{paths, patch}`) the reviewer of `session` was given.

<a id="interface-readWorkspaceReviews"></a>

**`readWorkspaceReviews`** · `packages/agent-factory/src/workspace/workspace-review-log.ts:48-50` · function · ×0 files · ×0 uses

```ts
export async function readWorkspaceReviews(workspaceId: string): Promise<RecordedWorkspaceReview[]>
```

Oldest first.
