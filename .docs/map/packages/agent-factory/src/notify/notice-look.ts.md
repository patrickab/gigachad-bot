# `packages/agent-factory/src/notify/notice-look.ts`

Answers a Pi session's regular check for news: what to tell it, retry, draw and watch.

The notifier calls this when something may have changed; it runs for the factory's plugin in Pi, and for the factory's tool server for each thread or engine session it delivers to. One look gathers the session's tasks, waves, scouts, planner runs and other sessions' relevant work, claims the notices that are due and returns them with the folders the plugin watches next and, for a session that draws it, the work tree.

Consumes:
- What only the plugin knows: its session, repository, last turn and the finished work it can skip; whether the session draws the work tree
- The factory's stored tasks, waves, scouts, gate proofs, land hooks, plans and planner runs
- The log of notices sent so far
- The recorded commands of waves without a goal and of work outside waves, read once per look and scope while such a task is at work, for repeated slow tests

Provides:
- Notices already claimed for this session, in sending order, each with the ids of its claims so that an undelivered one can be given back
- One automatic retry for interrupted work, claimed so that no other session repeats it
- The time at which a held group of blocked tasks is due, since the end of its window changes no file
- The folders to watch: always that of the session's own scouts and that of the message markers; those all sessions share, where the writers of the other notices leave a change, only when the look read work of the session's own
- Whether work the session is the origin of may still bring a notice, a running land hook or planner run included, by which an engine session's delivery record is kept or dropped
- The pool messages waiting for the session, first among the notices, each with a claim of its own; or the reason why they could not be fetched, which is no "none"

Invariants:
- Every returned notice or retry was claimed first, a folded line through the notices it stands for, whose claims it carries: no two looks hold the same key
- Other sessions' notes come before the session's own notices, but after folded lines: in a Pi session the last message starts the turn when a notice needs an answer, and such a note never may
- Folding works only on what this session claimed; notices a racing session claimed are that one's to deliver
- A source a notice is computed from must change something in a watched folder; one that does not needs a marker there; known exceptions, heard at the notifier's next regular look, are an agent gone silent, a repeated slow test and a planner run whose process died
- Notices, retries, settled ids and shared folders are the same with and without the tree; only the watch of the brainstorm depends on it, whose edits nothing but the tree shows

Facts:
- A look that claims a retry of interrupted work returns no notices; the plugin makes the retries and looks again. Interrupted work whose one retry was claimed before is told as a notice instead
- An interrupted wave's retry covers its tasks, so those get none of their own
- Blocked tasks are grouped before claiming; a held group is claimed by a later look, at the end of its window at the latest
- When a wave was last noticed is taken from notice keys of the form `wave:<id>:...`, so that key format matters here
- A landed plan with a wave this release cannot read counts as not landed here, so its failed-landing notice stays open; any other error of that check fails the look, since hiding it would lose notices without a sign
- A scout whose view cannot be read stays open work while its runner holds its lock; once the runner is gone its end is told with the reason and the folder it left
- Own work is: its tasks, waves (ended ones and origin-less plan waves of its repository included), scouts, gate proofs, running or ended landing hooks, plans whose architect it gave a turn, planner runs it started, or its open brainstorm
- Every planner run the session started is read, earlier runs of a repository included, so a later run by another session costs it no notice
- A planner run is not retried; an interrupted one is told as its end
- Records the caller skips do not count as own work, so a later answer can lack the shared folders for a session that has some: the notifier keeps those it watches
- A session whose only work is a wave this release cannot read gets no shared folders
- Without the tree the architect notices come from the plans whose architect the session gave a turn; the other plans are not read
- Pool messages are claimed as the last step that can fail, so that a failed look leaves none claimed; a failure to fetch them costs no notice and keeps the work open

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](notified.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](notify.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](supervisor-inbox.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/pool/test-streaks.ts`](../pool/test-streaks.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-notices.ts`](../actions/actions-notices.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/pi/session-messages.ts`](../pi/session-messages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaimedNotice`](#interface-ClaimedNotice) | type | ×2 | ×10 | A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. `claim`: set for a pool… | `packages/agent-factory/src/notify/notice-look.ts:61` |
| [`lookNotices`](#interface-lookNotices) | function | ×1 | ×1 | `notices.pending`: what is due to a session claimed, with what the plugin draws and watches. | `packages/agent-factory/src/notify/notice-look.ts:226-293` |
| [`LookRequest`](#interface-LookRequest) | type | ×0 | ×0 | What a session's look reads from the plugin process. | `packages/agent-factory/src/notify/notice-look.ts:67-76` |

<a id="interface-ClaimedNotice"></a>

**`ClaimedNotice`** · `packages/agent-factory/src/notify/notice-look.ts:61` · type · ×2 files · ×10 uses

```ts
export type ClaimedNotice
```

A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. `claim`: set for a pool
message only, the claim `notices.delivered` or `notices.release` takes; its key is unique to the message.

<a id="interface-lookNotices"></a>

**`lookNotices`** · `packages/agent-factory/src/notify/notice-look.ts:226-293` · function · ×1 files · ×1 uses

```ts
export async function lookNotices(request: LookRequest, namespaceNotices: NamespaceNotices): Promise<NoticeLook>
```

`notices.pending`: what is due to a session claimed, with what the plugin draws and watches.

<a id="interface-LookRequest"></a>

**`LookRequest`** · `packages/agent-factory/src/notify/notice-look.ts:67-76` · type · ×0 files · ×0 uses

```ts
export type LookRequest
```

What a session's look reads from the plugin process.
