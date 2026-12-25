# `packages/agent-factory/src/notify/notice-look.ts`

Answers a Pi session's regular check for news: what to tell it, retry, draw and watch.

The notifier calls this when something may have changed; it runs for the factory's plugin in Pi, and for the factory's tool server for each bound supervisor thread. One look gathers the session's tasks, waves, scouts and other sessions' relevant work, claims the notices that are due and returns them with the tree the plugin draws and the folders it watches next.

Consumes:
- What only the plugin knows: its session, repository, last turn and the finished work it can skip
- The factory's stored tasks, waves, scouts, gate proofs, land hooks and plans
- The log of notices sent so far

Provides:
- Notices already claimed for this session, in sending order, each with the ids of its claims so that an undelivered one can be given back
- One automatic retry for interrupted work, claimed so that no other session repeats it

Invariants:
- Every returned notice or retry was claimed first, a folded line through the notices it stands for, whose claims it carries: no two looks hold the same key
- Other sessions' notes come before the session's own notices, but after folded lines: in a Pi session the last message starts the turn when a notice needs an answer, and such a note never may
- Folding works only on what this session claimed; notices a racing session claimed are that one's to deliver

Facts:
- A look that claims a retry of interrupted work returns no notices; the plugin makes the retries and looks again. Interrupted work whose one retry was claimed before is told as a notice instead
- An interrupted wave's retry covers its tasks, so those get none of their own
- Blocked tasks are grouped before claiming, and a held group is not claimed until a later look
- When a wave was last noticed is taken from notice keys of the form `wave:<id>:...`, so that key format matters here
- A landed plan with a wave this release cannot read counts as not landed here, so its failed-landing notice stays open; any other error of that check fails the look, since hiding it would lose notices without a sign

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central/central.ts`](../central/central.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](notified.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](notify.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-notices.ts`](../actions/actions-notices.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](../pi/notifier.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaimedNotice`](#interface-ClaimedNotice) | type | ×1 | ×3 | A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. | `packages/agent-factory/src/notify/notice-look.ts:38` |
| [`lookNotices`](#interface-lookNotices) | function | ×1 | ×1 | `notices.pending`: what is due to a session claimed, with what the plugin draws and watches. | `packages/agent-factory/src/notify/notice-look.ts:142-187` |
| [`LookRequest`](#interface-LookRequest) | type | ×0 | ×0 | What a session's look reads from the plugin process. | `packages/agent-factory/src/notify/notice-look.ts:44-49` |

<a id="interface-ClaimedNotice"></a>

**`ClaimedNotice`** · `packages/agent-factory/src/notify/notice-look.ts:38` · type · ×1 files · ×3 uses

```ts
export type ClaimedNotice
```

A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes.

<a id="interface-lookNotices"></a>

**`lookNotices`** · `packages/agent-factory/src/notify/notice-look.ts:142-187` · function · ×1 files · ×1 uses

```ts
export async function lookNotices(request: LookRequest, namespaceNotices: NamespaceNotices): Promise<NoticeLook>
```

`notices.pending`: what is due to a session claimed, with what the plugin draws and watches.

<a id="interface-LookRequest"></a>

**`LookRequest`** · `packages/agent-factory/src/notify/notice-look.ts:44-49` · type · ×0 files · ×0 uses

```ts
export type LookRequest
```

What a session's look reads from the plugin process.
