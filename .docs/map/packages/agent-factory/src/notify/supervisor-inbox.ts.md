# `packages/agent-factory/src/notify/supervisor-inbox.ts`

Claims the agent messages waiting for a supervising session, so that one process delivers each and none is lost.

Agents write to a supervisor through message pools, addressed to a post rather than a session. This file finds which session holds that post now, and lets several processes that look for messages agree on who delivers each one.

Consumes:
- Pending messages and confirmations from the factory's message client, which holds the message texts
- Who supervises a pool (`supervisorIn`), and whether a claiming process still lives

Provides:
- Claims of a session's waiting messages, oldest first, then recorded as delivered or released
- Whether a live process is delivering to a session, and a mark that makes its notifiers look now
- The posts with undelivered messages and the session of a supervisor's post

Invariants:
- A claim holds the message's id and post, never its text
- A claim is void once its process is dead, and for its own notifier, whose looks never overlap
- A delivery is recorded in the claim before it is confirmed in the pool

State:
- `<factory home>/message-claims.jsonl`: one claim per message under way
- A mark file per session in the message marks folder

Facts:
- A message still waiting although its claim says delivered is only confirmed, not delivered again
- A failed confirmation is swallowed; the next look repeats it
- A post whose supervisor cannot be found out is skipped and its messages stay due

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-notices.ts`](../actions/actions-notices.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](notice-look.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Deliverer`](#interface-Deliverer) | type | ×1 | ×2 | A notifier and the process it runs in, never the CLI child that looks for it. | `packages/agent-factory/src/notify/supervisor-inbox.ts:28` |
| [`claimMessages`](#interface-claimMessages) | function | ×1 | ×1 | Claims the messages waiting for `session`, oldest first. A post whose supervisor cannot be found out costs the others… | `packages/agent-factory/src/notify/supervisor-inbox.ts:86-116` |
| [`isBeingDeliveredTo`](#interface-isBeingDeliveredTo) | function | ×1 | ×1 | Whether a live process is delivering a message to `session`, from whichever post. | `packages/agent-factory/src/notify/supervisor-inbox.ts:59-62` |
| [`markMessageFor`](#interface-markMessageFor) | function | ×1 | ×1 | Has the open notifiers of `session` look now. A hint: a repeated look finds the same messages without it. | `packages/agent-factory/src/notify/supervisor-inbox.ts:65-67` |
| [`recordDeliveredMessages`](#interface-recordDeliveredMessages) | function | ×1 | ×1 | Records that the messages of `claims` reached their session, then confirms them. | `packages/agent-factory/src/notify/supervisor-inbox.ts:129-138` |
| [`releaseMessages`](#interface-releaseMessages) | function | ×1 | ×1 | Gives back the claims of messages that reached nobody: any look may claim them again. | `packages/agent-factory/src/notify/supervisor-inbox.ts:148-154` |
| [`sessionOfPost`](#interface-sessionOfPost) | function | ×1 | ×2 | The session that gets the messages of a supervisor's post now; null: nobody supervises there. | `packages/agent-factory/src/notify/supervisor-inbox.ts:78-80` |
| [`waitingPosts`](#interface-waitingPosts) | function | ×1 | ×2 | The posts of known form with undelivered messages. | `packages/agent-factory/src/notify/supervisor-inbox.ts:70-75` |
| [`ClaimedMessage`](#interface-ClaimedMessage) | type | ×0 | ×0 | A message its claimer is to deliver; `claim` is given back by `recordDeliveredMessages` or `releaseMessages`. | `packages/agent-factory/src/notify/supervisor-inbox.ts:31` |

<a id="interface-Deliverer"></a>

**`Deliverer`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:28` · type · ×1 files · ×2 uses

```ts
export type Deliverer
```

A notifier and the process it runs in, never the CLI child that looks for it.

<a id="interface-claimMessages"></a>

**`claimMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:86-116` · function · ×1 files · ×1 uses

```ts
export async function claimMessages(session: string, { notifier, pid }: Deliverer): Promise<ClaimedMessage[]>
```

Claims the messages waiting for `session`, oldest first. A post whose supervisor cannot be found out costs the others
nothing: its messages stay due, and the tool server's look says why.

<a id="interface-isBeingDeliveredTo"></a>

**`isBeingDeliveredTo`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:59-62` · function · ×1 files · ×1 uses

```ts
export async function isBeingDeliveredTo(session: string): Promise<boolean>
```

Whether a live process is delivering a message to `session`, from whichever post.

<a id="interface-markMessageFor"></a>

**`markMessageFor`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:65-67` · function · ×1 files · ×1 uses

```ts
export async function markMessageFor(session: string): Promise<void>
```

Has the open notifiers of `session` look now. A hint: a repeated look finds the same messages without it.

<a id="interface-recordDeliveredMessages"></a>

**`recordDeliveredMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:129-138` · function · ×1 files · ×1 uses

```ts
export async function recordDeliveredMessages(claims: readonly string[]): Promise<void>
```

Records that the messages of `claims` reached their session, then confirms them.

<a id="interface-releaseMessages"></a>

**`releaseMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:148-154` · function · ×1 files · ×1 uses

```ts
export async function releaseMessages(claims: readonly string[]): Promise<void>
```

Gives back the claims of messages that reached nobody: any look may claim them again.

<a id="interface-sessionOfPost"></a>

**`sessionOfPost`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:78-80` · function · ×1 files · ×2 uses

```ts
export async function sessionOfPost(post: SupervisorPost): Promise<string | null>
```

The session that gets the messages of a supervisor's post now; null: nobody supervises there.

<a id="interface-waitingPosts"></a>

**`waitingPosts`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:70-75` · function · ×1 files · ×2 uses

```ts
export async function waitingPosts(): Promise<WaitingPost[]>
```

The posts of known form with undelivered messages.

<a id="interface-ClaimedMessage"></a>

**`ClaimedMessage`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:31` · type · ×0 files · ×0 uses

```ts
export type ClaimedMessage
```

A message its claimer is to deliver; `claim` is given back by `recordDeliveredMessages` or `releaseMessages`.
