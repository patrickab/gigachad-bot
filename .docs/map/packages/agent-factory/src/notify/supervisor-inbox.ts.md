# `packages/agent-factory/src/notify/supervisor-inbox.ts`

The pool messages waiting for supervisors (contract pool-inboxes, "Supervisor"): which session gets those of a post…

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
- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](notice-look.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`messageMarksDir`](#interface-messageMarksDir) | function | ×2 | ×2 | Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers. | `packages/agent-factory/src/notify/supervisor-inbox.ts:65-67` |
| [`Deliverer`](#interface-Deliverer) | type | ×1 | ×2 | A notifier and the process it runs in, never the CLI child that looks for it. | `packages/agent-factory/src/notify/supervisor-inbox.ts:28` |
| [`claimMessages`](#interface-claimMessages) | function | ×1 | ×1 | Claims the messages waiting for `session`, oldest first. A post whose supervisor cannot be found out costs the others… | `packages/agent-factory/src/notify/supervisor-inbox.ts:94-124` |
| [`isBeingDeliveredTo`](#interface-isBeingDeliveredTo) | function | ×1 | ×1 | Whether a live process is delivering a message to `session`, from whichever post. | `packages/agent-factory/src/notify/supervisor-inbox.ts:59-62` |
| [`markMessageFor`](#interface-markMessageFor) | function | ×1 | ×1 | Has the open notifiers of `session` look now. A hint: a repeated look finds the same messages without it. | `packages/agent-factory/src/notify/supervisor-inbox.ts:73-75` |
| [`messageMark`](#interface-messageMark) | constant | ×1 | ×1 | The name of the session's marker in `messageMarksDir`. | `packages/agent-factory/src/notify/supervisor-inbox.ts:70` |
| [`recordDeliveredMessages`](#interface-recordDeliveredMessages) | function | ×1 | ×1 | Records that the messages of `claims` reached their session, then confirms them. | `packages/agent-factory/src/notify/supervisor-inbox.ts:137-146` |
| [`releaseMessages`](#interface-releaseMessages) | function | ×1 | ×1 | Gives back the claims of messages that reached nobody: any look may claim them again. | `packages/agent-factory/src/notify/supervisor-inbox.ts:156-162` |
| [`sessionOfPost`](#interface-sessionOfPost) | function | ×1 | ×2 | The session that gets the messages of a supervisor's post now; null: nobody supervises there. | `packages/agent-factory/src/notify/supervisor-inbox.ts:86-88` |
| [`waitingPosts`](#interface-waitingPosts) | function | ×1 | ×2 | The posts of known form with undelivered messages. | `packages/agent-factory/src/notify/supervisor-inbox.ts:78-83` |
| [`ClaimedMessage`](#interface-ClaimedMessage) | type | ×0 | ×0 | A message its claimer is to deliver; `claim` is given back by `recordDeliveredMessages` or `releaseMessages`. | `packages/agent-factory/src/notify/supervisor-inbox.ts:31` |

<a id="interface-messageMarksDir"></a>

**`messageMarksDir`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:65-67` · function · ×2 files · ×2 uses

```ts
export function messageMarksDir(): string
```

Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers.

<a id="interface-Deliverer"></a>

**`Deliverer`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:28` · type · ×1 files · ×2 uses

```ts
export type Deliverer
```

A notifier and the process it runs in, never the CLI child that looks for it.

<a id="interface-claimMessages"></a>

**`claimMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:94-124` · function · ×1 files · ×1 uses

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

**`markMessageFor`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:73-75` · function · ×1 files · ×1 uses

```ts
export async function markMessageFor(session: string): Promise<void>
```

Has the open notifiers of `session` look now. A hint: a repeated look finds the same messages without it.

<a id="interface-messageMark"></a>

**`messageMark`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:70` · constant · ×1 files · ×1 uses

```ts
export const messageMark
```

The name of the session's marker in `messageMarksDir`.

<a id="interface-recordDeliveredMessages"></a>

**`recordDeliveredMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:137-146` · function · ×1 files · ×1 uses

```ts
export async function recordDeliveredMessages(claims: readonly string[]): Promise<void>
```

Records that the messages of `claims` reached their session, then confirms them.

<a id="interface-releaseMessages"></a>

**`releaseMessages`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:156-162` · function · ×1 files · ×1 uses

```ts
export async function releaseMessages(claims: readonly string[]): Promise<void>
```

Gives back the claims of messages that reached nobody: any look may claim them again.

<a id="interface-sessionOfPost"></a>

**`sessionOfPost`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:86-88` · function · ×1 files · ×2 uses

```ts
export async function sessionOfPost(post: SupervisorPost): Promise<string | null>
```

The session that gets the messages of a supervisor's post now; null: nobody supervises there.

<a id="interface-waitingPosts"></a>

**`waitingPosts`** · `packages/agent-factory/src/notify/supervisor-inbox.ts:78-83` · function · ×1 files · ×2 uses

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
