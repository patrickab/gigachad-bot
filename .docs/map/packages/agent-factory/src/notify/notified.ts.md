# `packages/agent-factory/src/notify/notified.ts`

Remembers which notices were sent, so none is sent twice, even with several sessions or restarts.

Consumes:
- memory-store's append log with its compare-and-append

Provides:
- Claiming of notices: only those not sent by anyone meanwhile are answered back, on request with the ids of their sendings
- Undoing of claims whose delivery failed, by those ids
- How often and when each notice was sent

Invariants:
- A notice is recorded before it is sent: a crash can lose every notice claimed and not yet sent, but never doubles one
- A notice that covers others is claimed together with all of them or not at all
- A claim is undone by the id of its sending, never by key, so other sendings of the key stay counted

State:
- `<factory home>/notified.jsonl`, one added item per sending and a remove line per undone one, shared by all sessions

Facts:
- Undoing a sending that is gone already is skipped, so a release may be repeated
- A key's first sending is its delivery; claiming it again needs the exact number of sendings so far, and no caller outside the tests passes one, so no reminders are sent

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](notify.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-notices.ts`](../actions/actions-notices.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](notice-look.ts.md)
- [`packages/agent-factory/src/notify/plan-messages.ts`](plan-messages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`claimNotices`](#interface-claimNotices) | function | ×3 | ×3 | `claimSendings` for a caller that never undoes its claim: the claimed notices alone. | `packages/agent-factory/src/notify/notified.ts:65-67` |
| [`readDelivered`](#interface-readDelivered) | function | ×3 | ×3 |  | `packages/agent-factory/src/notify/notified.ts:27-35` |
| [`Sending`](#interface-Sending) | type | ×2 | ×6 | How often a notice was sent and when, first and last (epoch ms). | `packages/agent-factory/src/notify/notified.ts:25` |
| [`Claimed`](#interface-Claimed) | type | ×1 | ×1 | A claimed notice with the ids of its sendings: its key's, then those of the keys it covers. | `packages/agent-factory/src/notify/notified.ts:40` |
| [`claimSendings`](#interface-claimSendings) | function | ×1 | ×2 | Records a sending of each of `notices` whose key was sent `sent` times so far (0 when unset: a first delivery) and… | `packages/agent-factory/src/notify/notified.ts:50-62` |
| [`releaseSendings`](#interface-releaseSendings) | function | ×1 | ×1 | Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped. | `packages/agent-factory/src/notify/notified.ts:70-73` |
| [`notifiedPath`](#interface-notifiedPath) | function | ×0 | ×0 |  | `packages/agent-factory/src/notify/notified.ts:16-18` |

<a id="interface-claimNotices"></a>

**`claimNotices`** · `packages/agent-factory/src/notify/notified.ts:65-67` · function · ×3 files · ×3 uses

```ts
export async function claimNotices<N extends Claimable>(notices: readonly N[]): Promise<N[]>
```

`claimSendings` for a caller that never undoes its claim: the claimed notices alone.

<a id="interface-readDelivered"></a>

**`readDelivered`** · `packages/agent-factory/src/notify/notified.ts:27-35` · function · ×3 files · ×3 uses

```ts
export async function readDelivered(): Promise<Map<string, Sending>>
```

<a id="interface-Sending"></a>

**`Sending`** · `packages/agent-factory/src/notify/notified.ts:25` · type · ×2 files · ×6 uses

```ts
export type Sending
```

How often a notice was sent and when, first and last (epoch ms).

<a id="interface-Claimed"></a>

**`Claimed`** · `packages/agent-factory/src/notify/notified.ts:40` · type · ×1 files · ×1 uses

```ts
export type Claimed<N>
```

A claimed notice with the ids of its sendings: its key's, then those of the keys it covers.

<a id="interface-claimSendings"></a>

**`claimSendings`** · `packages/agent-factory/src/notify/notified.ts:50-62` · function · ×1 files · ×2 uses

```ts
export async function claimSendings<N extends Claimable>(notices: readonly N[]): Promise<Claimed<N>[]>
```

Records a sending of each of `notices` whose key was sent `sent` times so far (0 when unset: a first delivery) and
answers them, in order; one sent meanwhile by another session is left out. A notice's `covers` are first sendings
claimed with its key: one of them sent already leaves the notice out.

<a id="interface-releaseSendings"></a>

**`releaseSendings`** · `packages/agent-factory/src/notify/notified.ts:70-73` · function · ×1 files · ×1 uses

```ts
export async function releaseSendings(sendings: readonly string[]): Promise<void>
```

Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped.

<a id="interface-notifiedPath"></a>

**`notifiedPath`** · `packages/agent-factory/src/notify/notified.ts:16-18` · function · ×0 files · ×0 uses

```ts
export function notifiedPath(): string
```
