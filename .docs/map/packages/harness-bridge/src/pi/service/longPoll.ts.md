# `packages/harness-bridge/src/pi/service/longPoll.ts`

The wait behind the Pi service's long polls: a poll sleeps until woken, at most ten seconds.

Provides:
- A wait that ends at the next wake-all or after 10 s, so a poll of a closed connection ends within that bound

Facts:
- The 10 s limit is a fixed constant: a test that needs a client to poll again has to wait it out unless something wakes the waiters

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/waitingAsks.ts`](waitingAsks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LongPollWaiters`](#interface-LongPollWaiters) | class | ×2 | ×3 |  | `packages/harness-bridge/src/pi/service/longPoll.ts:6-22` |

<a id="interface-LongPollWaiters"></a>

**`LongPollWaiters`** · `packages/harness-bridge/src/pi/service/longPoll.ts:6-22` · class · ×2 files · ×3 uses

```ts
export class LongPollWaiters
```
