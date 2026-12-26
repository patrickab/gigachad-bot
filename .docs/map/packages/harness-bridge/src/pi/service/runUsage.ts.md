# `packages/harness-bridge/src/pi/service/runUsage.ts`

Reports the tokens and cost of a running turn while it runs.

It serves the client's usage hook, which keeps asking for the next change. No engine event carries the running sums: the event log gets only a completed turn's usage with its end event, and the context size in an event of its own.

Consumes:
- The usage Pi reports with streaming messages, ended assistant messages and tool results
- The end of turns, which releases waiting callers

Provides:
- A long poll that answers at once when the usage changed since the caller's version or no turn runs, else at the next change, the turn's end, the service's stop or after 10 seconds
- The context size the latest assistant message stands for, without the window

Invariants:
- A tool result's usage is counted once, from its message end only; the tool's own end event is never read for it
- A call never stays open on an idle session

State:
- The usage sums, version and waiting callers per session, in memory

Facts:
- Versions carry a random part per service start, so one of an earlier service always differs
- The last report outlives its turn until the next turn's first update, so a late poll still gets it
- The streaming message's usage is zero until the provider reports; an update that changes nothing is not announced

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/longPoll.ts`](longPoll.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:60` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/runUsage.ts:60` · unknown · ×1 files · ×1 uses
