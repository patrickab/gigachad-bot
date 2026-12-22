# `src/pi/service/runUsage.ts`

Long-poll operation group giving a running turn's live token usage to the client's onUsage hook.

Sums the usage of the turn's ended assistant and tool result messages plus the open message's live usage, taken from Pi's `message_update.usage` and `message_end` events, and wakes pollers when the sum changes.

Consumes:
- Pi events message_update (top-level `usage`) and message_end (assistant usage, tool result `usage`), via LiveSession.observe
- Sessions turn hooks

Provides:
- RUN_USAGE_METHODS.next (runUsage.next) answering RunUsagePoll {version, report, isTurnRunning}

Invariants:
- A partial message's own usage and stopReason are never read
- A tool result's usage (a codemode script's nested and models.* usage) is added once at its message_end; message_start and tool_execution_end.result.usage are never read
- A version is `<service epoch>:<count>`
- A call never stays open longer than LONG_POLL_MS (10 s)
- Each message_update.usage replaces the open message's usage: a report names an empty context only if Pi sends zero after a reported usage, which Pi 1.11 does not (its usage is cumulative per message)

Facts:
- Pi 1.11's `message_update.usage` is the partial message's usage (coding-agent src/modes/json-event.ts:58): zero until the provider reports, then the reported values until message_end
- `context` comes from the latest assistant message's usage only: a tool result's usage never changes it
- the group declares no capability

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`src/pi/runHooks.ts`](../runHooks.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RUN_USAGE_METHODS`](#interface-RUN_USAGE_METHODS) | constant | ×1 | ×1 |  | `src/pi/service/runUsage.ts:33` |
| [`RunUsagePoll`](#interface-RunUsagePoll) | type | ×1 | ×1 |  | `src/pi/service/runUsage.ts:41-46` |
| [`RunUsageQuery`](#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `src/pi/service/runUsage.ts:36` |
| [`RunUsageReport`](#interface-RunUsageReport) | type | ×1 | ×1 | The latest usage update of a session's turns. | `src/pi/service/runUsage.ts:39` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/runUsage.ts:70` |

<a id="interface-RUN_USAGE_METHODS"></a>

**`RUN_USAGE_METHODS`** · `src/pi/service/runUsage.ts:33` · constant · ×1 files · ×1 uses

```ts
export const RUN_USAGE_METHODS
```

<a id="interface-RunUsagePoll"></a>

**`RunUsagePoll`** · `src/pi/service/runUsage.ts:41-46` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

<a id="interface-RunUsageQuery"></a>

**`RunUsageQuery`** · `src/pi/service/runUsage.ts:36` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

<a id="interface-RunUsageReport"></a>

**`RunUsageReport`** · `src/pi/service/runUsage.ts:39` · type · ×1 files · ×1 uses

```ts
export type RunUsageReport
```

The latest usage update of a session's turns.

<a id="interface-default"></a>

**`default`** · `src/pi/service/runUsage.ts:70` · unknown · ×1 files · ×1 uses
