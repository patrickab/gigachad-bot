# `src/frontend/lib/client/state/threadTypes.ts`

Defines the thread and transcript shapes every agent view renders, whichever engine runs the thread.

Views depend on these shapes instead of the wire format of the agent engine, so a change of that format stops at the mapping in `transcript.ts`.

Consumes:
- The hand-kept wire shapes of `lib/domain/threads.ts`

Provides:
- The transcript a view shows, and the bookkeeping that events are folded into
- The thread types features may use, passed on from `lib/domain/threads.ts`

Invariants:
- Features do not use the engine's wire items or events directly
- The streaming item is not among the finished items
- Shown status lines are derived from the engine's and the tool servers' lines and are never set directly

Facts:
- A tool call, its result, its live output and its nested calls can arrive in any order, so each part of the stored pair is optional
- The kept turn and time per item exist to set checkpoints and place UI-only parts again when those arrive later
- An activity of null means nothing runs or it is not known

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](transcript.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Transcript`](#interface-Transcript) | interface | ×9 | ×14 |  | `src/frontend/lib/client/state/threadTypes.ts:17-24` |
| [`ThreadState`](#interface-ThreadState) | interface | ×2 | ×25 | The transcript plus the call bookkeeping that merges tool calls with their results. | `src/frontend/lib/client/state/threadTypes.ts:35-60` |
| [`ThreadSummary`](../../domain/threads.ts.md#interface-ThreadSummary) | re-export | ×2 | ×14 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`CheckpointId`](../../domain/threads.ts.md#interface-CheckpointId) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`Dialog`](#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: an extension dialog (select, confirm, input). | `src/frontend/lib/client/state/threadTypes.ts:15` |
| [`EarlierItems`](#interface-EarlierItems) | interface | ×1 | ×2 | What the loaded transcript leaves out at its start. | `src/frontend/lib/client/state/threadTypes.ts:27-32` |
| [`Harness`](../../domain/threads.ts.md#interface-Harness) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`ThreadImage`](../../domain/threads.ts.md#interface-ThreadImage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThreadItem`](../../domain/threads.ts.md#interface-ThreadItem) | re-export | ×1 | ×22 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThreadSearchResult`](../../domain/threads.ts.md#interface-ThreadSearchResult) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`ThreadUsage`](../../domain/threads.ts.md#interface-ThreadUsage) | re-export | ×1 | ×6 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`TimedStatusText`](#interface-TimedStatusText) | interface | ×1 | ×2 |  | `src/frontend/lib/client/state/threadTypes.ts:62-65` |
| [`ToolCallPair`](#interface-ToolCallPair) | interface | ×1 | ×4 |  | `src/frontend/lib/client/state/threadTypes.ts:67-77` |
| [`Capability`](../../domain/threads.ts.md#interface-Capability) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`Checkpoint`](../../domain/threads.ts.md#interface-Checkpoint) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`ContextBreakdown`](../../domain/threads.ts.md#interface-ContextBreakdown) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`ContextUsage`](../../domain/threads.ts.md#interface-ContextUsage) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`Cursor`](../../domain/threads.ts.md#interface-Cursor) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`ImportedFrom`](../../domain/threads.ts.md#interface-ImportedFrom) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`Json`](../../domain/threads.ts.md#interface-Json) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`Model`](../../domain/threads.ts.md#interface-Model) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`ModelRef`](../../domain/threads.ts.md#interface-ModelRef) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:9` |
| [`NestedToolCall`](../../domain/threads.ts.md#interface-NestedToolCall) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`NoticeAction`](../../domain/threads.ts.md#interface-NoticeAction) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`NoticeLevel`](../../domain/threads.ts.md#interface-NoticeLevel) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`OutgoingImage`](../../domain/threads.ts.md#interface-OutgoingImage) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`PendingMessage`](../../domain/threads.ts.md#interface-PendingMessage) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`SendMode`](../../domain/threads.ts.md#interface-SendMode) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`SkillSummary`](../../domain/threads.ts.md#interface-SkillSummary) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`TakenBackMessage`](../../domain/threads.ts.md#interface-TakenBackMessage) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThinkingLevel`](../../domain/threads.ts.md#interface-ThinkingLevel) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThreadActivity`](../../domain/threads.ts.md#interface-ThreadActivity) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThreadCommand`](../../domain/threads.ts.md#interface-ThreadCommand) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThreadContextFold`](../../domain/threads.ts.md#interface-ThreadContextFold) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThreadId`](../../domain/threads.ts.md#interface-ThreadId) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:10` |
| [`ThreadStatus`](../../domain/threads.ts.md#interface-ThreadStatus) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`ToolResult`](../../domain/threads.ts.md#interface-ToolResult) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`ToolStatusLine`](../../domain/threads.ts.md#interface-ToolStatusLine) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`TurnId`](../../domain/threads.ts.md#interface-TurnId) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`UiPart`](../../domain/threads.ts.md#interface-UiPart) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |
| [`UsageMeter`](../../domain/threads.ts.md#interface-UsageMeter) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:11` |

<a id="interface-Transcript"></a>

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:17-24` · interface · ×9 files · ×14 uses

```ts
export interface Transcript
```

<a id="interface-ThreadState"></a>

**`ThreadState`** · `src/frontend/lib/client/state/threadTypes.ts:35-60` · interface · ×2 files · ×25 uses

```ts
export interface ThreadState
```

The transcript plus the call bookkeeping that merges tool calls with their results.

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×2 files · ×14 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadSummary)

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-CheckpointId)

<a id="interface-Dialog"></a>

**`Dialog`** · `src/frontend/lib/client/state/threadTypes.ts:15` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: an extension dialog (select, confirm, input).

<a id="interface-EarlierItems"></a>

**`EarlierItems`** · `src/frontend/lib/client/state/threadTypes.ts:27-32` · interface · ×1 files · ×2 uses

```ts
export interface EarlierItems
```

What the loaded transcript leaves out at its start.

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Harness)

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadImage)

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×1 files · ×22 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadItem)

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadSearchResult)

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×1 files · ×6 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadUsage)

<a id="interface-TimedStatusText"></a>

**`TimedStatusText`** · `src/frontend/lib/client/state/threadTypes.ts:62-65` · interface · ×1 files · ×2 uses

```ts
export interface TimedStatusText
```

<a id="interface-ToolCallPair"></a>

**`ToolCallPair`** · `src/frontend/lib/client/state/threadTypes.ts:67-77` · interface · ×1 files · ×4 uses

```ts
export interface ToolCallPair
```

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Capability)

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Checkpoint)

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ContextBreakdown)

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ContextUsage)

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Cursor)

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ImportedFrom)

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Json)

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Model)

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/client/state/threadTypes.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ModelRef)

<a id="interface-NestedToolCall"></a>

**`NestedToolCall`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-NestedToolCall)

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-NoticeAction)

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-NoticeLevel)

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-OutgoingImage)

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-PendingMessage)

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-SendMode)

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-SkillSummary)

<a id="interface-TakenBackMessage"></a>

**`TakenBackMessage`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-TakenBackMessage)

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThinkingLevel)

<a id="interface-ThreadActivity"></a>

**`ThreadActivity`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadActivity)

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadCommand)

<a id="interface-ThreadContextFold"></a>

**`ThreadContextFold`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadContextFold)

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/client/state/threadTypes.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadId)

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadStatus)

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ToolResult)

<a id="interface-ToolStatusLine"></a>

**`ToolStatusLine`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ToolStatusLine)

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-TurnId)

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-UiPart)

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/lib/client/state/threadTypes.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-UsageMeter)
