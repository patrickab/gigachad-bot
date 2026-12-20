# `src/frontend/features/threads/types.ts`

The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/FoldedContext.tsx`](../pi/FoldedContext.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/btw.ts`](../pi/btw.ts.md)
- [`src/frontend/features/pi/contextUsage.ts`](../pi/contextUsage.ts.md)
- [`src/frontend/features/pi/notifications.ts`](../pi/notifications.ts.md)
- [`src/frontend/features/pi/openFile.tsx`](../pi/openFile.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)
- [`src/frontend/features/pi/subagents.ts`](../pi/subagents.ts.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](../pi/useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/threads/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/features/threads/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](threadSessions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/features/threads/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadReviewTarget.ts`](useThreadReviewTarget.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadItem`](../../lib/domain/threads.ts.md#interface-ThreadItem) | re-export | ×10 | ×58 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ThreadSummary`](../../lib/domain/threads.ts.md#interface-ThreadSummary) | re-export | ×9 | ×29 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`Transcript`](#interface-Transcript) | interface | ×9 | ×16 |  | `src/frontend/features/threads/types.ts:14-21` |
| [`CheckpointId`](../../lib/domain/threads.ts.md#interface-CheckpointId) | re-export | ×4 | ×7 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`OutgoingImage`](../../lib/domain/threads.ts.md#interface-OutgoingImage) | re-export | ×4 | ×7 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Harness`](../../lib/domain/threads.ts.md#interface-Harness) | re-export | ×3 | ×11 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`ModelRef`](../../lib/domain/threads.ts.md#interface-ModelRef) | re-export | ×3 | ×9 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`ThreadImage`](../../lib/domain/threads.ts.md#interface-ThreadImage) | re-export | ×3 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`Json`](../../lib/domain/threads.ts.md#interface-Json) | re-export | ×2 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`SendMode`](../../lib/domain/threads.ts.md#interface-SendMode) | re-export | ×2 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ThreadState`](#interface-ThreadState) | interface | ×2 | ×13 | The transcript plus the call bookkeeping that merges tool calls with their results. | `src/frontend/features/threads/types.ts:24-37` |
| [`ThreadStatus`](../../lib/domain/threads.ts.md#interface-ThreadStatus) | re-export | ×2 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ContextUsage`](../../lib/domain/threads.ts.md#interface-ContextUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Dialog`](#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: a secret request or an extension dialog (select, confirm, input). | `src/frontend/features/threads/types.ts:12` |
| [`HarnessUsage`](../../lib/domain/threads.ts.md#interface-HarnessUsage) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Model`](../../lib/domain/threads.ts.md#interface-Model) | re-export | ×1 | ×2 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`ThreadCommand`](../../lib/domain/threads.ts.md#interface-ThreadCommand) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ThreadId`](../../lib/domain/threads.ts.md#interface-ThreadId) | re-export | ×1 | ×4 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ThreadSearchResult`](../../lib/domain/threads.ts.md#interface-ThreadSearchResult) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ThreadUsage`](../../lib/domain/threads.ts.md#interface-ThreadUsage) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:8` |
| [`ToolCallPair`](#interface-ToolCallPair) | interface | ×1 | ×3 |  | `src/frontend/features/threads/types.ts:39-42` |
| [`Capability`](../../lib/domain/threads.ts.md#interface-Capability) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Checkpoint`](../../lib/domain/threads.ts.md#interface-Checkpoint) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`Cursor`](../../lib/domain/threads.ts.md#interface-Cursor) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`ImportedFrom`](../../lib/domain/threads.ts.md#interface-ImportedFrom) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:6` |
| [`ThinkingLevel`](../../lib/domain/threads.ts.md#interface-ThinkingLevel) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:7` |
| [`ToolResult`](../../lib/domain/threads.ts.md#interface-ToolResult) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:8` |
| [`UiPart`](../../lib/domain/threads.ts.md#interface-UiPart) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:8` |
| [`UsageMeter`](../../lib/domain/threads.ts.md#interface-UsageMeter) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/types.ts:8` |

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/features/threads/types.ts:7` · re-export · ×10 files · ×58 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadItem)

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/features/threads/types.ts:7` · re-export · ×9 files · ×29 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadSummary)

<a id="interface-Transcript"></a>

**`Transcript`** · `src/frontend/features/threads/types.ts:14-21` · interface · ×9 files · ×16 uses

```ts
export interface Transcript
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/features/threads/types.ts:6` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-CheckpointId)

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/features/threads/types.ts:6` · re-export · ×4 files · ×7 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-OutgoingImage)

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/features/threads/types.ts:6` · re-export · ×3 files · ×11 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-Harness)

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/features/threads/types.ts:6` · re-export · ×3 files · ×9 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ModelRef)

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/features/threads/types.ts:7` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadImage)

<a id="interface-Json"></a>

**`Json`** · `src/frontend/features/threads/types.ts:6` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-Json)

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/features/threads/types.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-SendMode)

<a id="interface-ThreadState"></a>

**`ThreadState`** · `src/frontend/features/threads/types.ts:24-37` · interface · ×2 files · ×13 uses

```ts
export interface ThreadState
```

The transcript plus the call bookkeeping that merges tool calls with their results.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/features/threads/types.ts:7` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadStatus)

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/features/threads/types.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ContextUsage)

<a id="interface-Dialog"></a>

**`Dialog`** · `src/frontend/features/threads/types.ts:12` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: a secret request or an extension dialog (select, confirm, input).

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/frontend/features/threads/types.ts:6` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-HarnessUsage)

<a id="interface-Model"></a>

**`Model`** · `src/frontend/features/threads/types.ts:6` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-Model)

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/features/threads/types.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadCommand)

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/features/threads/types.ts:7` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadId)

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/features/threads/types.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadSearchResult)

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/features/threads/types.ts:8` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThreadUsage)

<a id="interface-ToolCallPair"></a>

**`ToolCallPair`** · `src/frontend/features/threads/types.ts:39-42` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallPair
```

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/features/threads/types.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-Capability)

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/features/threads/types.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-Checkpoint)

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/features/threads/types.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-Cursor)

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/features/threads/types.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ImportedFrom)

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/features/threads/types.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ThinkingLevel)

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/features/threads/types.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ToolResult)

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/features/threads/types.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-UiPart)

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/features/threads/types.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-UsageMeter)
