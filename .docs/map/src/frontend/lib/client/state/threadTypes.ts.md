# `src/frontend/lib/client/state/threadTypes.ts`

The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from…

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
| [`Transcript`](#interface-Transcript) | interface | ×9 | ×16 |  | `src/frontend/lib/client/state/threadTypes.ts:14-21` |
| [`ThreadState`](#interface-ThreadState) | interface | ×2 | ×13 | The transcript plus the call bookkeeping that merges tool calls with their results. | `src/frontend/lib/client/state/threadTypes.ts:24-37` |
| [`ThreadSummary`](../../domain/threads.ts.md#interface-ThreadSummary) | re-export | ×2 | ×16 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`CheckpointId`](../../domain/threads.ts.md#interface-CheckpointId) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`Dialog`](#interface-Dialog) | type | ×1 | ×1 | An open request for the user's answer: a secret request or an extension dialog (select, confirm, input). | `src/frontend/lib/client/state/threadTypes.ts:12` |
| [`Harness`](../../domain/threads.ts.md#interface-Harness) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`HarnessUsage`](../../domain/threads.ts.md#interface-HarnessUsage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`ThreadImage`](../../domain/threads.ts.md#interface-ThreadImage) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ThreadItem`](../../domain/threads.ts.md#interface-ThreadItem) | re-export | ×1 | ×15 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ThreadSearchResult`](../../domain/threads.ts.md#interface-ThreadSearchResult) | re-export | ×1 | ×1 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ThreadUsage`](../../domain/threads.ts.md#interface-ThreadUsage) | re-export | ×1 | ×3 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:8` |
| [`ToolCallPair`](#interface-ToolCallPair) | interface | ×1 | ×3 |  | `src/frontend/lib/client/state/threadTypes.ts:39-42` |
| [`Capability`](../../domain/threads.ts.md#interface-Capability) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`Checkpoint`](../../domain/threads.ts.md#interface-Checkpoint) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`ContextUsage`](../../domain/threads.ts.md#interface-ContextUsage) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`Cursor`](../../domain/threads.ts.md#interface-Cursor) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`ImportedFrom`](../../domain/threads.ts.md#interface-ImportedFrom) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`Json`](../../domain/threads.ts.md#interface-Json) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`Model`](../../domain/threads.ts.md#interface-Model) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`ModelRef`](../../domain/threads.ts.md#interface-ModelRef) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`OutgoingImage`](../../domain/threads.ts.md#interface-OutgoingImage) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:6` |
| [`SendMode`](../../domain/threads.ts.md#interface-SendMode) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ThinkingLevel`](../../domain/threads.ts.md#interface-ThinkingLevel) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ThreadCommand`](../../domain/threads.ts.md#interface-ThreadCommand) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ThreadId`](../../domain/threads.ts.md#interface-ThreadId) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ThreadStatus`](../../domain/threads.ts.md#interface-ThreadStatus) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:7` |
| [`ToolResult`](../../domain/threads.ts.md#interface-ToolResult) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:8` |
| [`UiPart`](../../domain/threads.ts.md#interface-UiPart) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:8` |
| [`UsageMeter`](../../domain/threads.ts.md#interface-UsageMeter) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/lib/client/state/threadTypes.ts:8` |

<a id="interface-Transcript"></a>

**`Transcript`** · `src/frontend/lib/client/state/threadTypes.ts:14-21` · interface · ×9 files · ×16 uses

```ts
export interface Transcript
```

<a id="interface-ThreadState"></a>

**`ThreadState`** · `src/frontend/lib/client/state/threadTypes.ts:24-37` · interface · ×2 files · ×13 uses

```ts
export interface ThreadState
```

The transcript plus the call bookkeeping that merges tool calls with their results.

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×2 files · ×16 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadSummary)

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-CheckpointId)

<a id="interface-Dialog"></a>

**`Dialog`** · `src/frontend/lib/client/state/threadTypes.ts:12` · type · ×1 files · ×1 uses

```ts
export type Dialog
```

An open request for the user's answer: a secret request or an extension dialog (select, confirm, input).

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Harness)

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-HarnessUsage)

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadImage)

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×1 files · ×15 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadItem)

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadSearchResult)

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/client/state/threadTypes.ts:8` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadUsage)

<a id="interface-ToolCallPair"></a>

**`ToolCallPair`** · `src/frontend/lib/client/state/threadTypes.ts:39-42` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallPair
```

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Capability)

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Checkpoint)

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ContextUsage)

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Cursor)

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ImportedFrom)

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Json)

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-Model)

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ModelRef)

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/client/state/threadTypes.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-OutgoingImage)

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-SendMode)

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThinkingLevel)

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadCommand)

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadId)

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/client/state/threadTypes.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ThreadStatus)

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/client/state/threadTypes.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-ToolResult)

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/client/state/threadTypes.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-UiPart)

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/lib/client/state/threadTypes.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md#interface-UsageMeter)
