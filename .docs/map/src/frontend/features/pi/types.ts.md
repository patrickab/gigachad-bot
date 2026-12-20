# `src/frontend/features/pi/types.ts`

Pi's own message, state, model, command and extension-dialog types as the UI reads them.

A subset of Pi RPC shapes; unknown roles and fields are ignored.

Consumes:
- conversation/tools/types.ts tool shapes

Provides:
- AgentMessage roles: user, assistant, toolResult, bashExecution, custom, compactionSummary, branchSummary
- PiState, PiModel, PiCommand
- ExtensionDialog select/confirm/input/editor, isDialogRequest

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md)

## Imported by

- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/ShellNotices.tsx`](ShellNotices.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CustomMessage`](#interface-CustomMessage) | interface | ×6 | ×16 | `details` is the sending extension's own data for its renderer, never sent to the model. | `src/frontend/features/pi/types.ts:51` |
| [`PiCommand`](#interface-PiCommand) | interface | ×4 | ×9 | `get_commands` row: extension command, prompt template or skill (`skill:&lt;name>`). | `src/frontend/features/pi/types.ts:64` |
| [`AgentMessage`](#interface-AgentMessage) | type | ×3 | ×6 |  | `src/frontend/features/pi/types.ts:54-61` |
| [`AssistantMessage`](#interface-AssistantMessage) | interface | ×2 | ×2 |  | `src/frontend/features/pi/types.ts:28-37` |
| [`ExtensionDialog`](#interface-ExtensionDialog) | type | ×2 | ×3 | An `extension_ui_request` dialog that blocks pi until answered (`select`, `confirm`, `input`, `editor`). | `src/frontend/features/pi/types.ts:79-83` |
| [`PiModel`](#interface-PiModel) | interface | ×2 | ×7 |  | `src/frontend/features/pi/types.ts:66` |
| [`ToolResultMessage`](#interface-ToolResultMessage) | interface | ×2 | ×2 |  | `src/frontend/features/pi/types.ts:39-47` |
| [`ToolRun`](../conversation/tools/types.ts.md#interface-ToolRun) | re-export | ×2 | ×4 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:11` |
| [`ImageContent`](../conversation/tools/types.ts.md#interface-ImageContent) | re-export | ×1 | ×2 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:11` |
| [`TextContent`](../conversation/tools/types.ts.md#interface-TextContent) | re-export | ×1 | ×1 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:11` |
| [`ToolCall`](../conversation/tools/types.ts.md#interface-ToolCall) | re-export | ×1 | ×1 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:11` |
| [`AssistantBlock`](#interface-AssistantBlock) | type | ×0 | ×0 |  | `src/frontend/features/pi/types.ts:15` |
| [`BashExecutionMessage`](#interface-BashExecutionMessage) | interface | ×0 | ×0 |  | `src/frontend/features/pi/types.ts:49` |
| [`CompactionSummaryMessage`](#interface-CompactionSummaryMessage) | interface | ×0 | ×0 |  | `src/frontend/features/pi/types.ts:52` |
| [`MediaImage`](../conversation/tools/types.ts.md#interface-MediaImage) | re-export | ×0 | ×0 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:11` |
| [`PiState`](#interface-PiState) | interface | ×0 | ×0 | `get_state` data. | `src/frontend/features/pi/types.ts:69-76` |
| [`ThinkingContent`](#interface-ThinkingContent) | interface | ×0 | ×0 |  | `src/frontend/features/pi/types.ts:13` |
| [`ToolImage`](../conversation/tools/types.ts.md#interface-ToolImage) | re-export | ×0 | ×0 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:11` |
| [`Usage`](#interface-Usage) | interface | ×0 | ×0 |  | `src/frontend/features/pi/types.ts:17-24` |
| [`UserMessage`](#interface-UserMessage) | interface | ×0 | ×0 |  | `src/frontend/features/pi/types.ts:26` |
| [`isDialogRequest`](#interface-isDialogRequest) | function | ×0 | ×0 | Whether `record` is an `extension_ui_request` that opens a dialog. | `src/frontend/features/pi/types.ts:88-90` |

<a id="interface-CustomMessage"></a>

**`CustomMessage`** · `src/frontend/features/pi/types.ts:51` · interface · ×6 files · ×16 uses

```ts
export interface CustomMessage
```

`details` is the sending extension's own data for its renderer, never sent to the model.

<a id="interface-PiCommand"></a>

**`PiCommand`** · `src/frontend/features/pi/types.ts:64` · interface · ×4 files · ×9 uses

```ts
export interface PiCommand
```

`get_commands` row: extension command, prompt template or skill (`skill:<name>`).

<a id="interface-AgentMessage"></a>

**`AgentMessage`** · `src/frontend/features/pi/types.ts:54-61` · type · ×3 files · ×6 uses

```ts
export type AgentMessage
```

<a id="interface-AssistantMessage"></a>

**`AssistantMessage`** · `src/frontend/features/pi/types.ts:28-37` · interface · ×2 files · ×2 uses

```ts
export interface AssistantMessage
```

<a id="interface-ExtensionDialog"></a>

**`ExtensionDialog`** · `src/frontend/features/pi/types.ts:79-83` · type · ×2 files · ×3 uses

```ts
export type ExtensionDialog
```

An `extension_ui_request` dialog that blocks pi until answered (`select`, `confirm`, `input`, `editor`).

<a id="interface-PiModel"></a>

**`PiModel`** · `src/frontend/features/pi/types.ts:66` · interface · ×2 files · ×7 uses

```ts
export interface PiModel
```

<a id="interface-ToolResultMessage"></a>

**`ToolResultMessage`** · `src/frontend/features/pi/types.ts:39-47` · interface · ×2 files · ×2 uses

```ts
export interface ToolResultMessage
```

<a id="interface-ToolRun"></a>

**`ToolRun`** · `src/frontend/features/pi/types.ts:11` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ToolRun)

<a id="interface-ImageContent"></a>

**`ImageContent`** · `src/frontend/features/pi/types.ts:11` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ImageContent)

<a id="interface-TextContent"></a>

**`TextContent`** · `src/frontend/features/pi/types.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-TextContent)

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/frontend/features/pi/types.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ToolCall)

<a id="interface-AssistantBlock"></a>

**`AssistantBlock`** · `src/frontend/features/pi/types.ts:15` · type · ×0 files · ×0 uses

```ts
export type AssistantBlock
```

<a id="interface-BashExecutionMessage"></a>

**`BashExecutionMessage`** · `src/frontend/features/pi/types.ts:49` · interface · ×0 files · ×0 uses

```ts
export interface BashExecutionMessage
```

<a id="interface-CompactionSummaryMessage"></a>

**`CompactionSummaryMessage`** · `src/frontend/features/pi/types.ts:52` · interface · ×0 files · ×0 uses

```ts
export interface CompactionSummaryMessage
```

<a id="interface-MediaImage"></a>

**`MediaImage`** · `src/frontend/features/pi/types.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-MediaImage)

<a id="interface-PiState"></a>

**`PiState`** · `src/frontend/features/pi/types.ts:69-76` · interface · ×0 files · ×0 uses

```ts
export interface PiState
```

`get_state` data.

<a id="interface-ThinkingContent"></a>

**`ThinkingContent`** · `src/frontend/features/pi/types.ts:13` · interface · ×0 files · ×0 uses

```ts
export interface ThinkingContent
```

<a id="interface-ToolImage"></a>

**`ToolImage`** · `src/frontend/features/pi/types.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ToolImage)

<a id="interface-Usage"></a>

**`Usage`** · `src/frontend/features/pi/types.ts:17-24` · interface · ×0 files · ×0 uses

```ts
export interface Usage
```

<a id="interface-UserMessage"></a>

**`UserMessage`** · `src/frontend/features/pi/types.ts:26` · interface · ×0 files · ×0 uses

```ts
export interface UserMessage
```

<a id="interface-isDialogRequest"></a>

**`isDialogRequest`** · `src/frontend/features/pi/types.ts:88-90` · function · ×0 files · ×0 uses

```ts
export function isDialogRequest(record: { type: string; method?: unknown }): record is { type: "extension_ui_request" } & ExtensionDialog
```

Whether `record` is an `extension_ui_request` that opens a dialog.
