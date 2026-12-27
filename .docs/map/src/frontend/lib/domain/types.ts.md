# `src/frontend/lib/domain/types.ts`

Shared types of the chat (messages, attachments, tool calls), the model catalogue and what an agent tab shows

These are the types used across features that belong to no single one; those of agent threads live separately in the same folder.

Consumes:
- The generated API schema for the chat request, model lists, configuration and usage
- Saved chats, tool call records and stream payloads, which have no schema

Provides:
- The chat message shape, saved and live
- The tools the chat may offer a model
- The Plotly figure type and its object guard

Invariants:
- `Message` and `Usage` must stay type aliases: an interface does not fit the schema's loose dictionaries of a saved chat
- Only the listed tool names may be offered to a model; a saved chat may name others and must still render

Facts:
- A tool result carries no arguments or status: the browser keeps the arguments it has and derives the status
- An attachment with `vaultPath` has no copy: a send reads it again while it is active and not `missing`; `missing` marks a source that was not found, any other failed read keeps the last content
- An agent tab may still name an old Pi session instead of a thread, until that session is imported
- A tool call belongs to the assistant message it interrupted and is no turn of its own, which keeps pair positions and branches intact

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/utils.ts`](../utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/content/AssistantChat.tsx`](../../components/content/AssistantChat.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](../../features/chat/ChatPair.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../../features/chat/messages/ChatMessage.tsx.md)
- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](../../features/chat/messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/chat/toolRun.tsx`](../../features/chat/toolRun.tsx.md)
- [`src/frontend/features/chat/tools.ts`](../../features/chat/tools.ts.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](../../features/chat/useEnabledTools.ts.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../../features/conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/attachments.ts`](../../features/conversation/attachments.ts.md)
- [`src/frontend/features/conversation/composer/AttachmentChip.tsx`](../../features/conversation/composer/AttachmentChip.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingAttach.tsx`](../../features/conversation/composer/DrawingAttach.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](../../features/conversation/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../../features/conversation/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/conversation/preview/NeovimAttachment.tsx`](../../features/conversation/preview/NeovimAttachment.tsx.md)
- [`src/frontend/features/conversation/useAttachmentLabel.ts`](../../features/conversation/useAttachmentLabel.ts.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](../../features/mobile/chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../../features/mobile/chat/useChatSession.ts.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/notebook/outputRenderers.tsx`](../../features/notebook/outputRenderers.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](../../features/settings/useModelSettings.tsx.md)
- [`src/frontend/lib/chatTurn.ts`](../chatTurn.ts.md)
- [`src/frontend/lib/client/api/chat.ts`](../client/api/chat.ts.md)
- [`src/frontend/lib/client/api/fileroots.ts`](../client/api/fileroots.ts.md)
- [`src/frontend/lib/client/api/models.ts`](../client/api/models.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](../client/api/projects.ts.md)
- [`src/frontend/lib/client/api/references.ts`](../client/api/references.ts.md)
- [`src/frontend/lib/client/api/system.ts`](../client/api/system.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](../client/api/uploads.ts.md)
- [`src/frontend/lib/client/http/streaming.ts`](../client/http/streaming.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../client/state/resources.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](fileContent.ts.md)
- [`src/frontend/lib/domain/histories.ts`](histories.ts.md)
- [`src/frontend/lib/domain/pairs.ts`](pairs.ts.md)
- [`src/frontend/lib/models.ts`](../models.ts.md)
- [`src/frontend/lib/toolCalls.ts`](../toolCalls.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Attachment`](#interface-Attachment) | interface | ×25 | ×97 |  | `src/frontend/lib/domain/types.ts:19-38` |
| [`Message`](#interface-Message) | type | ×15 | ×89 |  | `src/frontend/lib/domain/types.ts:152-159` |
| [`ModelsResponse`](#interface-ModelsResponse) | type | ×9 | ×23 |  | `src/frontend/lib/domain/types.ts:172` |
| [`PlotFigure`](#interface-PlotFigure) | interface | ×9 | ×14 | Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior. | `src/frontend/lib/domain/types.ts:56-60` |
| [`Usage`](#interface-Usage) | type | ×9 | ×21 | `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat | `src/frontend/lib/domain/types.ts:13-17` |
| [`ChatRequest`](#interface-ChatRequest) | type | ×6 | ×12 | The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional,… | `src/frontend/lib/domain/types.ts:168-170` |
| [`ToolCallRecord`](#interface-ToolCallRecord) | interface | ×6 | ×16 | A tool invocation the model made on its own, rendered as its own chat element. Unlike a QA pair it has no user turn: it… | `src/frontend/lib/domain/types.ts:118-129` |
| [`ModelProvider`](#interface-ModelProvider) | type | ×5 | ×16 |  | `src/frontend/lib/domain/types.ts:179` |
| [`ModelDefaults`](#interface-ModelDefaults) | type | ×4 | ×10 |  | `src/frontend/lib/domain/types.ts:177` |
| [`PiCatalog`](#interface-PiCatalog) | type | ×3 | ×8 |  | `src/frontend/lib/domain/types.ts:181` |
| [`PiView`](#interface-PiView) | type | ×3 | ×4 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:194-196` |
| [`ProviderUsageReport`](#interface-ProviderUsageReport) | type | ×3 | ×5 |  | `src/frontend/lib/domain/types.ts:185` |
| [`ToolName`](#interface-ToolName) | type | ×3 | ×7 | The tools this build can actually offer the model. | `src/frontend/lib/domain/types.ts:41` |
| [`PromptMeta`](#interface-PromptMeta) | type | ×2 | ×5 |  | `src/frontend/lib/domain/types.ts:187` |
| [`BackendConfig`](#interface-BackendConfig) | type | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:183` |
| [`ReasoningLevels`](#interface-ReasoningLevels) | type | ×1 | ×1 | Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason. | `src/frontend/lib/domain/types.ts:175` |
| [`SandboxOutputRecord`](#interface-SandboxOutputRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:138-143` |
| [`SandboxToolResultRecord`](#interface-SandboxToolResultRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:145-150` |
| [`ToolCallProgress`](#interface-ToolCallProgress) | interface | ×1 | ×3 | `tool_progress` SSE payload: an updated timeline for a running tool. | `src/frontend/lib/domain/types.ts:90-93` |
| [`ToolCallResult`](#interface-ToolCallResult) | interface | ×1 | ×3 | `tool_result` SSE payload: every field is always present on the wire. It carries no arguments or status, so the browser… | `src/frontend/lib/domain/types.ts:104-113` |
| [`ToolCallStarted`](#interface-ToolCallStarted) | interface | ×1 | ×3 | `tool_call` SSE payload: the call the model made, before it runs. | `src/frontend/lib/domain/types.ts:96-100` |
| [`ToolSource`](#interface-ToolSource) | interface | ×1 | ×1 | A cited source as it reaches the browser: the backend strips the model-only evidence `content` from every source before… | `src/frontend/lib/domain/types.ts:49-53` |
| [`isPlotFigure`](#interface-isPlotFigure) | function | ×1 | ×1 | Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects. | `src/frontend/lib/domain/types.ts:63-65` |

<a id="interface-Attachment"></a>

**`Attachment`** · `src/frontend/lib/domain/types.ts:19-38` · interface · ×25 files · ×97 uses

```ts
export interface Attachment
```

<a id="interface-Message"></a>

**`Message`** · `src/frontend/lib/domain/types.ts:152-159` · type · ×15 files · ×89 uses

```ts
export type Message
```

<a id="interface-ModelsResponse"></a>

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:172` · type · ×9 files · ×23 uses

```ts
export type ModelsResponse
```

<a id="interface-PlotFigure"></a>

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:56-60` · interface · ×9 files · ×14 uses

```ts
export interface PlotFigure
```

Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior.

<a id="interface-Usage"></a>

**`Usage`** · `src/frontend/lib/domain/types.ts:13-17` · type · ×9 files · ×21 uses

```ts
export type Usage
```

`Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat

<a id="interface-ChatRequest"></a>

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:168-170` · type · ×6 files · ×12 uses

```ts
export type ChatRequest
```

The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional, prior
messages are role and content pairs, and only `ToolName`s may be offered; empty or absent `tools` means a tool-free completion.

<a id="interface-ToolCallRecord"></a>

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:118-129` · interface · ×6 files · ×16 uses

```ts
export interface ToolCallRecord
```

A tool invocation the model made on its own, rendered as its own chat element.
 Unlike a QA pair it has no user turn: it is produced mid-answer and belongs to the
 assistant message it interrupted, so pair indexing and branching stay untouched.

<a id="interface-ModelProvider"></a>

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:179` · type · ×5 files · ×16 uses

```ts
export type ModelProvider
```

<a id="interface-ModelDefaults"></a>

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:177` · type · ×4 files · ×10 uses

```ts
export type ModelDefaults
```

<a id="interface-PiCatalog"></a>

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:181` · type · ×3 files · ×8 uses

```ts
export type PiCatalog
```

<a id="interface-PiView"></a>

**`PiView`** · `src/frontend/lib/domain/types.ts:194-196` · type · ×3 files · ×4 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null until its
first message creates one. Legacy: a tab naming a Pi session from before agent threads (`sessionId`), read only until that
session is imported as a thread.

<a id="interface-ProviderUsageReport"></a>

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:185` · type · ×3 files · ×5 uses

```ts
export type ProviderUsageReport
```

<a id="interface-ToolName"></a>

**`ToolName`** · `src/frontend/lib/domain/types.ts:41` · type · ×3 files · ×7 uses

```ts
export type ToolName
```

The tools this build can actually offer the model.

<a id="interface-PromptMeta"></a>

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:187` · type · ×2 files · ×5 uses

```ts
export type PromptMeta
```

<a id="interface-BackendConfig"></a>

**`BackendConfig`** · `src/frontend/lib/domain/types.ts:183` · type · ×1 files · ×1 uses

```ts
export type BackendConfig
```

<a id="interface-ReasoningLevels"></a>

**`ReasoningLevels`** · `src/frontend/lib/domain/types.ts:175` · type · ×1 files · ×1 uses

```ts
export type ReasoningLevels
```

Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason.

<a id="interface-SandboxOutputRecord"></a>

**`SandboxOutputRecord`** · `src/frontend/lib/domain/types.ts:138-143` · interface · ×1 files · ×1 uses

```ts
export interface SandboxOutputRecord
```

<a id="interface-SandboxToolResultRecord"></a>

**`SandboxToolResultRecord`** · `src/frontend/lib/domain/types.ts:145-150` · interface · ×1 files · ×1 uses

```ts
export interface SandboxToolResultRecord
```

<a id="interface-ToolCallProgress"></a>

**`ToolCallProgress`** · `src/frontend/lib/domain/types.ts:90-93` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallProgress
```

`tool_progress` SSE payload: an updated timeline for a running tool.

<a id="interface-ToolCallResult"></a>

**`ToolCallResult`** · `src/frontend/lib/domain/types.ts:104-113` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallResult
```

`tool_result` SSE payload: every field is always present on the wire. It carries no
 arguments or status, so the browser keeps the arguments it already has and derives status.

<a id="interface-ToolCallStarted"></a>

**`ToolCallStarted`** · `src/frontend/lib/domain/types.ts:96-100` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallStarted
```

`tool_call` SSE payload: the call the model made, before it runs.

<a id="interface-ToolSource"></a>

**`ToolSource`** · `src/frontend/lib/domain/types.ts:49-53` · interface · ×1 files · ×1 uses

```ts
export interface ToolSource
```

A cited source as it reaches the browser: the backend strips the model-only evidence
 `content` from every source before emitting the result event.

<a id="interface-isPlotFigure"></a>

**`isPlotFigure`** · `src/frontend/lib/domain/types.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function isPlotFigure(value: unknown): value is PlotFigure
```

Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects.
