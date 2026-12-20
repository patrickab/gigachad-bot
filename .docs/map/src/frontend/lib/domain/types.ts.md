# `src/frontend/lib/domain/types.ts`

The frontend's shared domain types: chat usage and messages, model catalogs, workspace views (Pi, learn) and the shapes…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)
- [`src/frontend/lib/utils.ts`](../utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/components/content/AssistantChat.tsx`](../../components/content/AssistantChat.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](../../features/chat/ChatPair.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../../features/chat/EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/composer/AttachmentChip.tsx`](../../features/chat/composer/AttachmentChip.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](../../features/chat/composer/ChatInput.tsx.md)
- [`src/frontend/features/chat/composer/DrawingAttach.tsx`](../../features/chat/composer/DrawingAttach.tsx.md)
- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](../../features/chat/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/chat/composer/useDraftAttachments.ts`](../../features/chat/composer/useDraftAttachments.ts.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../../features/chat/messages/ChatMessage.tsx.md)
- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](../../features/chat/messages/MessageAttachments.tsx.md)
- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](../../features/chat/messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentHoverCard.tsx`](../../features/chat/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](../../features/chat/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentView.tsx`](../../features/chat/preview/AttachmentView.tsx.md)
- [`src/frontend/features/chat/preview/NeovimAttachment.tsx`](../../features/chat/preview/NeovimAttachment.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/chat/toolRun.tsx`](../../features/chat/toolRun.tsx.md)
- [`src/frontend/features/chat/tools.ts`](../../features/chat/tools.ts.md)
- [`src/frontend/features/chat/useAttachmentLabel.ts`](../../features/chat/useAttachmentLabel.ts.md)
- [`src/frontend/features/chat/useChatConfig.ts`](../../features/chat/useChatConfig.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/useEditorView.ts`](../../features/editor/useEditorView.ts.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/learn/LearnModel.tsx`](../../features/learn/LearnModel.tsx.md)
- [`src/frontend/features/learn/LearnPlanButton.tsx`](../../features/learn/LearnPlanButton.tsx.md)
- [`src/frontend/features/learn/LearnProvider.tsx`](../../features/learn/LearnProvider.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/learn/LearnSurface.tsx`](../../features/learn/LearnSurface.tsx.md)
- [`src/frontend/features/learn/bridge.ts`](../../features/learn/bridge.ts.md)
- [`src/frontend/features/learn/items.ts`](../../features/learn/items.ts.md)
- [`src/frontend/features/learn/model.ts`](../../features/learn/model.ts.md)
- [`src/frontend/features/learn/useLearnPanels.ts`](../../features/learn/useLearnPanels.ts.md)
- [`src/frontend/features/learn/useLearnSessions.ts`](../../features/learn/useLearnSessions.ts.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](../../features/mobile/chat/ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../../features/mobile/chat/useChatSession.ts.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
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
- [`src/frontend/lib/client/api/learn.ts`](../client/api/learn.ts.md)
- [`src/frontend/lib/client/api/models.ts`](../client/api/models.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](../client/api/projects.ts.md)
- [`src/frontend/lib/client/api/references.ts`](../client/api/references.ts.md)
- [`src/frontend/lib/client/api/system.ts`](../client/api/system.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](../client/api/uploads.ts.md)
- [`src/frontend/lib/client/http/streaming.ts`](../client/http/streaming.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../client/state/resources.ts.md)
- [`src/frontend/lib/domain/histories.ts`](histories.ts.md)
- [`src/frontend/lib/domain/pairs.ts`](pairs.ts.md)
- [`src/frontend/lib/models.ts`](../models.ts.md)
- [`src/frontend/lib/toolCalls.ts`](../toolCalls.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Attachment`](#interface-Attachment) | interface | ×23 | ×74 |  | `src/frontend/lib/domain/types.ts:19-34` |
| [`Message`](#interface-Message) | type | ×14 | ×67 |  | `src/frontend/lib/domain/types.ts:166-173` |
| [`ModelsResponse`](#interface-ModelsResponse) | type | ×10 | ×24 |  | `src/frontend/lib/domain/types.ts:186` |
| [`LearnView`](#interface-LearnView) | type | ×9 | ×24 | What a learn tab shows in LearnHarness's shared frame. | `src/frontend/lib/domain/types.ts:213-217` |
| [`Usage`](#interface-Usage) | type | ×9 | ×21 | `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat | `src/frontend/lib/domain/types.ts:13-17` |
| [`ToolCallRecord`](#interface-ToolCallRecord) | interface | ×7 | ×16 | A tool invocation the model made on its own, rendered as its own chat element. Unlike a QA pair it has no user turn: it… | `src/frontend/lib/domain/types.ts:132-143` |
| [`ChatRequest`](#interface-ChatRequest) | type | ×6 | ×12 | The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional,… | `src/frontend/lib/domain/types.ts:182-184` |
| [`LearnSession`](#interface-LearnSession) | type | ×6 | ×18 | A LearnHarness learn session and the project it is grouped under (`GET /api/learn/sessions`). | `src/frontend/lib/domain/types.ts:220` |
| [`ModelProvider`](#interface-ModelProvider) | type | ×5 | ×12 |  | `src/frontend/lib/domain/types.ts:193` |
| [`PlotFigure`](#interface-PlotFigure) | interface | ×5 | ×6 | Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior. | `src/frontend/lib/domain/types.ts:52-56` |
| [`ModelDefaults`](#interface-ModelDefaults) | type | ×4 | ×10 |  | `src/frontend/lib/domain/types.ts:191` |
| [`plotFigureOf`](#interface-plotFigureOf) | function | ×4 | ×4 | The figure a `.json` document holds, null when it holds none. | `src/frontend/lib/domain/types.ts:69-81` |
| [`PiCatalog`](#interface-PiCatalog) | type | ×3 | ×4 |  | `src/frontend/lib/domain/types.ts:195` |
| [`ProviderUsageReport`](#interface-ProviderUsageReport) | type | ×3 | ×3 |  | `src/frontend/lib/domain/types.ts:199` |
| [`PiView`](#interface-PiView) | type | ×2 | ×3 | What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null… | `src/frontend/lib/domain/types.ts:208-210` |
| [`PromptMeta`](#interface-PromptMeta) | type | ×2 | ×5 |  | `src/frontend/lib/domain/types.ts:201` |
| [`ToolName`](#interface-ToolName) | type | ×2 | ×9 | The tools this build can actually offer the model. | `src/frontend/lib/domain/types.ts:37` |
| [`BackendConfig`](#interface-BackendConfig) | type | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:197` |
| [`ReasoningLevels`](#interface-ReasoningLevels) | type | ×1 | ×1 | Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason. | `src/frontend/lib/domain/types.ts:189` |
| [`SandboxOutputRecord`](#interface-SandboxOutputRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:152-157` |
| [`SandboxToolResultRecord`](#interface-SandboxToolResultRecord) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/types.ts:159-164` |
| [`ToolCallProgress`](#interface-ToolCallProgress) | interface | ×1 | ×3 | `tool_progress` SSE payload: an updated timeline for a running tool. | `src/frontend/lib/domain/types.ts:104-107` |
| [`ToolCallResult`](#interface-ToolCallResult) | interface | ×1 | ×3 | `tool_result` SSE payload: every field is always present on the wire. It carries no arguments or status, so the browser… | `src/frontend/lib/domain/types.ts:118-127` |
| [`ToolCallStarted`](#interface-ToolCallStarted) | interface | ×1 | ×3 | `tool_call` SSE payload: the call the model made, before it runs. | `src/frontend/lib/domain/types.ts:110-114` |
| [`ToolSource`](#interface-ToolSource) | interface | ×1 | ×1 | A cited source as it reaches the browser: the backend strips the model-only evidence `content` from every source before… | `src/frontend/lib/domain/types.ts:45-49` |
| [`isPlotFigure`](#interface-isPlotFigure) | function | ×0 | ×0 | Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects. | `src/frontend/lib/domain/types.ts:59-61` |

<a id="interface-Attachment"></a>

**`Attachment`** · `src/frontend/lib/domain/types.ts:19-34` · interface · ×23 files · ×74 uses

```ts
export interface Attachment
```

<a id="interface-Message"></a>

**`Message`** · `src/frontend/lib/domain/types.ts:166-173` · type · ×14 files · ×67 uses

```ts
export type Message
```

<a id="interface-ModelsResponse"></a>

**`ModelsResponse`** · `src/frontend/lib/domain/types.ts:186` · type · ×10 files · ×24 uses

```ts
export type ModelsResponse
```

<a id="interface-LearnView"></a>

**`LearnView`** · `src/frontend/lib/domain/types.ts:213-217` · type · ×9 files · ×24 uses

```ts
export type LearnView
```

What a learn tab shows in LearnHarness's shared frame.

<a id="interface-Usage"></a>

**`Usage`** · `src/frontend/lib/domain/types.ts:13-17` · type · ×9 files · ×21 uses

```ts
export type Usage
```

`Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat

<a id="interface-ToolCallRecord"></a>

**`ToolCallRecord`** · `src/frontend/lib/domain/types.ts:132-143` · interface · ×7 files · ×16 uses

```ts
export interface ToolCallRecord
```

A tool invocation the model made on its own, rendered as its own chat element.
 Unlike a QA pair it has no user turn: it is produced mid-answer and belongs to the
 assistant message it interrupted, so pair indexing and branching stay untouched.

<a id="interface-ChatRequest"></a>

**`ChatRequest`** · `src/frontend/lib/domain/types.ts:182-184` · type · ×6 files · ×12 uses

```ts
export type ChatRequest
```

The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional, prior
messages are role and content pairs, and only `ToolName`s may be offered; empty or absent `tools` means a tool-free completion.

<a id="interface-LearnSession"></a>

**`LearnSession`** · `src/frontend/lib/domain/types.ts:220` · type · ×6 files · ×18 uses

```ts
export type LearnSession
```

A LearnHarness learn session and the project it is grouped under (`GET /api/learn/sessions`).

<a id="interface-ModelProvider"></a>

**`ModelProvider`** · `src/frontend/lib/domain/types.ts:193` · type · ×5 files · ×12 uses

```ts
export type ModelProvider
```

<a id="interface-PlotFigure"></a>

**`PlotFigure`** · `src/frontend/lib/domain/types.ts:52-56` · interface · ×5 files · ×6 uses

```ts
export interface PlotFigure
```

Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior.

<a id="interface-ModelDefaults"></a>

**`ModelDefaults`** · `src/frontend/lib/domain/types.ts:191` · type · ×4 files · ×10 uses

```ts
export type ModelDefaults
```

<a id="interface-plotFigureOf"></a>

**`plotFigureOf`** · `src/frontend/lib/domain/types.ts:69-81` · function · ×4 files · ×4 uses

```ts
export function plotFigureOf(path: string, content: string): PlotFigure | null
```

The figure a `.json` document holds, null when it holds none.

- `.plot.json` (the plot tool's documents): any JSON object, Plotly validates the interior
- Any other `.json`: only what `fig.to_json()` writes, a `data` array of traces beside a `layout` object

<a id="interface-PiCatalog"></a>

**`PiCatalog`** · `src/frontend/lib/domain/types.ts:195` · type · ×3 files · ×4 uses

```ts
export type PiCatalog
```

<a id="interface-ProviderUsageReport"></a>

**`ProviderUsageReport`** · `src/frontend/lib/domain/types.ts:199` · type · ×3 files · ×3 uses

```ts
export type ProviderUsageReport
```

<a id="interface-PiView"></a>

**`PiView`** · `src/frontend/lib/domain/types.ts:208-210` · type · ×2 files · ×3 uses

```ts
export type PiView
```

What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null until its
first message creates one. Legacy: a tab naming a Pi session from before agent threads (`sessionId`), read only until that
session is imported as a thread.

<a id="interface-PromptMeta"></a>

**`PromptMeta`** · `src/frontend/lib/domain/types.ts:201` · type · ×2 files · ×5 uses

```ts
export type PromptMeta
```

<a id="interface-ToolName"></a>

**`ToolName`** · `src/frontend/lib/domain/types.ts:37` · type · ×2 files · ×9 uses

```ts
export type ToolName
```

The tools this build can actually offer the model.

<a id="interface-BackendConfig"></a>

**`BackendConfig`** · `src/frontend/lib/domain/types.ts:197` · type · ×1 files · ×1 uses

```ts
export type BackendConfig
```

<a id="interface-ReasoningLevels"></a>

**`ReasoningLevels`** · `src/frontend/lib/domain/types.ts:189` · type · ×1 files · ×1 uses

```ts
export type ReasoningLevels
```

Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason.

<a id="interface-SandboxOutputRecord"></a>

**`SandboxOutputRecord`** · `src/frontend/lib/domain/types.ts:152-157` · interface · ×1 files · ×1 uses

```ts
export interface SandboxOutputRecord
```

<a id="interface-SandboxToolResultRecord"></a>

**`SandboxToolResultRecord`** · `src/frontend/lib/domain/types.ts:159-164` · interface · ×1 files · ×1 uses

```ts
export interface SandboxToolResultRecord
```

<a id="interface-ToolCallProgress"></a>

**`ToolCallProgress`** · `src/frontend/lib/domain/types.ts:104-107` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallProgress
```

`tool_progress` SSE payload: an updated timeline for a running tool.

<a id="interface-ToolCallResult"></a>

**`ToolCallResult`** · `src/frontend/lib/domain/types.ts:118-127` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallResult
```

`tool_result` SSE payload: every field is always present on the wire. It carries no
 arguments or status, so the browser keeps the arguments it already has and derives status.

<a id="interface-ToolCallStarted"></a>

**`ToolCallStarted`** · `src/frontend/lib/domain/types.ts:110-114` · interface · ×1 files · ×3 uses

```ts
export interface ToolCallStarted
```

`tool_call` SSE payload: the call the model made, before it runs.

<a id="interface-ToolSource"></a>

**`ToolSource`** · `src/frontend/lib/domain/types.ts:45-49` · interface · ×1 files · ×1 uses

```ts
export interface ToolSource
```

A cited source as it reaches the browser: the backend strips the model-only evidence
 `content` from every source before emitting the result event.

<a id="interface-isPlotFigure"></a>

**`isPlotFigure`** · `src/frontend/lib/domain/types.ts:59-61` · function · ×0 files · ×0 uses

```ts
export function isPlotFigure(value: unknown): value is PlotFigure
```

Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects.
