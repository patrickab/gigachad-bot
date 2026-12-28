# `src/frontend/features/pi/types.ts`

Defines the shapes of Pi's custom messages, commands, models and blocking dialogs as the Pi tab reads them.

Consumes:
- Pi's own protocol, documented in its `rpc.md` and `message-types.md`

Provides:
- The Pi data shapes for the Pi tab, together with the tool call shapes it shares with the chat

Invariants:
- The shapes are a subset of what Pi sends: unknown fields must be tolerated

Facts:
- A custom message's `details` is the sending extension's data for its renderer
- A skill's command name carries the prefix `skill:`
- An extension dialog stays open until it is answered or cancelled, its timeout passes, or the turn that asked it or its Pi process ends

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md)

## Imported by

- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/ShellNotices.tsx`](ShellNotices.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/piModels.ts`](piModels.ts.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](useSkillCommands.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CustomMessage`](#interface-CustomMessage) | interface | ×5 | ×8 | `details` is the sending extension's own data for its renderer, never sent to the model. | `src/frontend/features/pi/types.ts:8` |
| [`PiCommand`](#interface-PiCommand) | interface | ×5 | ×13 | A skill is named `skill:&lt;name>`. | `src/frontend/features/pi/types.ts:11` |
| [`ExtensionDialog`](#interface-ExtensionDialog) | type | ×2 | ×3 | An extension's dialog, which blocks Pi until answered. | `src/frontend/features/pi/types.ts:16-20` |
| [`PiModel`](#interface-PiModel) | interface | ×2 | ×7 |  | `src/frontend/features/pi/types.ts:13` |
| [`ToolRun`](../conversation/tools/types.ts.md#interface-ToolRun) | re-export | ×2 | ×3 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |
| [`ImageContent`](../conversation/tools/types.ts.md#interface-ImageContent) | re-export | ×1 | ×1 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |
| [`ToolCall`](../conversation/tools/types.ts.md#interface-ToolCall) | re-export | ×1 | ×2 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |
| [`TextContent`](../conversation/tools/types.ts.md#interface-TextContent) | re-export | ×0 | ×0 | from src/frontend/features/conversation/tools/types.ts | `src/frontend/features/pi/types.ts:5` |

<a id="interface-CustomMessage"></a>

**`CustomMessage`** · `src/frontend/features/pi/types.ts:8` · interface · ×5 files · ×8 uses

```ts
export interface CustomMessage
```

`details` is the sending extension's own data for its renderer, never sent to the model.

<a id="interface-PiCommand"></a>

**`PiCommand`** · `src/frontend/features/pi/types.ts:11` · interface · ×5 files · ×13 uses

```ts
export interface PiCommand
```

A skill is named `skill:<name>`.

<a id="interface-ExtensionDialog"></a>

**`ExtensionDialog`** · `src/frontend/features/pi/types.ts:16-20` · type · ×2 files · ×3 uses

```ts
export type ExtensionDialog
```

An extension's dialog, which blocks Pi until answered.

<a id="interface-PiModel"></a>

**`PiModel`** · `src/frontend/features/pi/types.ts:13` · interface · ×2 files · ×7 uses

```ts
export interface PiModel
```

<a id="interface-ToolRun"></a>

**`ToolRun`** · `src/frontend/features/pi/types.ts:5` · re-export · ×2 files · ×3 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ToolRun)

<a id="interface-ImageContent"></a>

**`ImageContent`** · `src/frontend/features/pi/types.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ImageContent)

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/frontend/features/pi/types.ts:5` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-ToolCall)

<a id="interface-TextContent"></a>

**`TextContent`** · `src/frontend/features/pi/types.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/features/conversation/tools/types.ts`](../conversation/tools/types.ts.md#interface-TextContent)
