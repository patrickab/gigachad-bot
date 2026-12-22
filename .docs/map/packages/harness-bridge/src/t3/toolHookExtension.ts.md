# `packages/harness-bridge/src/t3/toolHookExtension.ts`

Pi extension file loaded into t3-run pi-bare sessions that asks the adapter to approve each gated tool call.

Loaded by Pi from its absolute path, so it is self-contained (Node built-ins only). It asks through an input dialog titled TOOL_APPROVAL_TITLE whose placeholder is the JSON request and treats anything but an allowance as a block.

Consumes:
- Pi extension API (tool_call handler, ui.input)
- alsoTools from a JSON file in Pi's agent dir (ALSO_TOOLS_FILE)

Provides:
- TOOL_APPROVAL_TITLE, READ_ONLY_BUILTIN_TOOLS, ALSO_TOOLS_FILE, request/answer types, default extension function

Invariants:
- Imports Node built-ins only: Pi loads it outside the package's module graph

Facts:
- Near copy of pi/toolHookExtension.ts: same title, read-only tool set, request/answer shapes, parsedAnswer, oneLine; differs in alsoTools source (file vs env var), no parentToolCallId, and no fail-closed catch around ui.input

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imported by

- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ALSO_TOOLS_FILE`](#interface-ALSO_TOOLS_FILE) | constant | ×1 | ×1 | The file in Pi's agent dir holding `AlsoToolsConfig`. | `packages/harness-bridge/src/t3/toolHookExtension.ts:21` |
| [`AlsoToolsConfig`](#interface-AlsoToolsConfig) | type | ×1 | ×1 |  | `packages/harness-bridge/src/t3/toolHookExtension.ts:28` |
| [`READ_ONLY_BUILTIN_TOOLS`](#interface-READ_ONLY_BUILTIN_TOOLS) | constant | ×1 | ×1 | Pi's built-in tools that write nothing: they ask only when named in `alsoTools`. | `packages/harness-bridge/src/t3/toolHookExtension.ts:23` |
| [`TOOL_APPROVAL_TITLE`](#interface-TOOL_APPROVAL_TITLE) | constant | ×1 | ×1 | The title of the approval dialog: how the adapter tells it apart from a real extension dialog. | `packages/harness-bridge/src/t3/toolHookExtension.ts:19` |
| [`ToolApprovalAnswer`](#interface-ToolApprovalAnswer) | type | ×1 | ×1 |  | `packages/harness-bridge/src/t3/toolHookExtension.ts:30` |
| [`ToolApprovalRequest`](#interface-ToolApprovalRequest) | type | ×1 | ×2 |  | `packages/harness-bridge/src/t3/toolHookExtension.ts:29` |
| [`ToolHookExtensionApi`](#interface-ToolHookExtensionApi) | type | ×0 | ×0 | The part of Pi's extension API this extension uses. | `packages/harness-bridge/src/t3/toolHookExtension.ts:33-35` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/toolHookExtension.ts:43-55` |

<a id="interface-ALSO_TOOLS_FILE"></a>

**`ALSO_TOOLS_FILE`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:21` · constant · ×1 files · ×1 uses

```ts
export const ALSO_TOOLS_FILE
```

The file in Pi's agent dir holding `AlsoToolsConfig`.

<a id="interface-AlsoToolsConfig"></a>

**`AlsoToolsConfig`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:28` · type · ×1 files · ×1 uses

```ts
export type AlsoToolsConfig
```

<a id="interface-READ_ONLY_BUILTIN_TOOLS"></a>

**`READ_ONLY_BUILTIN_TOOLS`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:23` · constant · ×1 files · ×1 uses

```ts
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string>
```

Pi's built-in tools that write nothing: they ask only when named in `alsoTools`.

<a id="interface-TOOL_APPROVAL_TITLE"></a>

**`TOOL_APPROVAL_TITLE`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:19` · constant · ×1 files · ×1 uses

```ts
export const TOOL_APPROVAL_TITLE
```

The title of the approval dialog: how the adapter tells it apart from a real extension dialog.

<a id="interface-ToolApprovalAnswer"></a>

**`ToolApprovalAnswer`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:30` · type · ×1 files · ×1 uses

```ts
export type ToolApprovalAnswer
```

<a id="interface-ToolApprovalRequest"></a>

**`ToolApprovalRequest`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:29` · type · ×1 files · ×2 uses

```ts
export type ToolApprovalRequest
```

<a id="interface-ToolHookExtensionApi"></a>

**`ToolHookExtensionApi`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:33-35` · type · ×0 files · ×0 uses

```ts
export type ToolHookExtensionApi
```

The part of Pi's extension API this extension uses.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/t3/toolHookExtension.ts:43-55` · function · ×0 files · ×0 uses

```ts
export default function toolHookExtension(pi: ToolHookExtensionApi): void
```
