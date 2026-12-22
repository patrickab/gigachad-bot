# `src/t3/toolHookExtension.ts`

Self-contained Pi extension that asks the adapter, by one input dialog per gated tool call, whether it may run.

Registers one tool_call handler. The request is an `input` dialog titled TOOL_APPROVAL_TITLE whose placeholder is the JSON ToolApprovalRequest; the answer is the JSON ToolDecision. No answer, an unreadable one or a denial returns {block:true, reason}. Read-only built-ins ask only when named in harness-bridge-tool-hooks.json in Pi's agent dir.

Consumes:
- PI_CODING_AGENT_DIR for the alsoTools file
- Pi ctx.ui.input with signal

Provides:
- default extension function, TOOL_APPROVAL_TITLE, ALSO_TOOLS_FILE, request and answer types

Invariants:
- imports Node built-ins only: Pi loads it outside this package's module graph
- the handler sets no time limit of its own

## Directory

- [`src/t3/`](../t3.md)

## Imported by

- [`src/t3/piToolHooks.ts`](piToolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ALSO_TOOLS_FILE`](#interface-ALSO_TOOLS_FILE) | constant | ×1 | ×1 | The file in Pi's agent dir holding `AlsoToolsConfig`. | `src/t3/toolHookExtension.ts:21` |
| [`AlsoToolsConfig`](#interface-AlsoToolsConfig) | type | ×1 | ×1 |  | `src/t3/toolHookExtension.ts:28` |
| [`READ_ONLY_BUILTIN_TOOLS`](#interface-READ_ONLY_BUILTIN_TOOLS) | constant | ×1 | ×1 | Pi's built-in tools that write nothing: they ask only when named in `alsoTools`. | `src/t3/toolHookExtension.ts:23` |
| [`TOOL_APPROVAL_TITLE`](#interface-TOOL_APPROVAL_TITLE) | constant | ×1 | ×1 | The title of the approval dialog: how the adapter tells it apart from a real extension dialog. | `src/t3/toolHookExtension.ts:19` |
| [`ToolApprovalAnswer`](#interface-ToolApprovalAnswer) | type | ×1 | ×1 |  | `src/t3/toolHookExtension.ts:30` |
| [`ToolApprovalRequest`](#interface-ToolApprovalRequest) | type | ×1 | ×2 |  | `src/t3/toolHookExtension.ts:29` |
| [`ToolHookExtensionApi`](#interface-ToolHookExtensionApi) | type | ×0 | ×0 | The part of Pi's extension API this extension uses. | `src/t3/toolHookExtension.ts:33-35` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/t3/toolHookExtension.ts:43-55` |

<a id="interface-ALSO_TOOLS_FILE"></a>

**`ALSO_TOOLS_FILE`** · `src/t3/toolHookExtension.ts:21` · constant · ×1 files · ×1 uses

```ts
export const ALSO_TOOLS_FILE
```

The file in Pi's agent dir holding `AlsoToolsConfig`.

<a id="interface-AlsoToolsConfig"></a>

**`AlsoToolsConfig`** · `src/t3/toolHookExtension.ts:28` · type · ×1 files · ×1 uses

```ts
export type AlsoToolsConfig
```

<a id="interface-READ_ONLY_BUILTIN_TOOLS"></a>

**`READ_ONLY_BUILTIN_TOOLS`** · `src/t3/toolHookExtension.ts:23` · constant · ×1 files · ×1 uses

```ts
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string>
```

Pi's built-in tools that write nothing: they ask only when named in `alsoTools`.

<a id="interface-TOOL_APPROVAL_TITLE"></a>

**`TOOL_APPROVAL_TITLE`** · `src/t3/toolHookExtension.ts:19` · constant · ×1 files · ×1 uses

```ts
export const TOOL_APPROVAL_TITLE
```

The title of the approval dialog: how the adapter tells it apart from a real extension dialog.

<a id="interface-ToolApprovalAnswer"></a>

**`ToolApprovalAnswer`** · `src/t3/toolHookExtension.ts:30` · type · ×1 files · ×1 uses

```ts
export type ToolApprovalAnswer
```

<a id="interface-ToolApprovalRequest"></a>

**`ToolApprovalRequest`** · `src/t3/toolHookExtension.ts:29` · type · ×1 files · ×2 uses

```ts
export type ToolApprovalRequest
```

<a id="interface-ToolHookExtensionApi"></a>

**`ToolHookExtensionApi`** · `src/t3/toolHookExtension.ts:33-35` · type · ×0 files · ×0 uses

```ts
export type ToolHookExtensionApi
```

The part of Pi's extension API this extension uses.

<a id="interface-default"></a>

**`default`** · `src/t3/toolHookExtension.ts:43-55` · function · ×0 files · ×0 uses

```ts
export default function toolHookExtension(pi: ToolHookExtensionApi): void
```
