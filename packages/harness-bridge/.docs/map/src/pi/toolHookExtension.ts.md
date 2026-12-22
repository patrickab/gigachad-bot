# `src/pi/toolHookExtension.ts`

Pi extension that puts each gated tool call to the service and blocks it unless the service allows it.

Loaded only into Pi processes of sessions created with beforeTool, after the caller's extensions. One tool_call handler asks the service through an `input` dialog titled TOOL_APPROVAL_TITLE whose placeholder is the JSON request; the dialog's value is the JSON answer. A codemode script's nested calls reach the same handler and are asked one by one, their request naming the script's call.

Consumes:
- Pi extension API: on("tool_call") with parentToolCallId on nested calls, ctx.ui.input, ctx.signal
- environment variable HARNESS_BRIDGE_ALSO_TOOLS (JSON array)

Provides:
- default factory toolHookExtension
- TOOL_APPROVAL_TITLE, ALSO_TOOLS_VARIABLE, READ_ONLY_BUILTIN_TOOLS, ToolApprovalRequest, ToolApprovalAnswer
- ToolApprovalRequest.parentToolCallId: Pi's parentToolCallId of a nested call, absent on the agent's own calls

Invariants:
- import-free
- anything but an allowance returns { block: true, reason } (denial, cancelled dialog, unreadable answer, throwing ask)
- an unreadable alsoTools value gates every call
- a service that never answers leaves the call waiting, never running

Facts:
- Near copy of src/t3/toolHookExtension.ts; differs in how alsoTools arrives (environment variable here, file in Pi's agent dir there) and in passing parentToolCallId on

## Directory

- [`src/pi/`](../pi.md)

## Imported by

- [`src/pi/launch.ts`](launch.ts.md)
- [`src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ALSO_TOOLS_VARIABLE`](#interface-ALSO_TOOLS_VARIABLE) | constant | ×1 | ×1 | The environment variable holding the JSON array of `alsoTools`. | `src/pi/toolHookExtension.ts:20` |
| [`READ_ONLY_BUILTIN_TOOLS`](#interface-READ_ONLY_BUILTIN_TOOLS) | constant | ×1 | ×1 | Pi's built-in tools that write nothing: gated only when `alsoTools` names them. | `src/pi/toolHookExtension.ts:22` |
| [`TOOL_APPROVAL_TITLE`](#interface-TOOL_APPROVAL_TITLE) | constant | ×1 | ×1 | The title of the approval dialog: how the service tells it apart from a real extension dialog. | `src/pi/toolHookExtension.ts:18` |
| [`ToolApprovalAnswer`](#interface-ToolApprovalAnswer) | type | ×1 | ×1 |  | `src/pi/toolHookExtension.ts:30` |
| [`ToolApprovalRequest`](#interface-ToolApprovalRequest) | type | ×1 | ×3 | `parentToolCallId`: set on a nested call, the id of the call whose tool made it. | `src/pi/toolHookExtension.ts:29` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/pi/toolHookExtension.ts:43-57` |

<a id="interface-ALSO_TOOLS_VARIABLE"></a>

**`ALSO_TOOLS_VARIABLE`** · `src/pi/toolHookExtension.ts:20` · constant · ×1 files · ×1 uses

```ts
export const ALSO_TOOLS_VARIABLE
```

The environment variable holding the JSON array of `alsoTools`.

<a id="interface-READ_ONLY_BUILTIN_TOOLS"></a>

**`READ_ONLY_BUILTIN_TOOLS`** · `src/pi/toolHookExtension.ts:22` · constant · ×1 files · ×1 uses

```ts
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string>
```

Pi's built-in tools that write nothing: gated only when `alsoTools` names them.

<a id="interface-TOOL_APPROVAL_TITLE"></a>

**`TOOL_APPROVAL_TITLE`** · `src/pi/toolHookExtension.ts:18` · constant · ×1 files · ×1 uses

```ts
export const TOOL_APPROVAL_TITLE
```

The title of the approval dialog: how the service tells it apart from a real extension dialog.

<a id="interface-ToolApprovalAnswer"></a>

**`ToolApprovalAnswer`** · `src/pi/toolHookExtension.ts:30` · type · ×1 files · ×1 uses

```ts
export type ToolApprovalAnswer
```

<a id="interface-ToolApprovalRequest"></a>

**`ToolApprovalRequest`** · `src/pi/toolHookExtension.ts:29` · type · ×1 files · ×3 uses

```ts
export type ToolApprovalRequest
```

`parentToolCallId`: set on a nested call, the id of the call whose tool made it.

<a id="interface-default"></a>

**`default`** · `src/pi/toolHookExtension.ts:43-57` · function · ×0 files · ×0 uses

```ts
export default function toolHookExtension(pi: ToolHookExtensionApi): void
```
