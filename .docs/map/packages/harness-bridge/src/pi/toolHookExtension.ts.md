# `packages/harness-bridge/src/pi/toolHookExtension.ts`

Pi extension file loaded into gated Pi-engine sessions that puts each tool call to the service for a decision.

Self-contained (imports nothing). Gates every call except read-only built-ins unless alsoTools names them; reads alsoTools from an environment variable and fails closed (a malformed value gates every call, a failed ask blocks the call). Carries parentToolCallId for codemode nested calls.

Consumes:
- Pi extension API (tool_call handler, ui.input)
- HARNESS_BRIDGE_ALSO_TOOLS environment variable

Provides:
- TOOL_APPROVAL_TITLE, READ_ONLY_BUILTIN_TOOLS, ALSO_TOOLS_VARIABLE, request/answer types, default extension function
- ToolHookExtensionApi type, which the fake Pi (test/support/fakePi.ts) uses to type its tool_call handlers

Invariants:
- Imports nothing: Pi loads it outside the package's module graph
- Fails closed: anything but an allowance blocks the call

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ALSO_TOOLS_VARIABLE`](#interface-ALSO_TOOLS_VARIABLE) | constant | ×1 | ×1 | The environment variable holding the JSON array of `alsoTools`. | `packages/harness-bridge/src/pi/toolHookExtension.ts:20` |
| [`READ_ONLY_BUILTIN_TOOLS`](#interface-READ_ONLY_BUILTIN_TOOLS) | constant | ×1 | ×1 | Pi's built-in tools that write nothing: gated only when `alsoTools` names them. | `packages/harness-bridge/src/pi/toolHookExtension.ts:22` |
| [`TOOL_APPROVAL_TITLE`](#interface-TOOL_APPROVAL_TITLE) | constant | ×1 | ×1 | The title of the approval dialog: how the service tells it apart from a real extension dialog. | `packages/harness-bridge/src/pi/toolHookExtension.ts:18` |
| [`ToolApprovalAnswer`](#interface-ToolApprovalAnswer) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:30` |
| [`ToolApprovalRequest`](#interface-ToolApprovalRequest) | type | ×1 | ×3 | `parentToolCallId`: set on a nested call, the id of the call whose tool made it. | `packages/harness-bridge/src/pi/toolHookExtension.ts:29` |
| [`ToolHookExtensionApi`](#interface-ToolHookExtensionApi) | type | ×0 | ×0 | The part of Pi's extension API this extension uses. | `packages/harness-bridge/src/pi/toolHookExtension.ts:33-35` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:43-57` |

<a id="interface-ALSO_TOOLS_VARIABLE"></a>

**`ALSO_TOOLS_VARIABLE`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:20` · constant · ×1 files · ×1 uses

```ts
export const ALSO_TOOLS_VARIABLE
```

The environment variable holding the JSON array of `alsoTools`.

<a id="interface-READ_ONLY_BUILTIN_TOOLS"></a>

**`READ_ONLY_BUILTIN_TOOLS`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:22` · constant · ×1 files · ×1 uses

```ts
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string>
```

Pi's built-in tools that write nothing: gated only when `alsoTools` names them.

<a id="interface-TOOL_APPROVAL_TITLE"></a>

**`TOOL_APPROVAL_TITLE`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:18` · constant · ×1 files · ×1 uses

```ts
export const TOOL_APPROVAL_TITLE
```

The title of the approval dialog: how the service tells it apart from a real extension dialog.

<a id="interface-ToolApprovalAnswer"></a>

**`ToolApprovalAnswer`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:30` · type · ×1 files · ×1 uses

```ts
export type ToolApprovalAnswer
```

<a id="interface-ToolApprovalRequest"></a>

**`ToolApprovalRequest`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:29` · type · ×1 files · ×3 uses

```ts
export type ToolApprovalRequest
```

`parentToolCallId`: set on a nested call, the id of the call whose tool made it.

<a id="interface-ToolHookExtensionApi"></a>

**`ToolHookExtensionApi`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:33-35` · type · ×0 files · ×0 uses

```ts
export type ToolHookExtensionApi
```

The part of Pi's extension API this extension uses.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:43-57` · function · ×0 files · ×0 uses

```ts
export default function toolHookExtension(pi: ToolHookExtensionApi): void
```
