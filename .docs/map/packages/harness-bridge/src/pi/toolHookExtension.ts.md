# `packages/harness-bridge/src/pi/toolHookExtension.ts`

Pi extension that holds a session's tool calls until the service allows them, for sessions with an approval hook.

A program can create a session whose tool calls it wants to decide itself. In such sessions Pi loads this extension, which stops each gated call, asks the service, and lets the tool run only on an explicit allowance.

Consumes:
- Pi's `tool_call` event, which Pi awaits without a time limit before a tool runs
- The names of additionally gated tools, as JSON in the environment variable `HARNESS_BRIDGE_ALSO_TOOLS`

Provides:
- An approval request the service recognizes by its dialog title, never shown as a user dialog
- The request and answer shapes the service's side of the gate shares
- An allowance with `input` replaces the call's input, by changing Pi's event object in place

Invariants:
- Fails closed: a denial, a cancelled or failed request and an unreadable answer all block the call
- The file must stay free of imports: Pi loads it outside this package's module graph

Facts:
- Pi's `read`, `grep`, `find` and `ls` run without approval unless named as additionally gated
- An unreadable environment value gates every call; an unset one gates all but the read-only tools
- When the service is gone no answer comes: the call waits until Pi exits
- Calls made by a codemode script are each decided on their own, with the id of the calling tool call
- A replacement that is no object, or for an input that is none, blocks the call

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ALSO_TOOLS_VARIABLE`](#interface-ALSO_TOOLS_VARIABLE) | constant | ×1 | ×1 | Holds `alsoTools` as a JSON array of tool names; an unreadable value gates every call. | `packages/harness-bridge/src/pi/toolHookExtension.ts:8` |
| [`READ_ONLY_BUILTIN_TOOLS`](#interface-READ_ONLY_BUILTIN_TOOLS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:9` |
| [`TOOL_APPROVAL_TITLE`](#interface-TOOL_APPROVAL_TITLE) | constant | ×1 | ×1 | Tells the service this dialog apart from a real extension dialog. | `packages/harness-bridge/src/pi/toolHookExtension.ts:6` |
| [`ToolApprovalAnswer`](#interface-ToolApprovalAnswer) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:17` |
| [`ToolApprovalRequest`](#interface-ToolApprovalRequest) | type | ×1 | ×3 | `parentToolCallId` is set on a call that another call's tool made. | `packages/harness-bridge/src/pi/toolHookExtension.ts:16` |
| [`ToolHookExtensionApi`](#interface-ToolHookExtensionApi) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:19-21` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:29-43` |

<a id="interface-ALSO_TOOLS_VARIABLE"></a>

**`ALSO_TOOLS_VARIABLE`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:8` · constant · ×1 files · ×1 uses

```ts
export const ALSO_TOOLS_VARIABLE
```

Holds `alsoTools` as a JSON array of tool names; an unreadable value gates every call.

<a id="interface-READ_ONLY_BUILTIN_TOOLS"></a>

**`READ_ONLY_BUILTIN_TOOLS`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:9` · constant · ×1 files · ×1 uses

```ts
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string>
```

<a id="interface-TOOL_APPROVAL_TITLE"></a>

**`TOOL_APPROVAL_TITLE`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:6` · constant · ×1 files · ×1 uses

```ts
export const TOOL_APPROVAL_TITLE
```

Tells the service this dialog apart from a real extension dialog.

<a id="interface-ToolApprovalAnswer"></a>

**`ToolApprovalAnswer`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:17` · type · ×1 files · ×1 uses

```ts
export type ToolApprovalAnswer
```

<a id="interface-ToolApprovalRequest"></a>

**`ToolApprovalRequest`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:16` · type · ×1 files · ×3 uses

```ts
export type ToolApprovalRequest
```

`parentToolCallId` is set on a call that another call's tool made.

<a id="interface-ToolHookExtensionApi"></a>

**`ToolHookExtensionApi`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:19-21` · type · ×0 files · ×0 uses

```ts
export type ToolHookExtensionApi
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:29-43` · function · ×0 files · ×0 uses

```ts
export default function toolHookExtension(pi: ToolHookExtensionApi): void
```
