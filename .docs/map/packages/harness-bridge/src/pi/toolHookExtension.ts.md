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
| [`ALSO_TOOLS_VARIABLE`](#interface-ALSO_TOOLS_VARIABLE) | constant | ×1 | ×1 | The environment variable holding the JSON array of `alsoTools`. | `packages/harness-bridge/src/pi/toolHookExtension.ts:21` |
| [`READ_ONLY_BUILTIN_TOOLS`](#interface-READ_ONLY_BUILTIN_TOOLS) | constant | ×1 | ×1 | Pi's built-in tools that write nothing: gated only when `alsoTools` names them. | `packages/harness-bridge/src/pi/toolHookExtension.ts:23` |
| [`TOOL_APPROVAL_TITLE`](#interface-TOOL_APPROVAL_TITLE) | constant | ×1 | ×1 | The title of the approval dialog: how the service tells it apart from a real extension dialog. | `packages/harness-bridge/src/pi/toolHookExtension.ts:19` |
| [`ToolApprovalAnswer`](#interface-ToolApprovalAnswer) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:31` |
| [`ToolApprovalRequest`](#interface-ToolApprovalRequest) | type | ×1 | ×3 | `parentToolCallId`: set on a nested call, the id of the call whose tool made it. | `packages/harness-bridge/src/pi/toolHookExtension.ts:30` |
| [`ToolHookExtensionApi`](#interface-ToolHookExtensionApi) | type | ×0 | ×0 | The part of Pi's extension API this extension uses. | `packages/harness-bridge/src/pi/toolHookExtension.ts:34-36` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/harness-bridge/src/pi/toolHookExtension.ts:44-58` |

<a id="interface-ALSO_TOOLS_VARIABLE"></a>

**`ALSO_TOOLS_VARIABLE`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:21` · constant · ×1 files · ×1 uses

```ts
export const ALSO_TOOLS_VARIABLE
```

The environment variable holding the JSON array of `alsoTools`.

<a id="interface-READ_ONLY_BUILTIN_TOOLS"></a>

**`READ_ONLY_BUILTIN_TOOLS`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:23` · constant · ×1 files · ×1 uses

```ts
export const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string>
```

Pi's built-in tools that write nothing: gated only when `alsoTools` names them.

<a id="interface-TOOL_APPROVAL_TITLE"></a>

**`TOOL_APPROVAL_TITLE`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:19` · constant · ×1 files · ×1 uses

```ts
export const TOOL_APPROVAL_TITLE
```

The title of the approval dialog: how the service tells it apart from a real extension dialog.

<a id="interface-ToolApprovalAnswer"></a>

**`ToolApprovalAnswer`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:31` · type · ×1 files · ×1 uses

```ts
export type ToolApprovalAnswer
```

<a id="interface-ToolApprovalRequest"></a>

**`ToolApprovalRequest`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:30` · type · ×1 files · ×3 uses

```ts
export type ToolApprovalRequest
```

`parentToolCallId`: set on a nested call, the id of the call whose tool made it.

<a id="interface-ToolHookExtensionApi"></a>

**`ToolHookExtensionApi`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:34-36` · type · ×0 files · ×0 uses

```ts
export type ToolHookExtensionApi
```

The part of Pi's extension API this extension uses.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/toolHookExtension.ts:44-58` · function · ×0 files · ×0 uses

```ts
export default function toolHookExtension(pi: ToolHookExtensionApi): void
```
