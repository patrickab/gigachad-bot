# `packages/harness-bridge/src/t3/piToolHooks.ts`

How a pi-bare session on the t3 fork is gated and how its tool approval requests are read and answered.

Adds the tool hook extension and an alsoTools file to a session's Pi extras, recognises the extension's approval dialog among fork turn items, and answers it through the fork's runtime-request route.

Consumes:
- t3/toolHookExtension.ts constants and types
- t3/dialogs.ts respondToRuntimeRequest, isOpenDialogItem

Provides:
- withPiToolGate, isPiToolApprovalItem, piToolApprovalOf, piWriteTargetOf, answerPiToolApproval

Invariants:
- An item titled TOOL_APPROVAL_TITLE is an approval request, never a dialog or transcript item

Facts:
- PATH_WRITING_TOOLS and the write-target rule repeat pi/service/toolHooks.ts; this side leaves ~ and @ paths as unknown, the Pi engine expands ~ and file:// URLs

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/toolHookExtension.ts`](toolHookExtension.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isPiToolApprovalItem`](#interface-isPiToolApprovalItem) | function | ×3 | ×4 | Whether a fork turn item shows an approval request of the extension, open or ended. | `packages/harness-bridge/src/t3/piToolHooks.ts:70-72` |
| [`PiToolApproval`](#interface-PiToolApproval) | type | ×1 | ×1 | An open approval request of the extension, with the call it asks for. | `packages/harness-bridge/src/t3/piToolHooks.ts:37-42` |
| [`answerPiToolApproval`](#interface-answerPiToolApproval) | function | ×1 | ×2 | Hands `decision` to the extension waiting on `approval`. | `packages/harness-bridge/src/t3/piToolHooks.ts:93-102` |
| [`piToolApprovalOf`](#interface-piToolApprovalOf) | function | ×1 | ×1 | The open approval request `item` shows; `undefined` for any other item. | `packages/harness-bridge/src/t3/piToolHooks.ts:75-83` |
| [`piWriteTargetOf`](#interface-piWriteTargetOf) | function | ×1 | ×1 | What the Pi tool `name` writes, before its path is resolved. | `packages/harness-bridge/src/t3/piToolHooks.ts:86-90` |
| [`withPiToolGate`](#interface-withPiToolGate) | function | ×1 | ×1 | `agent` with the tool hook extension and its `alsoTools` file added to its Pi extras. | `packages/harness-bridge/src/t3/piToolHooks.ts:45-67` |

<a id="interface-isPiToolApprovalItem"></a>

**`isPiToolApprovalItem`** · `packages/harness-bridge/src/t3/piToolHooks.ts:70-72` · function · ×3 files · ×4 uses

```ts
export function isPiToolApprovalItem(item: T3TurnItem): item is UserInputItem
```

Whether a fork turn item shows an approval request of the extension, open or ended.

<a id="interface-PiToolApproval"></a>

**`PiToolApproval`** · `packages/harness-bridge/src/t3/piToolHooks.ts:37-42` · type · ×1 files · ×1 uses

```ts
export type PiToolApproval
```

An open approval request of the extension, with the call it asks for.

<a id="interface-answerPiToolApproval"></a>

**`answerPiToolApproval`** · `packages/harness-bridge/src/t3/piToolHooks.ts:93-102` · function · ×1 files · ×2 uses

```ts
export async function answerPiToolApproval(
  wire: Wire,
  threadId: string,
  approval: PiToolApproval,
  decision: ToolDecision,
): Promise<void>
```

Hands `decision` to the extension waiting on `approval`.

<a id="interface-piToolApprovalOf"></a>

**`piToolApprovalOf`** · `packages/harness-bridge/src/t3/piToolHooks.ts:75-83` · function · ×1 files · ×1 uses

```ts
export function piToolApprovalOf(item: T3TurnItem): PiToolApproval | undefined
```

The open approval request `item` shows; `undefined` for any other item.

<a id="interface-piWriteTargetOf"></a>

**`piWriteTargetOf`** · `packages/harness-bridge/src/t3/piToolHooks.ts:86-90` · function · ×1 files · ×1 uses

```ts
export function piWriteTargetOf(name: string, input: Json): WriteTarget
```

What the Pi tool `name` writes, before its path is resolved.

<a id="interface-withPiToolGate"></a>

**`withPiToolGate`** · `packages/harness-bridge/src/t3/piToolHooks.ts:45-67` · function · ×1 files · ×1 uses

```ts
export function withPiToolGate(agent: AgentDefinition, alsoTools: string[]): AgentDefinition
```

`agent` with the tool hook extension and its `alsoTools` file added to its Pi extras.
