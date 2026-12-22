# `src/t3/claudeToolHooks.ts`

The Claude part of `beforeTool` on the t3 fork: how a claude-bare session's approval requests look and are answered.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CLAUDE_DECLINE_LINE`](#interface-CLAUDE_DECLINE_LINE) | constant | ×1 | ×1 | The line the fork opens a declined call's error text with, before the reason. | `src/t3/claudeToolHooks.ts:29` |
| [`CLAUDE_HARNESS`](#interface-CLAUDE_HARNESS) | constant | ×1 | ×2 |  | `src/t3/claudeToolHooks.ts:25` |
| [`ClaudeToolApproval`](#interface-ClaudeToolApproval) | type | ×1 | ×1 | An open approval request of a claude-bare thread and the tool use it asks for. | `src/t3/claudeToolHooks.ts:52` |
| [`answerClaudeToolApproval`](#interface-answerClaudeToolApproval) | function | ×1 | ×2 | Accepts the request once, or declines it with the deny reason as the model's feedback. | `src/t3/claudeToolHooks.ts:94-101` |
| [`claudeToolApprovalOf`](#interface-claudeToolApprovalOf) | function | ×1 | ×1 | The open approval request `item` shows; `undefined` for any other item. | `src/t3/claudeToolHooks.ts:74-79` |
| [`claudeToolUseIdOf`](#interface-claudeToolUseIdOf) | function | ×1 | ×1 | The tool use id of a Claude tool call's fork item; `undefined` for any other item. | `src/t3/claudeToolHooks.ts:64-66` |
| [`claudeWriteTargetOf`](#interface-claudeWriteTargetOf) | function | ×1 | ×1 | What the call of the fork tool item `toolItem` writes, before its path is resolved. | `src/t3/claudeToolHooks.ts:82-91` |
| [`isClaudeHarness`](#interface-isClaudeHarness) | function | ×1 | ×3 |  | `src/t3/claudeToolHooks.ts:59-61` |
| [`isClaudeToolApprovalItem`](#interface-isClaudeToolApprovalItem) | function | ×1 | ×1 | Whether a fork turn item of a thread on `harness` shows a Claude tool approval, open or ended. | `src/t3/claudeToolHooks.ts:69-71` |
| [`requireClaudeGateableTools`](#interface-requireClaudeGateableTools) | function | ×1 | ×1 | Rejects `unsupported` / `toolHooks` when `alsoTools` names a tool Claude never asks for. | `src/t3/claudeToolHooks.ts:55-57` |

<a id="interface-CLAUDE_DECLINE_LINE"></a>

**`CLAUDE_DECLINE_LINE`** · `src/t3/claudeToolHooks.ts:29` · constant · ×1 files · ×1 uses

```ts
export const CLAUDE_DECLINE_LINE
```

The line the fork opens a declined call's error text with, before the reason.

<a id="interface-CLAUDE_HARNESS"></a>

**`CLAUDE_HARNESS`** · `src/t3/claudeToolHooks.ts:25` · constant · ×1 files · ×2 uses

```ts
export const CLAUDE_HARNESS
```

<a id="interface-ClaudeToolApproval"></a>

**`ClaudeToolApproval`** · `src/t3/claudeToolHooks.ts:52` · type · ×1 files · ×1 uses

```ts
export type ClaudeToolApproval
```

An open approval request of a claude-bare thread and the tool use it asks for.

<a id="interface-answerClaudeToolApproval"></a>

**`answerClaudeToolApproval`** · `src/t3/claudeToolHooks.ts:94-101` · function · ×1 files · ×2 uses

```ts
export async function answerClaudeToolApproval(
  wire: Wire,
  threadId: string,
  approval: ClaudeToolApproval,
  decision: ToolDecision,
): Promise<void>
```

Accepts the request once, or declines it with the deny reason as the model's feedback.

<a id="interface-claudeToolApprovalOf"></a>

**`claudeToolApprovalOf`** · `src/t3/claudeToolHooks.ts:74-79` · function · ×1 files · ×1 uses

```ts
export function claudeToolApprovalOf(item: T3TurnItem, harness: HarnessId): ClaudeToolApproval | undefined
```

The open approval request `item` shows; `undefined` for any other item.

<a id="interface-claudeToolUseIdOf"></a>

**`claudeToolUseIdOf`** · `src/t3/claudeToolHooks.ts:64-66` · function · ×1 files · ×1 uses

```ts
export function claudeToolUseIdOf(item: T3TurnItem): string | undefined
```

The tool use id of a Claude tool call's fork item; `undefined` for any other item.

<a id="interface-claudeWriteTargetOf"></a>

**`claudeWriteTargetOf`** · `src/t3/claudeToolHooks.ts:82-91` · function · ×1 files · ×1 uses

```ts
export function claudeWriteTargetOf(toolItem: T3TurnItem): WriteTarget
```

What the call of the fork tool item `toolItem` writes, before its path is resolved.

<a id="interface-isClaudeHarness"></a>

**`isClaudeHarness`** · `src/t3/claudeToolHooks.ts:59-61` · function · ×1 files · ×3 uses

```ts
export function isClaudeHarness(harness: string): boolean
```

<a id="interface-isClaudeToolApprovalItem"></a>

**`isClaudeToolApprovalItem`** · `src/t3/claudeToolHooks.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function isClaudeToolApprovalItem(item: T3TurnItem, harness: HarnessId): item is T3ApprovalItem
```

Whether a fork turn item of a thread on `harness` shows a Claude tool approval, open or ended.

<a id="interface-requireClaudeGateableTools"></a>

**`requireClaudeGateableTools`** · `src/t3/claudeToolHooks.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function requireClaudeGateableTools(alsoTools: readonly string[]): void
```

Rejects `unsupported` / `toolHooks` when `alsoTools` names a tool Claude never asks for.
