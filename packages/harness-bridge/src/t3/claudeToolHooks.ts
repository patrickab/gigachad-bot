// The Claude part of `beforeTool` on the t3 fork: how a claude-bare session's approval requests look and are answered.
// - A gated session runs in the fork's ask-before-acting mode (`approval-required`, Claude's permission mode
//   `default`), so the fork's permission callback turns every call Claude asks for into an `approval_request` turn item
//   plus a runtime request. Which calls ask is Claude's decision: its read-only built-ins never do, so `alsoTools`
//   naming one is refused (`requireClaudeGateableTools`)
// - The approval item carries no tool name or input: its `nativeItemRef.nativeId` (Claude's tool use id) names the
//   call's own tool item, which the fork creates first. `name` and `input` of the request are that item's `tool_call`
//   (Write / Edit as path and operation, never content); `writes` is a file change's path, nothing for read-only and
//   web tools, else unknown
// - Every `approval_request` item of a claude-bare thread is an approval for `beforeTool`, never a dialog: claude-bare
//   declares no `dialogs`, and `transcriptItems.ts` maps such an item to nothing
// - Answers: allow is decision `accept` (once; `acceptForSession` would keep later calls from `decide`), deny is
//   `decline` with the reason as feedback, which the model reads after the fork's line
//   `The user declined this tool call and said:`. The fork rejects blank feedback, so a blank reason declines without
//   feedback
// Works with `runHooks.ts` (decides and answers through here), `dialogs.ts` (the respond command) and `transcriptItems.ts`.
import type { HarnessId, ToolDecision } from "harness-bridge";

import { respondToRuntimeRequest, type ForkResponse } from "./dialogs";
import { unsupported } from "./errors";
import type { WriteTarget } from "./runHooks";
import type { T3TurnItem } from "./transcriptItems";
import type { Wire } from "./wire";

export const CLAUDE_HARNESS = "claude-bare" as HarnessId;
/** The fork's item types of a Claude tool call. */
const TOOL_ITEM_TYPES: ReadonlySet<string> = new Set(["dynamic_tool", "command_execution", "file_change", "web_search"]);
/** The line the fork opens a declined call's error text with, before the reason. */
export const CLAUDE_DECLINE_LINE = "The user declined this tool call and said:";
const APPROVAL_ITEM_TYPE = "approval_request";
const OPEN_APPROVAL_STATUS = "waiting";
/** Claude Code's built-in tools that never ask in its permission mode `default`, so no `decide` can see them. */
const READ_ONLY_BUILTIN_TOOLS: ReadonlySet<string> = new Set([
  "Read",
  "Grep",
  "Glob",
  "LS",
  "NotebookRead",
  "TodoWrite",
  "Agent",
  "Task",
  "ToolSearch",
]);
/** The fork's item type of Claude's WebFetch and WebSearch: they ask, but write nothing. */
const WEB_ITEM_TYPE = "web_search";
/** The fork's `fileName` for a file tool whose input names no path: `<tool> result`. */
const PATHLESS_FILE_NAME_PATTERN = /^\S+ result$/;

type T3ApprovalItem = T3TurnItem & { type: "approval_request"; requestId: string };

/** An open approval request of a claude-bare thread and the tool use it asks for. */
export type ClaudeToolApproval = { requestId: string; runId: string | null; toolUseId: string };

/** Rejects `unsupported` / `toolHooks` when `alsoTools` names a tool Claude never asks for. */
export function requireClaudeGateableTools(alsoTools: readonly string[]): void {
  if (alsoTools.some((tool) => READ_ONLY_BUILTIN_TOOLS.has(tool))) throw unsupported("toolHooks");
}

export function isClaudeHarness(harness: string): boolean {
  return harness === CLAUDE_HARNESS;
}

/** The tool use id of a Claude tool call's fork item; `undefined` for any other item. */
export function claudeToolUseIdOf(item: T3TurnItem): string | undefined {
  return TOOL_ITEM_TYPES.has(item.type) ? item.nativeItemRef?.nativeId : undefined;
}

/** Whether a fork turn item of a thread on `harness` shows a Claude tool approval, open or ended. */
export function isClaudeToolApprovalItem(item: T3TurnItem, harness: HarnessId): item is T3ApprovalItem {
  return isClaudeHarness(harness) && item.type === APPROVAL_ITEM_TYPE;
}

/** The open approval request `item` shows; `undefined` for any other item. */
export function claudeToolApprovalOf(item: T3TurnItem, harness: HarnessId): ClaudeToolApproval | undefined {
  if (!isClaudeToolApprovalItem(item, harness) || item.status !== OPEN_APPROVAL_STATUS) return undefined;
  const toolUseId = item.nativeItemRef?.nativeId;
  if (toolUseId === undefined) throw new Error(`The fork's approval item ${item.id} names no tool use`);
  return { requestId: item.requestId, runId: item.runId, toolUseId };
}

/** What the call of the fork tool item `toolItem` writes, before its path is resolved. */
export function claudeWriteTargetOf(toolItem: T3TurnItem): WriteTarget {
  if (toolItem.type === WEB_ITEM_TYPE) return "none";
  if (toolItem.type === "dynamic_tool") {
    const toolName = (toolItem as T3TurnItem & { toolName: string | null }).toolName;
    return toolName !== null && READ_ONLY_BUILTIN_TOOLS.has(toolName) ? "none" : "unknown";
  }
  if (toolItem.type !== "file_change") return "unknown";
  const { fileName } = toolItem as T3TurnItem & { fileName: string };
  return PATHLESS_FILE_NAME_PATTERN.test(fileName) ? "unknown" : { path: fileName };
}

/** Accepts the request once, or declines it with the deny reason as the model's feedback. */
export async function answerClaudeToolApproval(
  wire: Wire,
  threadId: string,
  approval: ClaudeToolApproval,
  decision: ToolDecision,
): Promise<void> {
  await respondToRuntimeRequest(wire, threadId, approval.requestId, forkResponseOf(decision));
}

function forkResponseOf(decision: ToolDecision): ForkResponse {
  if (decision.allow) return { decision: "accept" };
  if (decision.reason.trim() === "") return { decision: "decline" };
  return { decision: "decline", feedback: decision.reason };
}
