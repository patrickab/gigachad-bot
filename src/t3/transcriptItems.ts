// Pure mapping of one fork turn item to the contract's transcript items. Used by `transcript.ts` for stored items
// and meant for the events module, which emits `item.added` / `item.updated` with the same ids and shapes.
// - Input is one item as the fork stores it and streams it, never a whole transcript page
// - A fork tool item (`dynamic_tool`, `command_execution`, `file_change`) holds call and result in one record: it
//   becomes a `tool_call` (id = the fork item's id) and, once the item has ended, a `tool_result`
//   (id = fork item id + `TOOL_RESULT_ID_SUFFIX`) sharing its `callId` (Pi's tool call id, else the item id)
// - `isError` is derived from the item's status: the fork stores no other failure sign. A file change has no output
//   field: a failed one's output is its `diffStr`, where the fork puts Pi's error text when the tool made no patch, and
//   Claude's decline text (opening with the fork's decline line) when the user declined the call
// - Codex's MCP tool calls arrive as `dynamic_tool` named `<server>.<tool>`, their output as MCP content blocks
//   (success) or `{ error }` (failure): both read as their text
// - A harness subagent (fork `subagent` item with a `childThreadId`) becomes a `subagent` item naming the child thread
//   as its session; titled by the item's title, else its prompt (which the live wire may omit). Without a child thread there is no session to name,
//   so it stays `native`
// - A fork `system_notice` (every harness) becomes a `notice` item with harness origin and no action
// - Pi's fold and prune records (`dynamic_tool`) become `context_folded` / `context_pruned` items by
//   `contextEdits.ts`, which needs the session's items and fold records before the record; while running they map to
//   nothing (their details come at the end), and a record that does not resolve stays a tool_call + tool_result
// - Every other kind the contract has no type for passes through unread as `native`, never dropped; the one exception
//   is an approval request of run hooks' `beforeTool` (Pi: `piToolHooks.ts`, Claude: `claudeToolHooks.ts`), which
//   maps to nothing
// - A `user` item shows the text as it was sent: the context references the adapter appended are stripped
// - A user message whose text is an injection's wrapping (`injectedContext.ts`) becomes a `context_injected` item
//   with the injection's fields verbatim instead, never a `user` item
// - Declares by hand the fork fields it reads (fork: `packages/contracts/src/orchestrationV2.ts`, `turnItemSchema`)
// Works with `mapping.ts` (encoding the `TurnId`, stripping context references), `contextEdits.ts` and
// `injectedContext.ts` (reading an injection's wrapping).
import type { HarnessId, ImageId, Json, SessionId, TranscriptItem, TurnId } from "harness-bridge";

import { contextEditItems, isContextEditRecord, type ContextEditRecord } from "./contextEdits";
import { encodeTurnId, withoutContextReferences } from "./mapping";
import { CLAUDE_DECLINE_LINE, isClaudeToolApprovalItem } from "./claudeToolHooks";
import { injectedContextOf } from "./injectedContext";
import { isPiToolApprovalItem } from "./piToolHooks";

export const TOOL_RESULT_ID_SUFFIX = "#result";

/** Run id standing in for items the fork attaches to no run (e.g. thread lineage records); no turn has it. */
const NO_RUN_ID = "";

const ENDED_ITEM_STATUSES: ReadonlySet<T3TurnItemStatus> = new Set(["completed", "failed", "cancelled", "interrupted"]);

type T3TurnItemStatus =
  | "idle"
  | "pending"
  | "running"
  | "waiting"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

/** The fields every fork turn item has, as far as the mapping reads them. */
export type T3TurnItem = {
  id: string;
  threadId: string;
  runId: string | null;
  type: string;
  status: T3TurnItemStatus;
  title: string | null;
  nativeItemRef: { nativeId: string } | null;
  startedAt: string | null;
  updatedAt: string;
};

type T3TextItem = T3TurnItem & { type: "user_message" | "assistant_message" | "reasoning"; text: string };
type T3DynamicTool = T3TurnItem & { type: "dynamic_tool"; toolName: string | null; input: Json; output?: Json };
type T3CommandExecution = T3TurnItem & {
  type: "command_execution";
  input: string;
  description?: string;
  output?: string;
};
type T3FileChange = T3TurnItem & {
  type: "file_change";
  fileName: string;
  operation?: string;
  oldStr?: string;
  newStr?: string;
  diffStr?: string;
};

/** `level` is `"warning"` / `"error"`; anything else or absent reads as info. */
type T3SystemNotice = T3TurnItem & { type: "system_notice"; message: string; level?: string };

/** A fork attachment as far as the mapping reads it; only `image` ones become image references. */
type T3Attachment = { type: string; id: string; mimeType: string };
type T3UserMessage = T3TextItem & { attachments?: T3Attachment[] };

/** The image attachments of a user message as the contract's image parts; the attachment id is the `ImageId`. */
function imageRefsOf(item: T3UserMessage): { type: "image"; image: { id: ImageId; mimeType: string } }[] {
  return (item.attachments ?? []).flatMap((attachment) =>
    attachment.type === "image"
      ? [{ type: "image" as const, image: { id: attachment.id as ImageId, mimeType: attachment.mimeType } }]
      : [],
  );
}

type T3Subagent = T3TurnItem & { type: "subagent"; childThreadId: string | null; prompt?: string };

/** A fork tool item reduced to what the contract's tool items carry. */
type ToolUse = { name: string; input: Json; output: string };

type ItemHeader = { id: string; turn: TurnId; at: string };

/**
 * The contract's items for one fork turn item, in transcript order; `harness` is the session's.
 * `precedingItems` / `earlierFoldRecords`: the session's transcript items and completed fold records
 * (`completedContextEditRecordOf`) before this one, oldest first; read only by fold and prune records.
 */
export function toTranscriptItems(
  item: T3TurnItem,
  harness: HarnessId,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[] {
  if (isPiToolApprovalItem(item) || isClaudeToolApprovalItem(item, harness)) return [];
  const header = headerOf(item);
  switch (item.type) {
    case "user_message": {
      const injection = injectedContextOf((item as T3TextItem).text);
      if (injection !== undefined) return [{ ...header, type: "context_injected", ...injection }];
      const sentText = withoutContextReferences((item as T3TextItem).text);
      const images = imageRefsOf(item as T3UserMessage);
      return [{ ...header, type: "user", content: [{ type: "text", text: sentText }, ...images] }];
    }
    case "assistant_message":
      return [{ ...header, type: "assistant", text: (item as T3TextItem).text }];
    case "reasoning":
      return [{ ...header, type: "reasoning", text: (item as T3TextItem).text }];
    case "dynamic_tool":
      return dynamicToolItems(item as T3DynamicTool, precedingItems, earlierFoldRecords);
    case "command_execution":
      return toolItems(item, commandToolUse(item as T3CommandExecution));
    case "file_change":
      return toolItems(item, fileChangeToolUse(item as T3FileChange, harness));
    case "subagent":
      return [subagentItem(item as T3Subagent, harness)];
    case "system_notice":
      return [noticeItem(item as T3SystemNotice)];
    default:
      return [nativeItem(item, harness)];
  }
}

function dynamicToolItems(
  item: T3DynamicTool,
  precedingItems: readonly TranscriptItem[],
  earlierFoldRecords: readonly ContextEditRecord[],
): TranscriptItem[] {
  if (!isContextEditRecord(item.toolName)) return toolItems(item, dynamicToolUse(item));
  if (!ENDED_ITEM_STATUSES.has(item.status)) return [];
  const record = completedContextEditRecordOf(item);
  const editItems = record === undefined ? undefined : contextEditItems(record, precedingItems, earlierFoldRecords);
  return editItems ?? toolItems(item, dynamicToolUse(item));
}

/** A completed fold or prune record as `contextEdits.ts` reads it; `undefined` for any other item. */
export function completedContextEditRecordOf(item: T3TurnItem): ContextEditRecord | undefined {
  if (item.type !== "dynamic_tool" || item.status !== "completed") return undefined;
  const tool = item as T3DynamicTool;
  if (!isContextEditRecord(tool.toolName)) return undefined;
  const output = tool.output !== undefined && isRecord(tool.output) ? tool.output : undefined;
  return {
    header: headerOf(tool),
    toolName: tool.toolName!,
    content: isRecord(tool.input) ? tool.input.content : undefined,
    details: output?.details,
  };
}

function noticeItem(item: T3SystemNotice): TranscriptItem {
  const level = item.level === "warning" || item.level === "error" ? item.level : "info";
  return { ...headerOf(item), type: "notice", origin: { kind: "harness" }, level, text: item.message };
}

function subagentItem(item: T3Subagent, harness: HarnessId): TranscriptItem {
  if (item.childThreadId === null) return nativeItem(item, harness);
  const session = item.childThreadId as SessionId;
  return { ...headerOf(item), type: "subagent", session, title: item.title ?? item.prompt ?? "" };
}

function nativeItem(item: T3TurnItem, harness: HarnessId): TranscriptItem {
  return { ...headerOf(item), type: "native", harness, kind: item.type, data: item as unknown as Json };
}

function headerOf(item: T3TurnItem): ItemHeader {
  return {
    id: item.id,
    turn: encodeTurnId({ threadId: item.threadId, runId: item.runId ?? NO_RUN_ID }),
    // `startedAt` stays fixed while a streamed item changes, so `at` is stable across reads.
    at: item.startedAt ?? item.updatedAt,
  };
}

function toolItems(item: T3TurnItem, tool: ToolUse): TranscriptItem[] {
  const header = headerOf(item);
  const callId = item.nativeItemRef?.nativeId ?? item.id;
  const call: TranscriptItem = { ...header, type: "tool_call", callId, name: tool.name, input: tool.input };
  if (!ENDED_ITEM_STATUSES.has(item.status)) return [call];

  const isError = item.status !== "completed";
  const resultId = `${item.id}${TOOL_RESULT_ID_SUFFIX}`;
  const result: TranscriptItem = { ...header, id: resultId, type: "tool_result", callId, output: tool.output, isError };
  return [call, result];
}

function dynamicToolUse(item: T3DynamicTool): ToolUse {
  const output = item.output === undefined ? "" : toolOutputText(item.output);
  return { name: item.toolName ?? item.title ?? item.type, input: item.input, output };
}

function commandToolUse(item: T3CommandExecution): ToolUse {
  const input = withoutUndefined({ command: item.input, description: item.description });
  return { name: item.title ?? item.type, input, output: item.output ?? "" };
}

/** The fork keeps a file change's arguments, not the tool's output text. */
function fileChangeToolUse(item: T3FileChange, harness: HarnessId): ToolUse {
  const input = withoutUndefined({
    path: item.fileName,
    operation: item.operation,
    oldText: item.oldStr,
    newText: item.newStr,
    diff: item.diffStr,
  });
  // A failed Pi write or edit without a patch carries its error text (e.g. a blocking hook's reason) as `diffStr`;
  // so does a Claude one the user declined, whose text starts with the fork's decline line. Otherwise Codex and
  // Claude keep a real diff there, which is no output.
  const isFailed = ENDED_ITEM_STATUSES.has(item.status) && item.status !== "completed" && item.diffStr !== undefined;
  const isDeclinedClaudeCall = harness === "claude-bare" && item.diffStr?.startsWith(CLAUDE_DECLINE_LINE) === true;
  const isFailedWithText = isFailed && (harness === "pi-bare" || isDeclinedClaudeCall);
  return { name: item.title ?? item.type, input, output: isFailedWithText ? item.diffStr! : "" };
}

/**
 * A tool output as text. The fork stores Codex's and Claude's MCP results as content blocks or `{ error }`,
 * Pi's as `{ content, details? }`. Only the text blocks count: image blocks (base64) never become text.
 */
function toolOutputText(output: Json): string {
  const blocks = Array.isArray(output) ? output : isRecord(output) && Array.isArray(output.content) ? output.content : undefined;
  if (blocks && blocks.length > 0 && blocks.every((block) => isRecord(block) && typeof block.type === "string")) {
    return blocks.filter(isTextBlock).map((block) => block.text).join("\n");
  }
  if (isErrorRecord(output)) return output.error;
  return textOf(output);
}

function isTextBlock(block: Json): block is { type: "text"; text: string } {
  return isRecord(block) && block.type === "text" && typeof block.text === "string";
}

function isErrorRecord(value: Json): value is { error: string } {
  return isRecord(value) && typeof value.error === "string";
}

function isRecord(value: Json): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function textOf(value: Json): string {
  return typeof value === "string" ? value : JSON.stringify(value);
}

function withoutUndefined(fields: Record<string, string | undefined>): { [key: string]: Json } {
  const entries = Object.entries(fields).filter((entry): entry is [string, string] => entry[1] !== undefined);
  return Object.fromEntries(entries);
}
