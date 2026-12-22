// Reading a Pi session file: its header, its entries and the active branch, as Pi 1.11 writes them (contract pi-facts).
// - Pure: takes the file's content, never a path; callers read the file
// - A line that is no JSON entry (one cut off mid-write) is skipped, as Pi skips it; a file without a valid header
//   line rejects `invalid_input`, where Pi exits
// - The active branch is the walk from the leaf (the last entry line) to the root by `parentId`, root first; entries
//   on other branches are never part of it
// - Declares by hand the Pi fields the engine reads; everything else of an entry passes unread
// Works with `transcriptItems.ts`, which maps the branch to turns and items, and the catalogue.
import { EngineError, type Json } from "harness-bridge";

export type PiSessionHeader = {
  type: "session";
  version: number;
  id: string;
  timestamp: string;
  cwd: string;
  parentSession?: string;
};

export type PiTextBlock = { type: "text"; text: string };
/** `data`: base64. */
export type PiImageBlock = { type: "image"; data: string; mimeType: string };
export type PiThinkingBlock = { type: "thinking"; thinking: string };
export type PiToolCallBlock = { type: "toolCall"; id: string; name: string; arguments: Json };

export type PiUsage = {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  totalTokens: number;
  cost?: { total: number };
};

export type PiStopReason = "stop" | "length" | "toolUse" | "error" | "aborted";

/** Every message carries `timestamp` in ms. */
export type PiUserMessage = { role: "user"; content: string | (PiTextBlock | PiImageBlock)[]; timestamp: number };
export type PiAssistantMessage = {
  role: "assistant";
  content: (PiTextBlock | PiThinkingBlock | PiToolCallBlock)[];
  usage: PiUsage;
  stopReason: PiStopReason;
  errorMessage?: string;
  provider?: string;
  model?: string;
  timestamp: number;
};
/**
 * Pi's record of a call a tool made while it ran (a codemode script's call): `id` is `<callerId>/<n>`; `arguments`
 * is absent when Pi kept only their size (`argumentsBytes`); `error` is cut to 500 characters.
 */
export type PiNestedCallRecord = {
  id: string;
  name: string;
  status: "ok" | "error" | "unfinished";
  arguments?: Json;
  argumentsBytes?: number;
  durationMs?: number;
  error?: string;
};
/**
 * `nestedCalls`: the calls the tool made, of all depths in start order, set only when one ran. `usage`: what the tool
 * used (a script's nested calls and `models.*`), counted once as Pi counts it.
 */
export type PiToolResultMessage = {
  role: "toolResult";
  toolCallId: string;
  toolName: string;
  content: (PiTextBlock | PiImageBlock)[];
  isError: boolean;
  nestedCalls?: { calls: PiNestedCallRecord[]; complete: boolean };
  usage?: PiUsage;
  timestamp: number;
};
/** An extension's message: a `custom_message` entry in the file, a `role: "custom"` message in the stream. */
export type PiCustomMessage = {
  role: "custom";
  customType: string;
  content: string | (PiTextBlock | PiImageBlock)[];
  display: boolean;
  details?: Json;
  timestamp: number;
};
export type PiUnmappedMessage = { role: "system" | "bashExecution"; timestamp: number };
export type PiMessage = PiUserMessage | PiAssistantMessage | PiToolResultMessage | PiCustomMessage | PiUnmappedMessage;

type PiEntryBase = { id: string; parentId: string | null; timestamp: string };
export type PiMessageEntry = PiEntryBase & {
  type: "message";
  message: PiUserMessage | PiAssistantMessage | PiToolResultMessage | PiUnmappedMessage;
};
export type PiCustomMessageEntry = PiEntryBase & {
  type: "custom_message";
  customType: string;
  content: PiCustomMessage["content"];
  display: boolean;
  details?: Json;
};
export type PiCustomEntry = PiEntryBase & { type: "custom"; customType: string; data?: Json };
export type PiOtherEntry = PiEntryBase & {
  type:
    | "model_change"
    | "thinking_level_change"
    | "session_info"
    | "compaction"
    | "branch_summary"
    | "context_edit"
    | "usage"
    | "label";
};
export type PiEntry = PiMessageEntry | PiCustomMessageEntry | PiCustomEntry | PiOtherEntry;

export type PiSessionFile = { header: PiSessionHeader; entries: PiEntry[] };

/** The header and the entries of a session file, in file order. */
export function parseSessionFile(content: string | Uint8Array): PiSessionFile {
  const text = typeof content === "string" ? content : new TextDecoder().decode(content);
  const lines = text.split("\n");
  const header = parsedLine(lines[0] ?? "");
  if (!isHeader(header)) throw new EngineError("invalid_input", "The session file has no valid Pi session header");
  const entries: PiEntry[] = [];
  for (let index = 1; index < lines.length; index++) {
    const entry = parsedLine(lines[index]!);
    if (isEntry(entry)) entries.push(entry);
  }
  return { header, entries };
}

/** The entries from the root to the leaf (the last entry), following `parentId`; `[]` for no entries. */
export function activeBranch(entries: readonly PiEntry[]): PiEntry[] {
  const entriesById = new Map(entries.map((entry) => [entry.id, entry]));
  const branch: PiEntry[] = [];
  const visitedIds = new Set<string>();
  for (let entry = entries.at(-1); entry !== undefined; entry = entriesById.get(entry.parentId ?? "")) {
    if (visitedIds.has(entry.id)) break;
    visitedIds.add(entry.id);
    branch.push(entry);
  }
  return branch.reverse();
}

/** The message a `custom_message` entry stores, as Pi streams it; its `timestamp` is the entry's. */
export function customMessageOf(entry: PiCustomMessageEntry): PiCustomMessage {
  const { customType, content, display, details } = entry;
  return { role: "custom", customType, content, display, details, timestamp: Date.parse(entry.timestamp) };
}

function parsedLine(line: string): unknown {
  if (line.trim() === "") return undefined;
  try {
    return JSON.parse(line);
  } catch {
    return undefined;
  }
}

function isHeader(value: unknown): value is PiSessionHeader {
  return isRecord(value) && value.type === "session" && typeof value.id === "string" && typeof value.cwd === "string";
}

function isEntry(value: unknown): value is PiEntry {
  return isRecord(value) && typeof value.type === "string" && value.type !== "session" && typeof value.id === "string";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
