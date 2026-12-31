// Reads the content of a Pi session file: its header, its entries and the active branch. The types name only the
// fields the engine reads.
import { setImmediate as yieldToEventLoop } from "node:timers/promises";
import { EngineError, type Json } from "harness-bridge";
import { NEWLINE } from "../files";
import { isPlainObject, parsedJson } from "../values";

/** Bytes parsed between two turns of the event loop: some tens of ms of work on a loaded machine. */
const SLICE_BYTES = 2 * 1024 * 1024;

export type PiSessionHeader = {
  type: "session";
  version: number;
  id: string;
  timestamp: string;
  cwd: string;
  /** The engine's own field, which Pi does not know: the session's Pi processes see `cwd` read-only. */
  readOnly?: true;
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
  cost?: { total: number; input: number; output: number; cacheRead: number; cacheWrite: number };
};

export type PiStopReason = "stop" | "length" | "toolUse" | "error" | "aborted";

export type PiUserMessage = { role: "user"; content: string | (PiTextBlock | PiImageBlock)[]; timestamp: number };
export type PiAssistantMessage = {
  role: "assistant";
  content: (PiTextBlock | PiThinkingBlock | PiToolCallBlock)[];
  usage: PiUsage;
  stopReason: PiStopReason;
  errorMessage?: string;
  provider: string;
  model: string;
  /** When the model was asked, in ms. */
  timestamp: number;
};
/** Pi's record of a call a tool made while it ran. */
export type PiNestedCallRecord = {
  /** `<id of the calling call>/<n>`. */
  id: string;
  name: string;
  status: "ok" | "error" | "unfinished";
  /** Absent when Pi kept only their size, `argumentsBytes`. */
  arguments?: Json;
  argumentsBytes?: number;
  durationMs?: number;
  error?: string;
};
export type PiToolResultMessage = {
  role: "toolResult";
  toolCallId: string;
  toolName: string;
  content: (PiTextBlock | PiImageBlock)[];
  isError: boolean;
  /** The tool's own data beside its output: `patch` is a unified patch, `card` is for people to see. */
  details?: Json;
  /** Absent when the tool did not run. */
  durationMs?: number;
  /** The calls the tool made, of all depths in start order. */
  nestedCalls?: { calls: PiNestedCallRecord[]; complete: boolean };
  /** What the tool used in all, its nested calls included. */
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

/** The header and the entries in file order, without broken lines; `invalid_input` for a file without a header. */
export function parseSessionFile(content: string | Uint8Array): PiSessionFile {
  const lines = linesOf(content);
  return { header: headerOf(lines[0] ?? ""), entries: entriesOf(lines) };
}

/**
 * `parseSessionFile` with turns of the event loop between slices of the content and one before it answers.
 * `finish` is applied to the header and each entry within their slice.
 */
export async function parseSessionFileInSlices(
  content: Buffer,
  finish: <Value>(value: Value) => Value,
): Promise<PiSessionFile> {
  const decoder = new TextDecoder();
  let header: PiSessionHeader | undefined;
  const entries: PiEntry[] = [];
  let sliceBytes = 0;
  for (const lineBytes of byteLinesOf(content)) {
    const line = decoder.decode(lineBytes);
    if (header === undefined) {
      header = finish(headerOf(line));
    } else {
      const entry = parsedJson(line);
      if (isEntry(entry)) entries.push(finish(entry));
    }
    sliceBytes += lineBytes.length;
    if (sliceBytes >= SLICE_BYTES) {
      await yieldToEventLoop();
      sliceBytes = 0;
    }
  }
  await yieldToEventLoop();
  return { header: header!, entries };
}

/** The entries of a part of a session file, in file order. */
export function parseEntries(content: string | Uint8Array): PiEntry[] {
  return entriesOf(linesOf(content));
}

/** The entries from the root to the leaf, which is the last of `entries`. */
export function activeBranch<Entry extends { id: string; parentId: string | null }>(entries: readonly Entry[]): Entry[] {
  const entriesById = new Map(entries.map((entry) => [entry.id, entry]));
  const branch: Entry[] = [];
  const visitedIds = new Set<string>();
  for (let entry = entries.at(-1); entry !== undefined; entry = entriesById.get(entry.parentId ?? "")) {
    const isCyclic = visitedIds.has(entry.id);
    if (isCyclic) break;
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

function linesOf(content: string | Uint8Array): string[] {
  const text = typeof content === "string" ? content : new TextDecoder().decode(content);
  return text.split("\n");
}

/** The lines `linesOf` answers, undecoded and one at a time. */
function* byteLinesOf(content: Buffer): Generator<Buffer> {
  let start = 0;
  for (let end = content.indexOf(NEWLINE); end !== -1; end = content.indexOf(NEWLINE, start)) {
    yield content.subarray(start, end);
    start = end + 1;
  }
  yield content.subarray(start);
}

function headerOf(line: string): PiSessionHeader {
  const header = parsedJson(line);
  if (!isHeader(header)) throw new EngineError("invalid_input", "The session file has no valid Pi session header");
  return header;
}

function entriesOf(lines: readonly string[]): PiEntry[] {
  return lines.map(parsedJson).filter(isEntry);
}

function isHeader(value: unknown): value is PiSessionHeader {
  return (
    isPlainObject(value) && value.type === "session" && typeof value.id === "string" && typeof value.cwd === "string"
  );
}

function isEntry(value: unknown): value is PiEntry {
  return (
    isPlainObject(value) && typeof value.type === "string" && value.type !== "session" && typeof value.id === "string"
  );
}
