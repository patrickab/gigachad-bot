// Reading Pi session files into turns and transcript items (`src/pi/sessionFile.ts`, `transcriptItems.ts`, `ids.ts`):
// files written here in Pi's format, read through the stored path, and the same messages fed through the live path.
// Folds and prunes, and a codemode result's `nestedCalls` record, are checked against the items (and turn usage) they
// must give.
import { crc32, deflateSync } from "node:zlib";
import { afterAll, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { HarnessId, Json, SessionId, TranscriptItem } from "harness-bridge";

import { encodeTurnId } from "../../src/pi/ids";
import registerHarnessBridge from "../../src/pi/piExtension";
import { activeBranch, parseSessionFile, type PiEntry, type PiMessage } from "../../src/pi/sessionFile";
import {
  Conversation,
  INJECTED_CONTEXT_TYPE,
  STEER_MARK_TYPE,
  TURN_HANDLED_TYPE,
  TURN_HANDLED_WITHOUT_RUN,
  TURN_MARKER_TYPE,
  messageAt,
  readConversation,
} from "../../src/pi/transcriptItems";

const SESSION_START_MS = Date.parse("2026-01-01T00:00:00.000Z");
const ENTRY_SPACING_MS = 1_000;
const PNG_BYTES = new Uint8Array([137, 80, 78, 71, 1, 2, 3]);

const temporaryDirectory = await mkdtemp(join(tmpdir(), "pi-session-reader-"));
afterAll(() => rm(temporaryDirectory, { recursive: true, force: true }));

type Fields = { [key: string]: Json };

/** Writes a session file as Pi does: one entry per line, each chained to the leaf, the leaf moved by `branchFrom`. */
class PiSessionWriter {
  readonly sessionId = crypto.randomUUID() as SessionId;
  readonly lines: Fields[] = [
    { type: "session", version: 3, id: this.sessionId, timestamp: new Date(SESSION_START_MS).toISOString(), cwd: "/work" },
  ];
  #leafId: string | null = null;
  #entryCount = 0;
  #clockMs = SESSION_START_MS;

  /** Appends an entry of `type`; answers its id. */
  append(type: string, fields: Fields, timestampMs = this.tick()): string {
    const id = (++this.#entryCount).toString(16).padStart(8, "0");
    this.lines.push({ type, id, parentId: this.#leafId, timestamp: new Date(timestampMs).toISOString(), ...fields });
    this.#leafId = id;
    return id;
  }

  tick(): number {
    this.#clockMs += ENTRY_SPACING_MS;
    return this.#clockMs;
  }

  message(message: Fields): string {
    const timestamp = this.tick();
    return this.append("message", { message: { ...message, timestamp } }, timestamp);
  }

  user(content: Json): string {
    return this.message({ role: "user", content });
  }

  assistant(content: Json, stopReason = "stop", usage: Fields = usageOf(10, 5, 0.01), errorMessage?: string): string {
    const fields: Fields = { role: "assistant", content, stopReason, usage, provider: "fake", model: "fake-model" };
    return this.message(errorMessage === undefined ? fields : { ...fields, errorMessage });
  }

  toolResult(toolCallId: string, content: Json, isError = false): string {
    return this.message({ role: "toolResult", toolCallId, toolName: "bash", content, isError });
  }

  /** A codemode call's result, carrying Pi's record of the script's calls and what the script used. */
  codemodeResult(toolCallId: string, nestedCalls: Fields[], usage: Fields): string {
    const content = [text("Script completed")];
    const record = { calls: nestedCalls, complete: true };
    return this.message({ role: "toolResult", toolCallId, toolName: "codemode", content, isError: false, nestedCalls: record, usage });
  }

  marker(turnKey: string): string {
    return this.append("custom", { customType: TURN_MARKER_TYPE, data: { turn: turnKey } });
  }

  steerMark(userTimestampMs: number): string {
    return this.append("custom", { customType: STEER_MARK_TYPE, data: { timestamp: userTimestampMs } });
  }

  customMessage(customType: string, content: Json, details: Json, display = true): string {
    return this.append("custom_message", { customType, content, display, details });
  }

  injection(turnKey: string, text: string): string {
    const details = { turn: turnKey, text, summary: `${text} done`, outcome: "success", source: { kind: "process", name: "build" }, react: true };
    return this.customMessage(INJECTED_CONTEXT_TYPE, `<injected>${text}</injected>`, details);
  }

  /** Moves the leaf: the next entry continues from `entryId`. */
  branchFrom(entryId: string): void {
    this.#leafId = entryId;
  }

  /** The `timestamp` of the message of entry `entryId`. */
  messageTimestampOf(entryId: string): number {
    const entry = this.lines.find((line) => line.id === entryId) as { message: { timestamp: number } };
    return entry.message.timestamp;
  }

  async write(): Promise<string> {
    const path = join(temporaryDirectory, `${this.sessionId}.jsonl`);
    await writeFile(path, this.lines.map((line) => `${JSON.stringify(line)}\n`).join(""));
    return path;
  }
}

function usageOf(input: number, output: number, cost: number): Fields {
  return { input, output, cacheRead: 0, cacheWrite: 0, totalTokens: input + output, cost: { total: cost } };
}

const text = (value: string) => ({ type: "text", text: value });

async function branchOf(writer: PiSessionWriter): Promise<PiEntry[]> {
  const file = parseSessionFile(await Bun.file(await writer.write()).bytes());
  return activeBranch(file.entries);
}

async function read(writer: PiSessionWriter): Promise<Conversation> {
  return readConversation(writer.sessionId, await branchOf(writer));
}

function userTexts(items: readonly TranscriptItem[]): string[] {
  return items.flatMap((item) =>
    item.type === "user" ? item.content.flatMap((part) => (part.type === "text" ? [part.text] : [])) : [],
  );
}

test("only the active branch gives items, Pi's system message none", async () => {
  const writer = new PiSessionWriter();
  writer.message({ role: "system", content: "You are Pi." });
  writer.user("one");
  const firstReply = writer.assistant([text("1")]);
  writer.user("abandoned");
  writer.assistant([text("left behind")]);
  writer.branchFrom(firstReply);
  writer.user("kept");
  writer.assistant([text("2")]);

  const { items } = await read(writer);

  expect(userTexts(items)).toEqual(["one", "kept"]);
  expect(items.flatMap((item) => (item.type === "assistant" ? [item.text] : []))).toEqual(["1", "2"]);
});

/** A marker-started turn with a tool call and a steer, a terminal turn, and injections running, started and idle. */
function turnsSession() {
  const writer = new PiSessionWriter();
  writer.marker("engine-turn");
  writer.user("start");
  writer.assistant([{ type: "toolCall", id: "call-1", name: "bash", arguments: { command: "ls" } }], "toolUse");
  writer.injection("engine-turn", "tests passed");
  writer.toolResult("call-1", [text("a.txt")]);
  const steer = writer.user("also this");
  // Pi runs the extension's message handler before it appends the user entry, so a mark may lie on either side.
  writer.steerMark(writer.messageTimestampOf(steer));
  writer.assistant([text("done")]);
  const terminalUser = writer.user("from the terminal");
  writer.assistant([text("terminal reply")]);
  writer.marker("injected-turn");
  writer.injection("injected-turn", "build failed");
  writer.assistant([text("fixing")]);
  writer.injection("idle-key", "later");
  return { writer, terminalUser };
}

test("turns: a marker's, a steer in its turn, a terminal one by its user entry, injections by their turn", async () => {
  const { writer, terminalUser } = turnsSession();
  const turnOf = (key: string) => encodeTurnId(writer.sessionId, key);

  const conversation = await read(writer);
  const itemTurns = conversation.items.map((item) => [item.type, item.turn]);

  expect(conversation.turns().map((turn) => turn.key)).toEqual(["engine-turn", terminalUser, "injected-turn"]);
  expect(itemTurns).toEqual([
    ["user", turnOf("engine-turn")],
    ["tool_call", turnOf("engine-turn")],
    ["context_injected", turnOf("engine-turn")],
    ["tool_result", turnOf("engine-turn")],
    ["user", turnOf("engine-turn")],
    ["assistant", turnOf("engine-turn")],
    ["user", turnOf(terminalUser)],
    ["assistant", turnOf(terminalUser)],
    ["context_injected", turnOf("injected-turn")],
    ["assistant", turnOf("injected-turn")],
    ["context_injected", turnOf("idle-key")],
  ]);
  const injected = conversation.items.find((item) => item.type === "context_injected");
  expect(injected).toMatchObject({
    text: "tests passed",
    summary: "tests passed done",
    outcome: "success",
    source: { kind: "process", name: "build" },
    react: true,
  });
});

test("user text and images, assistant text, reasoning, tool call and its result by callId", async () => {
  const writer = new PiSessionWriter();
  const image = { type: "image", data: Buffer.from(PNG_BYTES).toString("base64"), mimeType: "image/png" };
  writer.user([text("look"), image]);
  writer.assistant(
    [
      { type: "thinking", thinking: "hmm" },
      text("I see"),
      { type: "toolCall", id: "call-9", name: "read", arguments: { path: "x" } },
    ],
    "toolUse",
  );
  writer.toolResult("call-9", [text("no such file")], true);

  const { items } = await read(writer);
  const shapes = items.map(({ id: _id, turn: _turn, at: _at, ...shape }) => shape);

  expect(shapes).toEqual([
    { type: "user", content: [{ type: "text", text: "look" }, { type: "image", image: { id: expect.any(String), mimeType: "image/png" } }] },
    { type: "reasoning", text: "hmm" },
    { type: "assistant", text: "I see" },
    { type: "tool_call", callId: "call-9", name: "read", input: { path: "x" } },
    { type: "tool_result", callId: "call-9", output: "no such file", isError: true },
  ]);
});

test("item ids are unique and equal on a second read", async () => {
  const { writer } = turnsSession();

  const firstIds = (await read(writer)).items.map((item) => item.id);
  const secondIds = (await read(writer)).items.map((item) => item.id);

  expect(new Set(firstIds).size).toBe(firstIds.length);
  expect(secondIds).toEqual(firstIds);
});

/** The prefixes of an assistant message as Pi streams it: each block growing, then the next one appearing. */
function growingVersions(message: PiMessage): PiMessage[] {
  if (message.role !== "assistant") return [];
  return message.content.flatMap((block, index) => {
    const earlier = message.content.slice(0, index);
    const partial = block.type === "text" ? { ...block, text: block.text.slice(0, 1) } : block;
    return [{ ...message, content: [...earlier, partial] }];
  });
}

/** Feeds `branch` as the live path does; answers its conversation and the last announced version of each item. */
function feedLive(session: SessionId, branch: readonly PiEntry[]) {
  const live = new Conversation(session);
  const announced = new Map<string, TranscriptItem>();
  const steerMarks = branch.filter((entry) => entry.type === "custom" && entry.customType === STEER_MARK_TYPE);
  for (const entry of branch) {
    if (entry.type === "custom" && entry.customType === TURN_MARKER_TYPE) live.addEntry(entry);
    if (entry.type === "message") {
      // On the wire the steer mark's `entry_appended` comes before the steered message.
      const mark = steerMarks.find((candidate) => candidate.type === "custom" && (candidate.data as Fields).timestamp === entry.message.timestamp);
      if (mark !== undefined) live.addEntry(mark);
      const at = messageAt(entry.message);
      for (const version of growingVersions(entry.message)) {
        for (const item of live.previewMessage(version, at)) announced.set(item.id, item);
      }
      for (const item of live.addMessage(entry.message, at, null)) announced.set(item.id, item);
    }
    if (entry.type === "custom_message") {
      // The service gives a custom message the time of its stored entry.
      const message = { role: "custom" as const, customType: entry.customType, content: entry.content, display: entry.display, details: entry.details, timestamp: 0 };
      for (const item of live.addMessage(message, entry.timestamp, null)) announced.set(item.id, item);
    }
  }
  return { live, announced };
}

test("messages fed live as growing stream messages give the stored items", async () => {
  const writer = new PiSessionWriter();
  writer.marker("first");
  writer.user("go");
  writer.assistant([{ type: "thinking", thinking: "plan" }, text("calling"), { type: "toolCall", id: "c1", name: "ls", arguments: {} }], "toolUse");
  writer.toolResult("c1", [text("listing")]);
  const steer = writer.user("steered");
  writer.steerMark(writer.messageTimestampOf(steer));
  writer.assistant([text("finished")]);
  writer.marker("second");
  writer.injection("second", "background result");
  writer.assistant([text("noted")]);
  const branch = await branchOf(writer);
  const storedItems = readConversation(writer.sessionId, branch).items;

  const { live, announced } = feedLive(writer.sessionId, branch);

  expect(live.items).toEqual(storedItems);
  expect([...announced.values()]).toEqual([...storedItems]);
});

test("a displayed custom message gives the same native item live and stored; hidden and unresolved ones give none", async () => {
  const writer = new PiSessionWriter();
  writer.marker("first");
  writer.user("go");
  writer.assistant([text("done")]);
  writer.customMessage("open-file", "The user opened /work/a.txt", { path: "/work/a.txt" });
  writer.customMessage("hidden-note", "not shown", {}, false);
  writer.customMessage("context-fold", "[folded nothing]", { folds: [] });
  writer.customMessage(INJECTED_CONTEXT_TYPE, "without its details", {});
  const branch = await branchOf(writer);

  const storedItems = readConversation(writer.sessionId, branch).items;
  const { live } = feedLive(writer.sessionId, branch);

  expect(live.items).toEqual(storedItems);
  expect(storedItems.slice(2)).toEqual([
    {
      id: expect.any(String),
      turn: encodeTurnId(writer.sessionId, "first"),
      at: expect.any(String),
      type: "native",
      harness: "pi" as HarnessId,
      kind: "custom/open-file",
      data: { content: "The user opened /work/a.txt", details: { path: "/work/a.txt" }, display: true },
    },
  ]);
});

test("a conversation a skill opened starts its turn with the skill's message; one before a user message still gives none", async () => {
  const opened = new PiSessionWriter();
  const skill = opened.customMessage("skill-prompt", "Review the code", {});
  opened.assistant([text("reviewed")]);
  opened.user("thanks");
  const conversation = readConversation(opened.sessionId, await branchOf(opened));
  expect(conversation.items.map((item) => item.type)).toEqual(["native", "assistant", "user"]);
  expect(conversation.items.slice(0, 2).map((item) => item.turn)).toEqual(Array(2).fill(encodeTurnId(opened.sessionId, skill)));

  const usual = new PiSessionWriter();
  usual.customMessage("open-file", "The user opened /work/a.txt", {});
  usual.user("go");
  usual.assistant([text("done")]);
  expect(readConversation(usual.sessionId, await branchOf(usual)).items.map((item) => item.type)).toEqual(["user", "assistant"]);
});

test("turn results for stop, aborted, error and a turn without an end; context usage from the last counted usage", async () => {
  const writer = new PiSessionWriter();
  writer.user("one");
  writer.assistant([{ type: "toolCall", id: "c1", name: "ls", arguments: {} }], "toolUse", usageOf(100, 10, 0.5));
  writer.toolResult("c1", [text("ok")]);
  writer.assistant([text("done")], "stop", usageOf(120, 20, 0.25));
  writer.user("two");
  writer.assistant([text("cut")], "aborted", usageOf(900, 1, 0));
  writer.user("three");
  writer.assistant([], "error", usageOf(0, 0, 0), "rate limited");
  writer.user("four");
  writer.assistant([{ type: "toolCall", id: "c2", name: "ls", arguments: {} }], "toolUse", usageOf(300, 30, 0));
  writer.toolResult("c2", [text("ok")]);

  const conversation = await read(writer);

  expect(conversation.turns().map((turn) => turn.result)).toEqual([
    { status: "completed", usage: { inputTokens: 220, outputTokens: 30, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: 0.75 } },
    { status: "interrupted" },
    { status: "failed", reason: "error", message: "rate limited" },
    undefined,
  ]);
  expect(conversation.contextTokens()).toBe(330);
});

test("a turn whose message Pi handled without a run ends by its record; a marker alone leaves it without an end", async () => {
  const writer = new PiSessionWriter();
  writer.marker("handled");
  writer.append("custom", { customType: TURN_HANDLED_TYPE, data: { turn: "handled" } });
  writer.marker("cut-short");

  const conversation = await read(writer);

  expect(conversation.turns().map((turn) => turn.result)).toEqual([TURN_HANDLED_WITHOUT_RUN, undefined]);
});

test("a fold with children and ledger and a prune give context_folded and context_pruned items", async () => {
  const writer = new PiSessionWriter();
  const firstUser = writer.user("one");
  writer.assistant([text("1")]);
  const secondUser = writer.user("two");
  writer.assistant([{ type: "toolCall", id: "c1", name: "bash", arguments: {} }], "toolUse");
  writer.toolResult("c1", [text("x".repeat(400))]);
  writer.assistant([text("2")]);
  const firstFold = {
    id: "f1", summary: "turn one", title: "First", fromTurn: 1, toTurn: 1,
    fromTs: writer.messageTimestampOf(firstUser), toTs: writer.messageTimestampOf(firstUser),
    ledger: [{ id: "l1", text: "keep A" }, { id: "l2", text: "drop B" }], beforeChars: 400, afterChars: 40,
  };
  writer.customMessage("context-fold", "[folded]", { folds: [firstFold] });
  writer.customMessage("context-prune-summary", "pruned c1", { toolCallRefs: [{ shortId: "a", toolCallId: "c1" }] });
  writer.user("three");
  writer.assistant([text("3")]);
  const epoch = {
    id: "f2", summary: "epoch", fromTurn: 1, toTurn: 2, fromTs: writer.messageTimestampOf(firstUser),
    toTs: writer.messageTimestampOf(secondUser), children: ["f1"], supersedes: ["l2"], ledger: [{ id: "l3", text: "keep C" }],
  };
  writer.customMessage("context-fold", [text("[epoch]")], { folds: [epoch] });

  const { items } = await read(writer);
  const editItems: TranscriptItem[] = items.filter((item) => item.type === "context_folded" || item.type === "context_pruned");
  const [firstUserItem, firstAnswerItem] = items;
  const [firstFoldItem, pruneItem, epochItem] = editItems;
  const headerOf = (item: TranscriptItem) => ({ id: item.id, turn: item.turn, at: item.at });
  const firstFoldDetail = {
    from: firstUserItem!.id,
    to: firstAnswerItem!.id,
    summary: "turn one",
    freedTokens: 90, // (beforeChars 400 - afterChars 40) / 4
    freedTokensEstimated: true,
    title: "First",
  };

  expect(editItems).toEqual([
    { ...headerOf(firstFoldItem!), type: "context_folded", ...firstFoldDetail, ledger: ["keep A", "drop B"] },
    {
      ...headerOf(pruneItem!),
      type: "context_pruned",
      callIds: ["c1"],
      summary: "pruned c1",
      freedTokens: 98, // (the 400 output characters of c1 - the 9 of the summary) / 4, rounded up
      freedTokensEstimated: true,
    },
    {
      ...headerOf(epochItem!),
      type: "context_folded",
      from: firstUserItem!.id,
      to: pruneItem!.id,
      summary: "epoch",
      freedTokens: null,
      ledger: ["keep C"],
      children: [{ ...firstFoldDetail, ledger: ["keep A"] }],
    },
  ]);
});

test("a tool result carries the run time Pi kept for it, and none when Pi kept none", async () => {
  const writer = new PiSessionWriter();
  writer.marker("timed-turn");
  writer.user("run both");
  const callIds = ["timed", "blocked"];
  writer.assistant(callIds.map((id) => ({ type: "toolCall", id, name: "bash", arguments: {} })), "toolUse", usageOf(1, 1, 0));
  writer.message({ role: "toolResult", toolCallId: "timed", toolName: "bash", content: [text("ok")], isError: false, durationMs: 8400 });
  writer.toolResult("blocked", [text("not allowed")], true);

  const results = (await read(writer)).items.filter((item) => item.type === "tool_result");
  expect(results.map((item) => ("durationMs" in item ? item.durationMs : "absent"))).toEqual([8400, "absent"]);
});

test("a tool result carries the card in its tool's details, and none when the tool gave none", async () => {
  const card = { title: "wave merged", rows: [{ label: "tasks", text: "2" }] };
  const fieldsByCall: Record<string, Fields> = { shown: { details: { result: {}, card } }, empty: { details: { card: null } }, other: { details: { result: {} } }, bare: {} };
  const writer = new PiSessionWriter();
  writer.marker("card-turn");
  writer.user("run all");
  const calls = Object.keys(fieldsByCall).map((id) => ({ type: "toolCall", id, name: "report", arguments: {} }));
  writer.assistant(calls, "toolUse", usageOf(1, 1, 0));
  for (const [toolCallId, fields] of Object.entries(fieldsByCall)) {
    writer.message({ role: "toolResult", toolCallId, toolName: "report", content: [text("ok")], isError: false, ...fields });
  }

  const results = (await read(writer)).items.filter((item) => item.type === "tool_result");
  expect(results.map((item) => ("card" in item ? item.card : "absent"))).toEqual([card, "absent", "absent", "absent"]);
});

/** A turn whose codemode call carries `nestedCalls` (none when `undefined`), then a bash call and a final answer. */
function codemodeSession(nestedCalls: Fields[] | undefined) {
  const writer = new PiSessionWriter();
  writer.marker("script-turn");
  writer.user("run it");
  writer.assistant([{ type: "toolCall", id: "script", name: "codemode", arguments: { code: "await tools.write()" } }], "toolUse", usageOf(100, 10, 0.5));
  if (nestedCalls === undefined) writer.toolResult("script", [text("Script completed")]);
  else writer.codemodeResult("script", nestedCalls, usageOf(7, 3, 0.125));
  writer.assistant([{ type: "toolCall", id: "after", name: "bash", arguments: {} }], "toolUse", usageOf(120, 20, 0.25));
  writer.toolResult("after", [text("ok")]);
  writer.assistant([text("done")], "stop", usageOf(1, 1, 0));
  return writer;
}

const nestedCases: { name: string; record: Fields; items: Fields[] }[] = [
  {
    name: "ok with arguments",
    record: { id: "script/1", name: "write", status: "ok", arguments: { path: "a.txt" }, durationMs: 3 },
    items: [
      { type: "tool_call", callId: "script/1", name: "write", input: { path: "a.txt" }, parentCallId: "script" },
      { type: "tool_result", callId: "script/1", output: "", isError: false, parentCallId: "script" },
    ],
  },
  {
    name: "error with arguments left out",
    record: { id: "script/2", name: "bash", status: "error", argumentsBytes: 40_000, error: "exit 1" },
    items: [
      { type: "tool_call", callId: "script/2", name: "bash", input: null, parentCallId: "script" },
      { type: "tool_result", callId: "script/2", output: "exit 1", isError: true, parentCallId: "script" },
    ],
  },
  {
    name: "error without its text",
    record: { id: "script/3", name: "bash", status: "error", arguments: {} },
    items: [
      { type: "tool_call", callId: "script/3", name: "bash", input: {}, parentCallId: "script" },
      { type: "tool_result", callId: "script/3", output: "", isError: true, parentCallId: "script" },
    ],
  },
  {
    name: "unfinished, a call of a nested call",
    record: { id: "script/3/1", name: "read", status: "unfinished", arguments: { path: "b.txt" } },
    items: [{ type: "tool_call", callId: "script/3/1", name: "read", input: { path: "b.txt" }, parentCallId: "script/3" }],
  },
];

test.each(nestedCases)("a nested call $name reads between its parent's call and result", async ({ record, items: expected }) => {
  const { items } = await read(codemodeSession([record]));
  const shapes = items.map(({ id: _id, turn: _turn, at: _at, ...shape }) => shape);

  const parentCall = shapes.findIndex((shape) => shape.type === "tool_call" && shape.callId === "script");
  const parentResult = shapes.findIndex((shape) => shape.type === "tool_result" && shape.callId === "script");
  const between: unknown[] = shapes.slice(parentCall + 1, parentResult);
  expect(between).toEqual(expected);
});

test("nested items share their parent result's turn and time, and leave every other item as it was", async () => {
  const withoutRecord = (await read(codemodeSession(undefined))).items;
  const withRecord = (await read(codemodeSession(nestedCases.map((nestedCase) => nestedCase.record)))).items;

  const isNested = (item: TranscriptItem) => (item.type === "tool_call" || item.type === "tool_result") && item.parentCallId !== undefined;
  const nested = withRecord.filter(isNested);
  const parentResult = withRecord.find((item) => item.type === "tool_result" && item.callId === "script")!;
  expect(nested).toHaveLength(7);
  expect(new Set(withRecord.map((item) => item.id)).size).toBe(withRecord.length);
  expect(nested.every((item) => item.turn === parentResult.turn && item.at === parentResult.at)).toBe(true);
  // Each writer has its own session, so only the turn ids differ.
  const withoutTurns = (items: readonly TranscriptItem[]) => items.map(({ turn: _turn, ...rest }) => rest);
  expect(withoutTurns(withRecord.filter((item) => !isNested(item)))).toEqual(withoutTurns(withoutRecord));
});

test("a turn's usage adds a tool result's usage once to its assistant messages'", async () => {
  const conversation = await read(codemodeSession([nestedCases[0]!.record]));

  expect(conversation.turns().map((turn) => turn.result)).toEqual([
    { status: "completed", usage: { inputTokens: 228, outputTokens: 34, cacheReadTokens: 0, cacheWriteTokens: 0, costUsd: 0.875 } },
  ]);
  expect(conversation.contextTokens()).toBe(2);
});

/** The extension's `tool_result` handler. */
function toolResultHandler() {
  type Handler = (event: unknown, context: unknown) => Promise<{ details: { nestedImages?: Json[] } & Fields } | undefined>;
  const handlers = new Map<string, Handler>();
  const api = { registerCommand: () => {}, on: (event: string, handler: Handler) => handlers.set(event, handler) };
  registerHarnessBridge(api as unknown as Parameters<typeof registerHarnessBridge>[0]);
  return (event: unknown) => handlers.get("tool_result")!(event, {});
}

test("a large image counts as returned in the size Pi hands to the script, and is kept in that size", async () => {
  const image = (width: number) => {
    const rows = deflateSync(Buffer.alloc((width + 1) * 10));
    const chunk = (type: string, data: Buffer) => {
      const body = Buffer.concat([Buffer.from(type), data]);
      const length = Buffer.alloc(4);
      length.writeUInt32BE(data.length);
      const sum = Buffer.alloc(4);
      sum.writeUInt32BE(crc32(body));
      return Buffer.concat([length, body, sum]);
    };
    const head = Buffer.alloc(13);
    head.writeUInt32BE(width, 0);
    head.writeUInt32BE(10, 4);
    head[8] = 8;
    const png = [Buffer.from("\x89PNG\r\n\x1a\n", "latin1"), chunk("IHDR", head), chunk("IDAT", rows), chunk("IEND", Buffer.alloc(0))];
    return { type: "image", mimeType: "image/png", data: Buffer.concat(png).toString("base64") };
  };
  const original = image(2400);
  const { resizeImage } = await import("@earendil-works/pi-coding-agent");
  const { data, mimeType, wasResized } = (await resizeImage(Buffer.from(original.data, "base64"), original.mimeType))!;
  expect(wasResized).toBe(true);
  const resized = { type: "image", mimeType, data };

  const finishCall = toolResultHandler();
  await finishCall({ toolCallId: "a/1", parentToolCallId: "a", content: [original] });
  expect(await finishCall({ toolCallId: "a", content: [resized] })).toBeUndefined();
  await finishCall({ toolCallId: "b/1", parentToolCallId: "b", content: [original] });
  expect((await finishCall({ toolCallId: "b", content: [] }))?.details.nestedImages).toEqual([resized]);
});

test("images of a script's calls reach its result's item once, the model only what the script returned", async () => {
  const finishCall = toolResultHandler();
  const imageOf = (bytes: string) => ({ type: "image", mimeType: "image/png", data: Buffer.from(bytes).toString("base64") });
  const finish = (toolCallId: string, content: Json, parentToolCallId?: string) =>
    finishCall({ toolCallId, parentToolCallId, content, details: { patch: "p" } });

  expect(await finish("script/1", [imageOf("returned")], "script")).toBeUndefined();
  await finish("script/2/1", [imageOf("deep")], "script/2");
  await finish("script/2", [text("no image")], "script");
  await finish("script/3", [imageOf("deep")], "script");
  const content = [text("Script completed"), imageOf("returned")];
  const { details } = (await finish("script", content))!;
  expect(await finish("later", content)).toBeUndefined();

  const writer = new PiSessionWriter();
  writer.marker("script-turn");
  writer.user("look");
  writer.assistant([{ type: "toolCall", id: "script", name: "codemode", arguments: {} }], "toolUse");
  writer.message({ role: "toolResult", toolCallId: "script", toolName: "codemode", content, isError: false, details });
  const conversation = await read(writer);
  const result = conversation.items.find((item) => item.type === "tool_result")!;
  const images = "images" in result ? (result.images ?? []) : [];
  expect(images.map(({ id }) => Buffer.from(conversation.image(id)).toString())).toEqual(["returned", "deep"]);
  expect("diff" in result && result.diff).toBe("p");
});

test("a script with more images than are kept says how many are missing", async () => {
  const finishCall = toolResultHandler();
  const imageOf = (index: number) => ({ type: "image", mimeType: "image/png", data: Buffer.from(`shot ${index}`).toString("base64") });
  for (let index = 0; index < 23; index += 1) await finishCall({ toolCallId: `s/${index}`, parentToolCallId: "s", content: [imageOf(index)] });
  await finishCall({ toolCallId: "s/again", parentToolCallId: "s", content: [imageOf(22)] });
  const { details } = (await finishCall({ toolCallId: "s", content: [] }))!;
  expect(details.nestedImages).toHaveLength(20);

  const writer = new PiSessionWriter();
  writer.marker("script-turn");
  writer.user("look");
  writer.assistant([{ type: "toolCall", id: "s", name: "codemode", arguments: {} }], "toolUse");
  writer.message({ role: "toolResult", toolCallId: "s", toolName: "codemode", content: [text("done")], isError: false, details });
  const result = (await read(writer)).items.find((item) => item.type === "tool_result")!;
  expect("output" in result && result.output).toBe("done\n[3 earlier images of this script not kept, only the latest are shown]");
});
