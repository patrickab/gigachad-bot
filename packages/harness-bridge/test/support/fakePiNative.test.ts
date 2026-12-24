// The fake Pi, driven over its RPC stdin and stdout as the Pi engine drives it: the session file it
// writes (Pi's header, one entry per message, chained by parentId), the conversation a second process loads from it,
// its queues, abort and failure, its extension host with Pi's tree navigation, a message's live usage as Pi streams
// it, usage that follows the active branch, the tool loadout Pi records and restores, and a scripted codemode call
// with its nested calls.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  busyUntilAborted,
  type CodemodeNestedCall,
  codemodeToolCall,
  FAKE_PI_MESSAGE_USAGE,
  FAKE_PI_REPLY_PREFIX,
  failingTurn,
  fakePiNativeCommand,
  type FakePiUsage,
  fakePiPrompt,
  foldContext,
  loadedDefinition,
  reasoning,
  reply,
  revealActiveTools,
  revealConversation,
  revealSteer,
  streamedText,
  streamedUsage,
  toolCall,
} from "./fakePi";

type PiRecord = Record<string, unknown>;
type Entry = PiRecord & { type: string; id: string; parentId: string | null };
type Message = { role: string; content: string | { type: string; text?: string }[]; stopReason?: string } & PiRecord;

let root: string;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "fake-pi-native-"));
});

afterAll(async () => {
  await rm(root, { recursive: true, force: true });
});

/** The fake Pi run as its own process, spoken to over its RPC stdin and stdout. */
class FakePiProcess {
  private readonly process: ReturnType<typeof Bun.spawn<"pipe", "pipe", "inherit">>;
  private readonly records: PiRecord[] = [];
  private readonly waiters: (() => void)[] = [];
  private requestCount = 0;

  constructor(command: string[], cwd: string) {
    this.process = Bun.spawn(command, { cwd, stdin: "pipe", stdout: "pipe", stderr: "inherit" });
    void this.readRecords();
  }

  /** The native fake with a throwaway agent dir, plus `argv`. */
  static async native(argv: string[] = []): Promise<{ fakePi: FakePiProcess; cwd: string; agentDir: string }> {
    const cwd = await mkdtemp(join(root, "cwd-"));
    const agentDir = await mkdtemp(join(root, "agent-"));
    const command = [...fakePiNativeCommand(), "--mode", "rpc", "--agent-dir", agentDir, ...argv];
    return { fakePi: new FakePiProcess(command, cwd), cwd, agentDir };
  }

  async request(record: PiRecord): Promise<PiRecord> {
    const id = `request-${++this.requestCount}`;
    this.process.stdin.write(`${JSON.stringify({ ...record, id })}\n`);
    return this.next((candidate) => candidate.type === "response" && candidate.id === id);
  }

  async state(): Promise<PiRecord> {
    return (await this.request({ type: "get_state" })).data as PiRecord;
  }

  /** Plays `message` as a turn; resolves the records it emitted once it settled. */
  async playTurn(message: string): Promise<PiRecord[]> {
    this.takeBuffered();
    await this.request({ type: "prompt", message });
    await this.next((record) => record.type === "agent_settled");
    return this.takeBuffered();
  }

  buffered(): PiRecord[] {
    return [...this.records];
  }

  takeBuffered(): PiRecord[] {
    return this.records.splice(0);
  }

  /** Closes stdin; resolves the exit code. */
  async stop(): Promise<number> {
    this.process.stdin.end();
    return this.process.exited;
  }

  /** The first record so far, or still to come, that `matches`; taken out of the buffer. */
  async next(matches: (record: PiRecord) => boolean): Promise<PiRecord> {
    while (true) {
      const index = this.records.findIndex(matches);
      if (index !== -1) return this.records.splice(index, 1)[0]!;
      await new Promise<void>((resolveWait) => this.waiters.push(resolveWait));
    }
  }

  private async readRecords(): Promise<void> {
    let buffered = "";
    for await (const chunk of this.process.stdout.pipeThrough(new TextDecoderStream())) {
      buffered += chunk;
      const lines = buffered.split("\n");
      buffered = lines.pop()!;
      this.records.push(...lines.filter((line) => line.trim() !== "").map((line) => JSON.parse(line) as PiRecord));
      this.waiters.splice(0).forEach((wake) => wake());
    }
  }
}

async function linesOf(sessionFile: string): Promise<PiRecord[]> {
  const content = await readFile(sessionFile, "utf8");
  return content.trimEnd().split("\n").map((line) => JSON.parse(line) as PiRecord);
}

async function entriesOf(sessionFile: string): Promise<Entry[]> {
  return (await linesOf(sessionFile)).slice(1) as Entry[];
}

function textOf(message: Message): string {
  if (typeof message.content === "string") return message.content;
  return message.content.map((part) => part.text ?? "").join("");
}

/** Each entry as its type, with the role of a message and the custom type of a custom one. */
function kindsOf(entries: Entry[]): string[] {
  return entries.map((entry) => {
    if (entry.type === "message") return `message:${(entry.message as Message).role}`;
    if (entry.type === "custom" || entry.type === "custom_message") return `${entry.type}:${entry.customType}`;
    return entry.type;
  });
}

function messagesOf(entries: Entry[], role: string): Message[] {
  return entries.flatMap((entry) => {
    const message = entry.message as Message | undefined;
    return entry.type === "message" && message?.role === role ? [message] : [];
  });
}

const isChained = (entries: Entry[]) =>
  entries.every((entry, index) => entry.parentId === (index === 0 ? null : entries[index - 1]!.id));

const FIRST_PROMPT = fakePiPrompt(
  reasoning("thinking it over"),
  toolCall({ name: "lookup", input: { query: "x" }, output: "found x" }),
  streamedText(["the answer"], { pauseMs: 0 }),
  foldContext({ summary: "folded the first turn", fromTurn: 1, toTurn: 1 }),
);

test("a first prompt creates the session file with Pi's header and one chained entry per message; get_state and get_entries answer from it", async () => {
  const { fakePi, cwd, agentDir } = await FakePiProcess.native();
  try {
    const stateBefore = await fakePi.state();
    const sessionFile = String(stateBefore.sessionFile);
    expect(sessionFile.startsWith(join(agentDir, "sessions", `--${cwd.slice(1).replace(/\//g, "-")}--`))).toBe(true);
    expect(existsSync(sessionFile)).toBe(false);

    await fakePi.playTurn(FIRST_PROMPT);

    const [header] = await linesOf(sessionFile);
    expect(header).toMatchObject({ type: "session", version: 3, id: stateBefore.sessionId, cwd });
    const entries = await entriesOf(sessionFile);
    expect(kindsOf(entries)).toEqual([
      "model_change",
      "thinking_level_change",
      "message:user",
      "message:assistant",
      "message:toolResult",
      "message:assistant",
      "custom_message:context-fold",
      "message:assistant",
    ]);
    expect(isChained(entries)).toBe(true);
    const [toolUse, answer] = messagesOf(entries, "assistant");
    expect(toolUse!.content).toMatchObject([{ type: "thinking" }, { type: "toolCall", name: "lookup" }]);
    expect(toolUse!.stopReason).toBe("toolUse");
    expect(answer).toMatchObject({ content: [{ type: "text", text: "the answer" }], stopReason: "stop" });
    expect(messagesOf(entries, "toolResult")[0]).toMatchObject({ toolName: "lookup", isError: false });

    expect(await fakePi.state()).toMatchObject({ sessionFile, isStreaming: false, messageCount: 6 });
    const allEntries = (await fakePi.request({ type: "get_entries" })).data;
    expect(allEntries).toEqual({ entries, leafId: entries.at(-1)!.id });
    const laterEntries = await fakePi.request({ type: "get_entries", since: entries[4]!.id });
    expect(laterEntries.data).toEqual({ entries: entries.slice(5), leafId: entries.at(-1)!.id });
  } finally {
    await fakePi.stop();
  }
});

/** The `usage` of each assistant message's `message_update`s, one list per message. */
function updateUsagesByMessage(records: PiRecord[]): PiRecord[][] {
  const usagesByMessage: PiRecord[][] = [];
  for (const record of records) {
    const isAssistantStart = record.type === "message_start" && (record.message as Message).role === "assistant";
    if (isAssistantStart) usagesByMessage.push([]);
    if (record.type === "message_update") usagesByMessage.at(-1)!.push(record.usage as PiRecord);
  }
  return usagesByMessage;
}

test("a message_update's usage is its message's as Pi 1.11 sends it: zero until reported, then the last reported until the message ends", async () => {
  const { fakePi } = await FakePiProcess.native();
  try {
    const prompt = fakePiPrompt(
      streamedUsage([1_100, 1_200], { pauseMs: 0 }),
      streamedText(["further ", "text"], { pauseMs: 0 }),
      toolCall({ name: "lookup", input: { query: "x" }, output: "found x" }),
      streamedText(["the answer"], { pauseMs: 0 }),
    );

    const [reporting, unreporting] = updateUsagesByMessage(await fakePi.playTurn(prompt));

    const reportingTotals = reporting!.map((usage) => usage.totalTokens);
    expect(reportingTotals.length).toBeGreaterThan(3);
    expect(reportingTotals).toEqual([0, 1_100, ...reportingTotals.slice(2).map(() => 1_200)]);
    const zeroUsage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 };
    expect(unreporting!.length).toBeGreaterThan(0);
    for (const usage of unreporting!) expect(usage).toEqual(zeroUsage);
  } finally {
    await fakePi.stop();
  }
});

test("a message_update has exactly the fields Pi 1.11's RPC wire writes: type, usage and a delta event without message or partial", async () => {
  const { fakePi } = await FakePiProcess.native();
  try {
    const prompt = fakePiPrompt(
      toolCall({ name: "lookup", input: { query: "x" }, output: "found x" }),
      streamedText(["the ", "answer"], { pauseMs: 0 }),
    );

    const records = await fakePi.playTurn(prompt);

    const updates = records.filter((record) => record.type === "message_update");
    const deltaEventOf = (type: string) =>
      updates.map((update) => update.assistantMessageEvent as PiRecord).find((event) => event.type === type);
    for (const update of updates) expect(Object.keys(update)).toEqual(["type", "usage", "assistantMessageEvent"]);
    expect(deltaEventOf("text_delta")).toEqual({ type: "text_delta", contentIndex: 0, delta: "the " });
    expect(deltaEventOf("toolcall_start")).toMatchObject({ type: "toolcall_start", contentIndex: 0, toolName: "lookup" });
    expect(Object.keys(deltaEventOf("toolcall_start")!)).toEqual(["type", "contentIndex", "id", "toolName"]);

    const isAssistant = (record: PiRecord) => (record.message as Message | undefined)?.role === "assistant";
    const starts = records.filter((record) => record.type === "message_start" && isAssistant(record));
    const ends = records.filter((record) => record.type === "message_end" && isAssistant(record));
    expect(starts.map((start) => (start.message as Message).timestamp)).toEqual(
      ends.map((end) => (end.message as Message).timestamp),
    );
  } finally {
    await fakePi.stop();
  }
});

test("a second process started with --session on the file holds its conversation and continues its chain", async () => {
  const first = await FakePiProcess.native();
  const sessionFile = String((await first.fakePi.state()).sessionFile);
  try {
    await first.fakePi.playTurn(FIRST_PROMPT);
  } finally {
    await first.fakePi.stop();
  }
  const entriesBefore = await entriesOf(sessionFile);

  const { fakePi } = await FakePiProcess.native(["--session", sessionFile]);
  try {
    const state = await fakePi.state();
    expect(state).toMatchObject({ sessionFile, sessionId: (await linesOf(sessionFile))[0]!.id });

    const records = await fakePi.playTurn(revealConversation());

    const answer = records.filter((record) => record.type === "message_end").at(-1)!.message as Message;
    expect(JSON.parse(textOf(answer))).toEqual([FIRST_PROMPT, "the answer"]);
    const entries = await entriesOf(sessionFile);
    expect(entries.slice(0, entriesBefore.length)).toEqual(entriesBefore);
    expect(isChained(entries)).toBe(true);
    expect(kindsOf(entries.slice(entriesBefore.length))).toEqual(["message:user", "message:assistant"]);
  } finally {
    await fakePi.stop();
  }
});

test("a steer and a follow-up are queued with queue_update and read as user messages", async () => {
  const { fakePi } = await FakePiProcess.native();
  try {
    const sessionFile = String((await fakePi.state()).sessionFile);
    await fakePi.request({ type: "prompt", message: revealSteer() });
    await fakePi.next((record) => record.type === "agent_start");

    const followUp = await fakePi.request({ type: "follow_up", message: "later" });
    const steer = await fakePi.request({ type: "steer", message: "now" });
    expect([followUp.data, steer.data]).toEqual([{ disposition: "queued" }, { disposition: "queued" }]);
    await fakePi.next((record) => record.type === "agent_settled");

    const queueUpdates = fakePi.takeBuffered().filter((record) => record.type === "queue_update");
    expect(queueUpdates[0]).toEqual({ type: "queue_update", steering: [], followUp: ["later"] });
    expect(queueUpdates[1]).toEqual({ type: "queue_update", steering: ["now"], followUp: ["later"] });
    expect(queueUpdates.at(-1)).toEqual({ type: "queue_update", steering: [], followUp: [] });
    const entries = await entriesOf(sessionFile);
    expect(messagesOf(entries, "user").map(textOf)).toEqual([revealSteer(), "now", "later"]);
    expect(messagesOf(entries, "assistant").map(textOf)).toEqual(["now", `${FAKE_PI_REPLY_PREFIX}later`]);
    expect(await fakePi.state()).toMatchObject({ pendingMessageCount: 0 });
  } finally {
    await fakePi.stop();
  }
});

test("abort answers once the run settled and ends it aborted; a failing turn ends with an error message", async () => {
  const { fakePi } = await FakePiProcess.native();
  try {
    const sessionFile = String((await fakePi.state()).sessionFile);
    await fakePi.request({ type: "prompt", message: fakePiPrompt(reply("working"), busyUntilAborted()) });
    await fakePi.next((record) => record.type === "message_update");

    await fakePi.request({ type: "abort" });

    expect(fakePi.buffered()).toContainEqual({ type: "agent_settled", aborted: true });
    expect(messagesOf(await entriesOf(sessionFile), "assistant").at(-1)).toMatchObject({ stopReason: "aborted" });

    await fakePi.playTurn(failingTurn("model exploded"));

    const failed = messagesOf(await entriesOf(sessionFile), "assistant").at(-1);
    expect(failed).toMatchObject({ stopReason: "error", errorMessage: "model exploded" });
  } finally {
    await fakePi.stop();
  }
});

const PROBE_EXTENSION = `
export default function probe(pi) {
  pi.on("message_end", (event) => {
    if (event.message.role === "user") pi.appendEntry("seen-user", {});
  });
  pi.registerCommand("probe-append", { handler: async (args) => pi.appendEntry("probe", { args }) });
  pi.registerCommand("probe-send", {
    handler: async (args) => {
      const { content, triggerTurn } = JSON.parse(args);
      pi.sendMessage({ customType: "probe", content, display: false }, { triggerTurn });
    },
  });
}
`;

test("an extension's commands reach the session idle and while a turn runs: appendEntry, sendMessage idle, with triggerTurn and steered", async () => {
  const extensionDirectory = await mkdtemp(join(root, "extension-"));
  const extensionPath = join(extensionDirectory, "probe.ts");
  await writeFile(extensionPath, PROBE_EXTENSION);
  const { fakePi } = await FakePiProcess.native(["--extension", extensionPath]);
  const send = (input: PiRecord) => fakePi.request({ type: "prompt", message: `/probe-send ${JSON.stringify(input)}` });
  try {
    const sessionFile = String((await fakePi.state()).sessionFile);
    await fakePi.playTurn("hello");
    expect(kindsOf((await entriesOf(sessionFile)).slice(2, 4))).toEqual(["custom:seen-user", "message:user"]);

    fakePi.takeBuffered();
    const appended = await fakePi.request({ type: "prompt", message: "/probe-append marker" });
    expect(appended.data).toEqual({ disposition: "handled" });
    const appendedEvent = await fakePi.next((record) => record.type === "entry_appended");
    expect((await entriesOf(sessionFile)).at(-1)).toEqual(appendedEvent.entry as Entry);
    expect(appendedEvent.entry).toMatchObject({ type: "custom", customType: "probe", data: { args: "marker" } });

    expect((await send({ content: "idle note" })).data).toEqual({ disposition: "handled" });
    expect((await entriesOf(sessionFile)).at(-1)).toMatchObject({ type: "custom_message", content: "idle note" });
    expect(fakePi.buffered().some((record) => record.type === "agent_start")).toBe(false);

    await send({ content: reply("triggered"), triggerTurn: true });
    await fakePi.next((record) => record.type === "agent_settled");
    const triggered = (await entriesOf(sessionFile)).slice(-2);
    expect(kindsOf(triggered)).toEqual(["custom_message:probe", "message:assistant"]);
    expect(textOf(triggered[1]!.message as Message)).toBe("triggered");

    await fakePi.request({ type: "prompt", message: revealSteer() });
    await fakePi.next((record) => record.type === "agent_start");
    expect((await send({ content: "steered note" })).data).toEqual({ disposition: "handled" });
    await fakePi.next((record) => record.type === "agent_settled");
    const steered = (await entriesOf(sessionFile)).slice(-2);
    expect(steered[0]).toMatchObject({ type: "custom_message", customType: "probe", content: "steered note" });
    expect(textOf(steered[1]!.message as Message)).toBe("steered note");
  } finally {
    await fakePi.stop();
  }
});

test("a command sent while agent_settled is held back runs after it, as Pi defers prompts then", async () => {
  const extensionPath = join(await mkdtemp(join(root, "extension-")), "probe.ts");
  await writeFile(extensionPath, PROBE_EXTENSION);
  const { fakePi, cwd } = await FakePiProcess.native(["--extension", extensionPath]);
  const release = join(cwd, "settled-release");
  try {
    await fakePi.request({ type: "prompt", message: busyUntilAborted({ settledHeldBy: release }) });
    const aborted = fakePi.request({ type: "abort" });
    await fakePi.next((record) => record.type === "agent_end");

    const appended = fakePi.request({ type: "prompt", message: "/probe-append late" });
    expect(await fakePi.state()).toMatchObject({ isStreaming: false });
    await writeFile(release, "");
    await Promise.all([appended, aborted]);

    const order = fakePi.buffered().flatMap(({ type }) => (type === "agent_settled" || type === "entry_appended" ? [type] : []));
    expect(order.slice(-2)).toEqual(["agent_settled", "entry_appended"]);
  } finally {
    await fakePi.stop();
  }
});

const TREE_EXTENSION = `
export default function tree(pi) {
  pi.registerCommand("tree-note", { handler: async (args) => pi.sendMessage({ customType: "note", content: args }) });
  pi.registerCommand("tree-move", {
    handler: async (targetId, ctx) => {
      await ctx.navigateTree(targetId);
      pi.appendEntry("tree-moved", { leaf: ctx.sessionManager.getLeafId() });
    },
  });
}
`;

/** The native fake with the tree extension loaded, and its session file. */
async function nativeWithTreeExtension(): Promise<{ fakePi: FakePiProcess; sessionFile: string }> {
  const extensionDirectory = await mkdtemp(join(root, "extension-"));
  const extensionPath = join(extensionDirectory, "tree.ts");
  await writeFile(extensionPath, TREE_EXTENSION);
  const { fakePi } = await FakePiProcess.native(["--extension", extensionPath]);
  return { fakePi, sessionFile: String((await fakePi.state()).sessionFile) };
}

/** Runs `/tree-move <targetId>`, which must be handled; answers the record its handler appended. */
async function moveLeaf(fakePi: FakePiProcess, targetId: string): Promise<Entry> {
  const answer = await fakePi.request({ type: "prompt", message: `/tree-move ${targetId}` });
  expect(answer.data).toEqual({ disposition: "handled" });
  return (await fakePi.next((record) => record.type === "entry_appended")).entry as Entry;
}

function assistantEntriesOf(entries: Entry[]): Entry[] {
  return entries.filter((entry) => entry.type === "message" && (entry.message as Message).role === "assistant");
}

test("navigateTree leaves the leaf where Pi does by entry type; the next entry chains to it and the conversation, also of a fresh process, follows the moved branch", async () => {
  const { fakePi, sessionFile } = await nativeWithTreeExtension();
  const firstTurnTexts = ["first", `${FAKE_PI_REPLY_PREFIX}first`];
  const answerText = (turn: PiRecord[]) => textOf(turn.findLast((record) => record.type === "message_end")!.message as Message);
  let entriesBeforeMoves: Entry[] = [];
  let revealedAfterMoves = "";
  try {
    await fakePi.playTurn("first");
    await fakePi.request({ type: "prompt", message: "/tree-note a note" });
    await fakePi.playTurn("second");
    entriesBeforeMoves = await entriesOf(sessionFile);
    const [, , , firstAnswer, note, secondUser] = entriesBeforeMoves;
    expect(kindsOf(entriesBeforeMoves).slice(2)).toEqual([
      "message:user",
      "message:assistant",
      "custom_message:note",
      "message:user",
      "message:assistant",
    ]);

    const moves = [
      { kind: "user message", target: secondUser!, leaf: note! },
      { kind: "custom_message", target: note!, leaf: firstAnswer! },
      { kind: "assistant message", target: firstAnswer!, leaf: firstAnswer! },
    ];
    const records: Entry[] = [];
    for (const { kind, target, leaf } of moves) {
      const record = await moveLeaf(fakePi, target.id);
      expect({ kind, ...record }).toMatchObject({ kind, parentId: leaf.id, data: { leaf: leaf.id } });
      records.push(record);
    }
    const customRecord = records[0]!;
    expect(await moveLeaf(fakePi, customRecord.id)).toMatchObject({ parentId: customRecord.id });
    await moveLeaf(fakePi, firstAnswer!.id);

    revealedAfterMoves = answerText(await fakePi.playTurn(revealConversation()));
    expect(JSON.parse(revealedAfterMoves)).toEqual(firstTurnTexts);
  } finally {
    await fakePi.stop();
  }
  expect((await entriesOf(sessionFile)).slice(0, entriesBeforeMoves.length)).toEqual(entriesBeforeMoves);

  const fresh = await FakePiProcess.native(["--session", sessionFile]);
  try {
    const revealedAfterLoad = answerText(await fresh.fakePi.playTurn(revealConversation()));
    expect(JSON.parse(revealedAfterLoad)).toEqual([...firstTurnTexts, revealConversation(), revealedAfterMoves]);
  } finally {
    await fresh.fakePi.stop();
  }
});

test("navigateTree throws while a run goes on and for an unknown entry: the command yields extension_error, its prompt is handled", async () => {
  const { fakePi, sessionFile } = await nativeWithTreeExtension();
  try {
    await fakePi.playTurn("first");
    const firstAnswer = assistantEntriesOf(await entriesOf(sessionFile))[0]!;
    const errorOfMove = async (targetId: string) => {
      const answer = await fakePi.request({ type: "prompt", message: `/tree-move ${targetId}` });
      expect(answer.data).toEqual({ disposition: "handled" });
      return fakePi.next((record) => record.type === "extension_error");
    };

    await fakePi.request({ type: "prompt", message: busyUntilAborted() });
    await fakePi.next((record) => record.type === "agent_start");
    expect(await errorOfMove(firstAnswer.id)).toEqual({
      type: "extension_error",
      extensionPath: "command:tree-move",
      event: "command",
      error: "Wait for the current response to finish before navigating the session tree.",
    });
    await fakePi.request({ type: "abort" });

    expect(await errorOfMove("unknown")).toMatchObject({ error: "Entry unknown not found" });
    expect(kindsOf(await entriesOf(sessionFile))).not.toContain("custom:tree-moved");
  } finally {
    await fakePi.stop();
  }
});

test("an assistant message's usage grows with the conversation it answers; after the leaf moved back the session stats report the first turn's again", async () => {
  const { fakePi, sessionFile } = await nativeWithTreeExtension();
  const statsTokens = async () => {
    const stats = (await fakePi.request({ type: "get_session_stats" })).data as { contextUsage: { tokens: number } };
    return stats.contextUsage.tokens;
  };
  try {
    await fakePi.playTurn("first");
    const firstTurnTokens = await statsTokens();
    await fakePi.playTurn("second");
    const secondTurnTokens = await statsTokens();

    const [firstAnswer, secondAnswer] = assistantEntriesOf(await entriesOf(sessionFile));
    const totalTokensOf = (entry: Entry) => ((entry.message as Message).usage as { totalTokens: number }).totalTokens;
    expect(totalTokensOf(firstAnswer!)).toBe(FAKE_PI_MESSAGE_USAGE.totalTokens);
    expect([firstTurnTokens, secondTurnTokens]).toEqual([totalTokensOf(firstAnswer!), totalTokensOf(secondAnswer!)]);
    expect(secondTurnTokens).toBeGreaterThan(firstTurnTokens);

    await moveLeaf(fakePi, firstAnswer!.id);

    expect(await statsTokens()).toBe(firstTurnTokens);
  } finally {
    await fakePi.stop();
  }
});

const TOOLS_EXTENSION = `
export default function tools(pi) {
  pi.registerCommand("tools-set", { handler: async (args) => pi.setActiveTools(args.split(",")) });
  pi.registerCommand("tools-move", { handler: async (targetId, ctx) => ctx.navigateTree(targetId) });
}
`;

test("a run records how the tools changed; navigateTree and a launch without tool flags restore the branch's record, one with --no-builtin-tools keeps its own", async () => {
  const extensionDirectory = await mkdtemp(join(root, "extension-"));
  const extensionPath = join(extensionDirectory, "tools.ts");
  await writeFile(extensionPath, TOOLS_EXTENSION);
  const launchOf = (...toolFlags: string[]) => FakePiProcess.native(["--extension", extensionPath, ...toolFlags]);
  const activeToolsOf = async (fakePi: FakePiProcess) => {
    const turn = await fakePi.playTurn(revealActiveTools());
    return JSON.parse(textOf(turn.findLast((record) => record.type === "message_end")!.message as Message)) as string[];
  };
  const toolChangesOf = (entry: Entry) => {
    const { toolsAdded = [], toolsRemoved = [] } = entry.message as { toolsAdded?: PiRecord[]; toolsRemoved?: PiRecord[] };
    return { added: toolsAdded.map((tool) => tool.name), removed: toolsRemoved.map((tool) => tool.name) };
  };

  const { fakePi } = await launchOf("--no-builtin-tools", "--tools", "+read,+bash");
  const sessionFile = String((await fakePi.state()).sessionFile);
  try {
    expect(await activeToolsOf(fakePi)).toEqual(["read", "bash"]);
    await fakePi.request({ type: "prompt", message: "/tools-set read,unknown" });
    await fakePi.playTurn("second");
    const entries = await entriesOf(sessionFile);
    expect(kindsOf(entries).slice(2)).toEqual([
      "message:system",
      "message:user",
      "message:assistant",
      "message:system",
      "message:user",
      "message:assistant",
    ]);
    const [firstDeclaration, , firstAnswer, secondDeclaration] = entries.slice(2);
    expect([toolChangesOf(firstDeclaration!), toolChangesOf(secondDeclaration!)]).toEqual([
      { added: ["read", "bash"], removed: [] },
      { added: [], removed: ["bash"] },
    ]);

    await fakePi.request({ type: "prompt", message: `/tools-move ${firstAnswer!.id}` });
    expect(await activeToolsOf(fakePi)).toEqual(["read", "bash"]);
  } finally {
    await fakePi.stop();
  }

  for (const { toolFlags, activeTools } of [
    { toolFlags: ["--tools", "+ls"], activeTools: ["read", "bash", "ls"] },
    { toolFlags: ["--no-builtin-tools", "--tools", "+read"], activeTools: ["read"] },
  ]) {
    const fresh = await launchOf("--session", sessionFile, ...toolFlags);
    try {
      expect({ toolFlags, activeTools: await activeToolsOf(fresh.fakePi) }).toEqual({ toolFlags, activeTools });
    } finally {
      await fresh.fakePi.stop();
    }
  }
});

const GATE_EXTENSION = `
export default function gate(pi) {
  pi.on("tool_call", async (event) => {
    pi.appendEntry("seen-tool-call", event);
    if (event.input.path === "blocked.txt") return { block: true, reason: "blocked by the gate" };
  });
}
`;
const CODEMODE_LAUNCH = ["--extension", "builtin:codemode", "--no-builtin-tools", "--tools", "+read,+write,+codemode"];

/** A native fake whose gate extension records every `tool_call` event it gets and blocks writes to `blocked.txt`. */
async function nativeWithGate(argv: string[]): Promise<{ fakePi: FakePiProcess; cwd: string; sessionFile: string }> {
  const extensionDirectory = await mkdtemp(join(root, "extension-"));
  const extensionPath = join(extensionDirectory, "gate.ts");
  await writeFile(extensionPath, GATE_EXTENSION);
  const { fakePi, cwd } = await FakePiProcess.native(["--extension", extensionPath, ...argv]);
  return { fakePi, cwd, sessionFile: String((await fakePi.state()).sessionFile) };
}

/** Usage with `tokens` input and output tokens costing `costUsd`. */
function usageOf(tokens: number, costUsd: number): FakePiUsage {
  const cost = { input: costUsd, output: 0, cacheRead: 0, cacheWrite: 0, total: costUsd };
  return { input: tokens, output: tokens, cacheRead: 0, cacheWrite: 0, totalTokens: 2 * tokens, cost };
}

const LOOKUP_CALL: CodemodeNestedCall = { kind: "tool", name: "lookup", input: { query: "x" }, output: "found x" };

function codemodeCallerIdOf(records: PiRecord[]): string {
  const start = records.find((record) => record.type === "tool_execution_start" && record.toolName === "codemode");
  return String(start!.toolCallId);
}

/** The `tool_call` events the gate extension recorded. */
function gatedEventsOf(records: PiRecord[]): PiRecord[] {
  const appended = records.filter((record) => record.type === "entry_appended").map((record) => record.entry as Entry);
  return appended.filter((entry) => entry.customType === "seen-tool-call").map((entry) => entry.data as PiRecord);
}

/** The `tool_execution_*` events of calls made by `callerId`, as `[type, toolCallId]`. */
function nestedExecutionsOf(records: PiRecord[], callerId: string): [unknown, unknown][] {
  const nested = records.filter((record) => record.parentToolCallId === callerId);
  return nested.map((record) => [record.type, record.toolCallId]);
}

function codemodeResultOf(entries: Entry[]): Message {
  const [result] = messagesOf(entries, "toolResult").filter((message) => message.toolName === "codemode");
  return result!;
}

test("a codemode script's nested calls carry <callerId>/<n> and parentToolCallId in their execution events and in the tool_call events the handlers get", async () => {
  const { fakePi, cwd } = await nativeWithGate(CODEMODE_LAUNCH);
  try {
    await writeFile(join(cwd, "notes.txt"), "some notes");

    const readNotes: CodemodeNestedCall = { kind: "readFile", path: "notes.txt" };

    const records = await fakePi.playTurn(codemodeToolCall({ calls: [readNotes, LOOKUP_CALL] }));

    const callerId = codemodeCallerIdOf(records);
    const [firstId, secondId] = [`${callerId}/1`, `${callerId}/2`];
    expect(nestedExecutionsOf(records, callerId)).toEqual([
      ["tool_execution_start", firstId],
      ["tool_execution_end", firstId],
      ["tool_execution_start", secondId],
      ["tool_execution_end", secondId],
    ]);
    expect(gatedEventsOf(records)).toEqual([
      { toolCallId: callerId, toolName: "codemode", input: { code: expect.any(String) } },
      { toolCallId: firstId, toolName: "read", input: { path: "notes.txt" }, parentToolCallId: callerId },
      { toolCallId: secondId, toolName: "lookup", input: { query: "x" }, parentToolCallId: callerId },
    ]);
  } finally {
    await fakePi.stop();
  }
});

test("the stored codemode result carries nestedCalls and the usage summed over the calls and the script; no entry holds a nested call", async () => {
  const { fakePi, sessionFile } = await nativeWithGate(CODEMODE_LAUNCH);
  const script = codemodeToolCall({
    calls: [
      { ...LOOKUP_CALL, usage: usageOf(10, 0.25) },
      { kind: "tool", name: "lookup", input: { query: "y" }, output: "found y", usage: usageOf(20, 0.125) },
    ],
    usage: usageOf(100, 0.5),
  });
  try {
    const records = await fakePi.playTurn(script);

    const callerId = codemodeCallerIdOf(records);
    const entries = await entriesOf(sessionFile);
    const stored = codemodeResultOf(entries);
    expect(textOf(stored).startsWith("Script completed")).toBe(true);
    expect(stored).toMatchObject({
      isError: false,
      nestedCalls: {
        calls: [
          { id: `${callerId}/1`, name: "lookup", status: "ok", arguments: { query: "x" } },
          { id: `${callerId}/2`, name: "lookup", status: "ok", arguments: { query: "y" } },
        ],
        complete: true,
      },
    });
    expect(stored.usage).toEqual(usageOf(130, 0.875));
    expect(messagesOf(entries, "toolResult").map((message) => message.toolCallId)).toEqual([callerId]);
    const resultRecords = records.filter((record) => (record.message as Message | undefined)?.role === "toolResult");
    expect(resultRecords.map((record) => record.type)).toEqual(["message_start", "message_end"]);
    expect(resultRecords[0]!.message).toEqual(resultRecords[1]!.message);
  } finally {
    await fakePi.stop();
  }
});

test("a blocked nested write leaves no file and fails the script, the write before it stays done; a script that catches it goes on", async () => {
  const calls: CodemodeNestedCall[] = [
    { kind: "writeFile", path: "kept.txt", content: "kept" },
    { kind: "writeFile", path: "blocked.txt", content: "blocked" },
    { kind: "writeFile", path: "after.txt", content: "after" },
  ];
  const cases = [
    {
      continuesAfterFailure: false,
      resultText: "Script failed: blocked by the gate",
      statuses: ["ok", "error"],
      files: ["kept.txt"],
    },
    {
      continuesAfterFailure: true,
      resultText: "Script completed",
      statuses: ["ok", "error", "ok"],
      files: ["after.txt", "kept.txt"],
    },
  ];
  for (const { continuesAfterFailure, resultText, statuses, files } of cases) {
    const { fakePi, cwd, sessionFile } = await nativeWithGate(CODEMODE_LAUNCH);
    try {
      await fakePi.playTurn(codemodeToolCall({ calls, continuesAfterFailure }));

      const stored = codemodeResultOf(await entriesOf(sessionFile));
      const nestedCalls = (stored.nestedCalls as { calls: { status: string; error?: string }[] }).calls;
      expect({ continuesAfterFailure, text: textOf(stored), isError: stored.isError }).toEqual({
        continuesAfterFailure,
        text: resultText,
        isError: !continuesAfterFailure,
      });
      expect(nestedCalls.map((call) => call.status)).toEqual(statuses);
      expect(nestedCalls[1]!.error).toBe("blocked by the gate");
      expect((await readdir(cwd)).sort()).toEqual(files);
    } finally {
      await fakePi.stop();
    }
  }
});

test("a tool the script cannot reach fails it without any nested event: a built-in outside the selection, an MCP server mcp.json lacks", async () => {
  const cases: { unreachable: CodemodeNestedCall; toolName: string }[] = [
    { unreachable: { kind: "tool", name: "bash", input: { command: "ls" }, output: "" }, toolName: "bash" },
    {
      unreachable: { kind: "callServerTool", server: "absent", tool: "probe", input: {} },
      toolName: "mcp__absent__probe",
    },
  ];
  for (const { unreachable, toolName } of cases) {
    const { fakePi, sessionFile } = await nativeWithGate(CODEMODE_LAUNCH);
    try {
      const records = await fakePi.playTurn(codemodeToolCall({ calls: [LOOKUP_CALL, unreachable, LOOKUP_CALL] }));

      const callerId = codemodeCallerIdOf(records);
      const firstId = `${callerId}/1`;
      expect(nestedExecutionsOf(records, callerId)).toEqual([
        ["tool_execution_start", firstId],
        ["tool_execution_end", firstId],
      ]);
      expect(gatedEventsOf(records).map((event) => event.toolCallId)).toEqual([callerId, firstId]);
      const stored = codemodeResultOf(await entriesOf(sessionFile));
      expect(textOf(stored)).toBe(`Script failed: TypeError: tools.${toolName} does not exist`);
      expect((stored.nestedCalls as { calls: { id: string }[] }).calls.map((call) => call.id)).toEqual([firstId]);
    } finally {
      await fakePi.stop();
    }
  }
});

test("without builtin:codemode in argv the codemode call ends as a tool the turn lacks and nothing nested runs", async () => {
  const launch = ["--no-builtin-tools", "--tools", "+read,+codemode"];
  const { fakePi, sessionFile } = await nativeWithGate(launch);
  try {
    const definitionTurn = await fakePi.playTurn(loadedDefinition());
    const definition = definitionTurn.findLast((record) => record.type === "message_end")!.message as Message;
    expect(JSON.parse(textOf(definition)).tools).toEqual(["read"]);

    const records = await fakePi.playTurn(codemodeToolCall({ calls: [LOOKUP_CALL] }));

    const callerId = codemodeCallerIdOf(records);
    expect(nestedExecutionsOf(records, callerId)).toEqual([]);
    expect(gatedEventsOf(records)).toEqual([]);
    const stored = codemodeResultOf(await entriesOf(sessionFile));
    expect({ text: textOf(stored), isError: stored.isError }).toEqual({ text: "Tool codemode not found", isError: true });
    expect(stored.nestedCalls).toBeUndefined();
  } finally {
    await fakePi.stop();
  }
});

test("loadedDefinition lists codemode among the tools when builtin:codemode is loaded", async () => {
  const { fakePi } = await FakePiProcess.native(CODEMODE_LAUNCH);
  try {
    const turn = await fakePi.playTurn(loadedDefinition());

    const definition = turn.findLast((record) => record.type === "message_end")!.message as Message;
    expect(JSON.parse(textOf(definition)).tools).toEqual(["read", "write", "codemode"]);
  } finally {
    await fakePi.stop();
  }
});
