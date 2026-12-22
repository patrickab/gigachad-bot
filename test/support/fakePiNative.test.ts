// The fake Pi's native mode, driven over its RPC stdin and stdout as the Pi engine drives it: the session file it
// writes (Pi's header, one entry per message, chained by parentId), the conversation a second process loads from it,
// its queues, abort and failure, and its extension host. One check that without the mode no session file appears.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  busyUntilAborted,
  FAKE_PI_REPLY_PREFIX,
  failingTurn,
  fakePiNativeCommand,
  fakePiPrompt,
  foldContext,
  reasoning,
  reply,
  revealConversation,
  revealSteer,
  streamedText,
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

test("an assistant message streams its growing message in every message_update, and message_start, the last update and message_end carry one timestamp", async () => {
  const { fakePi } = await FakePiProcess.native();
  try {
    const prompt = fakePiPrompt(
      reasoning("thinking it over"),
      toolCall({ name: "lookup", input: { query: "x" }, output: "found x" }),
      streamedText(["the ", "answer"], { pauseMs: 0 }),
    );

    const records = await fakePi.playTurn(prompt);

    const isAssistant = (record: PiRecord) => (record.message as Message | undefined)?.role === "assistant";
    const starts = records.filter((record) => record.type === "message_start" && isAssistant(record));
    const ends = records.filter((record) => record.type === "message_end" && isAssistant(record));
    expect(starts).toHaveLength(2);
    expect(ends).toHaveLength(2);
    for (const [index, start] of starts.entries()) {
      const end = ends[index]!.message as Message;
      const startIndex = records.indexOf(start);
      const endIndex = records.indexOf(ends[index]!);
      const updates = records.slice(startIndex, endIndex).filter((record) => record.type === "message_update");
      const partials = updates.map((update) => update.message as Message);
      const contentLengths = partials.map((partial) => (partial.content as unknown[]).length);

      expect(updates.length).toBeGreaterThan(0);
      expect(contentLengths).toEqual([...contentLengths].sort((a, b) => a - b));
      expect(partials.at(-1)!.content).toEqual(end.content);
      expect(typeof end.timestamp).toBe("number");
      expect((start.message as Message).timestamp).toBe(end.timestamp);
      expect(partials.at(-1)!.timestamp).toBe(end.timestamp);
    }
    const answerTexts = records
      .filter((record) => record.type === "message_update" && (record.assistantMessageEvent as PiRecord).type === "text_delta")
      .map((update) => textOf(update.message as Message));
    expect(answerTexts).toEqual(["the ", "the answer"]);
  } finally {
    await fakePi.stop();
  }
});

test("a second process started with --session on the file holds its conversation and continues its chain", async () => {
  const first = await FakePiProcess.native();
  const sessionFile = String((await first.fakePi.state()).sessionFile);
  await first.fakePi.playTurn(FIRST_PROMPT);
  await first.fakePi.stop();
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

test("without native mode the fake creates no session file and answers get_entries empty", async () => {
  const cwd = await mkdtemp(join(root, "fork-cwd-"));
  const fakePiPath = join(import.meta.dir, "fakePi.ts");
  const fakePi = new FakePiProcess([process.execPath, fakePiPath, "--mode", "rpc"], cwd);
  try {
    await fakePi.playTurn("no file");

    expect((await fakePi.request({ type: "get_entries" })).data).toEqual({ entries: [], leafId: null });
    expect(await readdir(cwd)).toEqual([]);
  } finally {
    await fakePi.stop();
  }
});
