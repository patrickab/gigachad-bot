// `search` on the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: a word of a turn's user
// or assistant text finds its session with a snippet and a transcript item id, an abandoned branch never matches,
// the workspace filter, the wanted sessions and the limit hold, and a session file a terminal Pi wrote is found. The search group's handler
// on a faked listing: a file larger than the window the search reads at once matches in order, also a text at a
// window's edge or in other letter case beyond Latin-1; a running session is read live; a file removed after the
// listing or during the search is skipped while other read errors reject.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, HarnessId, Json, ModelId, SearchMatch, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import type { CatalogueEntry } from "../../src/pi/catalogue";
import searchGroup, { SCAN_WINDOW_BYTES, type SearchInput } from "../../src/pi/service/search";
import type { GroupContext } from "../../src/pi/service/sessionMethods";
import type { Sessions } from "../../src/pi/service/sessions";
import { FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, streamedText } from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TEST_TIMEOUT_MS = 30_000;

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-search-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  await mkdir(join(agentDir, "sessions"), { recursive: true });
  await startQuietService({ agentDir, stateDir });
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

function uniqueWord(): string {
  return `word${crypto.randomUUID().replaceAll("-", "").slice(0, 12)}`;
}

async function newWorkspace(): Promise<string> {
  const workspace = join(root, `workspace-${crypto.randomUUID()}`);
  await mkdir(workspace);
  return workspace;
}

/** A session of the engine in `workspace` that ran one turn of `prompt`. */
async function sessionWithTurn(workspace: string, prompt: string): Promise<SessionId> {
  const { id } = await engine.createSession({ agent: EMPTY_AGENT, harness: PI_BARE, model: MODEL, workspace });
  const turn = await engine.send(id, { message: [{ type: "text", text: prompt }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  return id;
}

/** The type of the transcript item `match` names, failing when the session's transcript has no such item. */
async function itemTypeOf(match: SearchMatch): Promise<string> {
  const { items } = await engine.transcript(match.session);
  const item = items.find((candidate) => candidate.id === match.item);
  expect(item).toBeDefined();
  return item!.type;
}

type Fields = { [key: string]: Json };

/** Writes a session file as a terminal Pi does, without the engine: one entry per line, each chained to the leaf. */
class TerminalSessionFile {
  readonly id = crypto.randomUUID() as SessionId;
  private readonly lines: Fields[];
  private leafId: string | null = null;
  private entryCount = 0;

  constructor(workspace: string, private readonly writtenAt = new Date()) {
    this.lines = [{ type: "session", version: 3, id: this.id, timestamp: writtenAt.toISOString(), cwd: workspace }];
  }

  user(text: string): string {
    return this.message({ role: "user", content: [{ type: "text", text }] });
  }

  assistant(text: string): string {
    const usage = { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: { total: 0 } };
    const fields = { content: [{ type: "text", text }], stopReason: "stop", usage, provider: "fake", model: "echo" };
    return this.message({ role: "assistant", ...fields });
  }

  /** Moves the leaf: the next entry continues from `entryId`, leaving the entries after it on an abandoned branch. */
  branchFrom(entryId: string): void {
    this.leafId = entryId;
  }

  /** Writes the file below the engine's agent dir; answers its path. */
  async write(): Promise<string> {
    const folder = join(agentDir, "sessions", "--terminal--");
    await mkdir(folder, { recursive: true });
    const file = join(folder, `${this.id}.jsonl`);
    await writeFile(file, this.content());
    return file;
  }

  content(): string {
    return this.lines.map((line) => `${JSON.stringify(line)}\n`).join("");
  }

  private message(message: Fields): string {
    const id = (++this.entryCount).toString(16).padStart(8, "0");
    const timestamp = this.writtenAt.getTime();
    const entry = { message: { ...message, timestamp } };
    this.lines.push({ type: "message", id, parentId: this.leafId, timestamp: new Date(timestamp).toISOString(), ...entry });
    this.leafId = id;
    return id;
  }
}

test(
  "a word of a turn's user or assistant text finds its session with a snippet and an item of its transcript",
  async () => {
    const workspace = await newWorkspace();
    const userWord = uniqueWord();
    const [assistantWordStart, assistantWordEnd] = [uniqueWord(), uniqueWord()];
    const prompt = fakePiPrompt(`Remember ${userWord} please.`, streamedText([assistantWordStart, assistantWordEnd], { pauseMs: 0 }));
    const session = await sessionWithTurn(workspace, prompt);

    const [userMatch, ...otherUserMatches] = await engine.search(userWord.toUpperCase());
    expect(otherUserMatches).toEqual([]);
    expect(userMatch).toMatchObject({ session, snippet: expect.stringContaining(userWord) });
    expect(await itemTypeOf(userMatch!)).toBe("user");

    const assistantWord = `${assistantWordStart}${assistantWordEnd}`;
    const [assistantMatch, ...otherAssistantMatches] = await engine.search(assistantWord, { workspace });
    expect(otherAssistantMatches).toEqual([]);
    expect(assistantMatch).toMatchObject({ session, snippet: expect.stringContaining(assistantWord) });
    expect(await itemTypeOf(assistantMatch!)).toBe("assistant");
  },
  TEST_TIMEOUT_MS,
);

test("a session file a terminal Pi wrote is found, a word only its abandoned branch holds is not", async () => {
  const workspace = await newWorkspace();
  const [keptWord, abandonedWord] = [uniqueWord(), uniqueWord()];
  const file = new TerminalSessionFile(workspace);
  file.user("first question");
  const firstReply = file.assistant("first answer");
  file.user(`abandoned ${abandonedWord}`);
  file.assistant(`also abandoned ${abandonedWord}`);
  file.branchFrom(firstReply);
  file.user("second question");
  file.assistant(`kept ${keptWord}`);
  await file.write();

  const matches = await engine.search(keptWord, { workspace });
  expect(matches).toEqual([{ session: file.id, snippet: `kept ${keptWord}`, item: expect.any(String) }]);
  expect(await itemTypeOf(matches[0]!)).toBe("assistant");
  expect(await engine.search(abandonedWord)).toEqual([]);
});

test(
  "the workspace filter and the limit hold",
  async () => {
    const [workspace, otherWorkspace] = await Promise.all([newWorkspace(), newWorkspace()]);
    const word = uniqueWord();
    const sessionsInWorkspace = [
      await sessionWithTurn(workspace, `first ${word}`),
      await sessionWithTurn(workspace, `second ${word}`),
    ];
    const sessionElsewhere = await sessionWithTurn(otherWorkspace, `elsewhere ${word}`);

    const inWorkspace = await engine.search(word, { workspace });
    expect(inWorkspace.map((match) => match.session).sort()).toEqual([...sessionsInWorkspace].sort());
    expect((await engine.search(word)).map((match) => match.session)).toContain(sessionElsewhere);

    const limited = await engine.search(word, { limit: 1 });
    expect(limited).toHaveLength(1);
  },
  TEST_TIMEOUT_MS,
);

test("a wanted session older than 50 other matching ones is found when the search names it", async () => {
  const workspace = await newWorkspace();
  const word = uniqueWord();
  const wanted = new TerminalSessionFile(workspace, new Date("2020-01-01T00:00:00.000Z"));
  const others = Array.from({ length: 50 }, () => new TerminalSessionFile(workspace));
  for (const file of [wanted, ...others]) {
    file.user(word);
    await file.write();
  }

  const sessionsFound = async (sessions?: SessionId[]) =>
    (await engine.search(word, { sessions })).map((match) => match.session);
  expect(await sessionsFound([wanted.id])).toEqual([wanted.id]);
  expect(await sessionsFound([])).toEqual([]);
  expect(await sessionsFound()).toHaveLength(50);
});

/** A catalogue entry for a session file at `file`, as the listing returns it. */
function listedSession(file: string, updatedAt: string): CatalogueEntry {
  const id = crypto.randomUUID() as SessionId;
  const times = { createdAt: updatedAt, updatedAt };
  return { id, file, workspace: root, isReadOnly: false, ...times, title: "", model: null, thinking: null, lastTurn: null };
}

/** A session running a turn: its file, and what reading its live conversation answers. */
type RunningSession = { file: string; readLiveText: () => Promise<string> };

/**
 * Runs the search group's handler on a session listing that names `files`, oldest first, whichever of them exist on
 * disk; the session of `running`, when given, is the newest.
 */
async function searchListing(files: string[], word: string, running?: RunningSession): Promise<SearchMatch[]> {
  const listed = files.map((file, index) => listedSession(file, new Date(Date.UTC(2030, 0, 1, 0, index)).toISOString()));
  const runningEntry = running && listedSession(running.file, "2031-01-01T00:00:00.000Z");
  if (runningEntry !== undefined) listed.push(runningEntry);
  const sessions = {
    sessionsOnDisk: async () => listed,
    runningTurnOf: (id: SessionId) => (id === runningEntry?.id ? { key: "running" } : undefined),
    conversationOf: async (id: SessionId) => {
      if (id !== runningEntry?.id) throw new Error("Only a running session's conversation is asked for");
      return { items: [{ id: `item-${id}`, type: "assistant", text: await running!.readLiveText() }] };
    },
  } as unknown as Sessions;
  let handler: ((input: SearchInput) => Promise<SearchMatch[]>) | undefined;
  const service = { registerMethod: (_name: string, registered: typeof handler) => (handler = registered) };
  await searchGroup.register({ service, sessions } as unknown as GroupContext);
  return handler!({ query: word });
}

/** Writes a session file with `text` in its only reply; answers its path. */
async function sessionFileWith(text: string): Promise<string> {
  const file = new TerminalSessionFile(root);
  file.user("question");
  file.assistant(text);
  return file.write();
}

test("files larger than a window match in listing order, newest first", async () => {
  const word = uniqueWord();
  const padding = "x".repeat(3 * SCAN_WINDOW_BYTES);
  const oldestFile = await sessionFileWith(`oldest ${word}`);
  const largeFile = await sessionFileWith(`${padding} large ${word}`);
  const largeFileWithoutMatch = await sessionFileWith(padding);
  const newestFile = await sessionFileWith(`newest ${word}`);

  const matches = await searchListing([oldestFile, largeFile, largeFileWithoutMatch, newestFile], word);
  expect(matches.map((match) => match.snippet)).toEqual([
    `newest ${word}`,
    expect.stringMatching(new RegExp(`^…x+ large ${word}$`)),
    `oldest ${word}`,
  ]);
});

const TEXTS_AT_WINDOW_EDGE = [
  { name: "ASCII in other letter case", query: "window edge", text: "Window EDGE" },
  { name: "beyond Latin-1 in other letter case", query: "страница 𐐨", text: "СТРАНИЦА 𐐀" },
  { name: "longer in UTF-8 than the query", query: "kkkkkkkk", text: "\u212a".repeat(8) },
  { name: "escaped in JSON", query: 'a "quoted"\n\\line', text: 'A "QUOTED"\n\\LINE' },
];

test.each(TEXTS_AT_WINDOW_EDGE)(
  "a text at the edge of a window is found: $name",
  async ({ query, text }) => {
    const textBytes = Buffer.byteLength(JSON.stringify(text)) - 2;
    const paddingMark = "padding starts here";
    const unpadded = new TerminalSessionFile(root);
    unpadded.user(paddingMark);
    const paddingStart = unpadded.content().indexOf(paddingMark);

    for (let bytesBeforeEdge = 0; bytesBeforeEdge <= textBytes; bytesBeforeEdge++) {
      const file = new TerminalSessionFile(root);
      const paddingLength = SCAN_WINDOW_BYTES - paddingStart - bytesBeforeEdge;
      file.user(`${"x".repeat(paddingLength)}${text}${"y".repeat(SCAN_WINDOW_BYTES)}`);
      const textStart = Buffer.from(file.content()).indexOf(JSON.stringify(text).slice(1, -1));
      expect(textStart).toBe(SCAN_WINDOW_BYTES - bytesBeforeEdge);
      expect(await searchListing([await file.write()], query)).toHaveLength(1);
    }
  },
  TEST_TIMEOUT_MS,
);

test("a session file removed during the search is no match, a running session is read live", async () => {
  const word = uniqueWord();
  const [keptFile, removedFile] = [await sessionFileWith(`kept ${word}`), await sessionFileWith(`removed ${word}`)];
  const running = {
    file: await sessionFileWith("not written yet"),
    readLiveText: async () => {
      await rm(removedFile);
      return `live ${word}`;
    },
  };

  const matches = await searchListing([keptFile, removedFile], word, running);
  expect(matches.map((match) => match.snippet)).toEqual([`live ${word}`, `kept ${word}`]);
});

test("a session file removed after the listing is no match, the others still match", async () => {
  const word = uniqueWord();
  const keptFile = await sessionFileWith(word);
  const removedFile = join(root, `removed-${crypto.randomUUID()}.jsonl`);

  const matches = await searchListing([keptFile, removedFile], word);
  expect(matches).toHaveLength(1);
});

test("a read error other than a missing file rejects the search", async () => {
  const unreadableFile = join(root, `directory-${crypto.randomUUID()}.jsonl`);
  await mkdir(unreadableFile);

  await expect(searchListing([unreadableFile], uniqueWord())).rejects.toMatchObject({ code: "EISDIR" });
});
