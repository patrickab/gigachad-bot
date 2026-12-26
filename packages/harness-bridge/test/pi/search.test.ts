// `search` on the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: a word of a turn's user
// or assistant text finds its session with a snippet and a transcript item id, an abandoned branch never matches,
// the workspace filter, the wanted sessions and the limit hold, and a session file a terminal Pi wrote is found. The search group's handler
// on a faked listing: what ripgrep (`rg`, needed on the PATH) must not drop, namely other letter case, text JSON
// escapes, a query taken literally and a hidden, binary-looking file; a running session is read live; a file removed
// after the listing or during the search is skipped, while a missing `rg` or an unreadable file rejects.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { chmod, mkdir, mkdtemp, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, HarnessId, Json, ModelId, SearchMatch, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import type { CatalogueEntry } from "../../src/pi/catalogue";
import searchGroup from "../../src/pi/service/search";
import type { GroupContext } from "../../src/pi/service/sessionMethods";
import type { Sessions } from "../../src/pi/service/sessions";
import type { SearchInput } from "../../src/pi/wire/operations";
import { FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, streamedText } from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const TEST_TIMEOUT_MS = 30_000;
const LARGE_TEXT_LENGTH = 1024 * 1024;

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

/** Runs `action` with the process's environment variable `name` set to `value`. */
async function withEnvironment<Result>(name: string, value: string, action: () => Promise<Result>): Promise<Result> {
  const previous = process.env[name];
  process.env[name] = value;
  try {
    return await action();
  } finally {
    if (previous === undefined) delete process.env[name];
    else process.env[name] = previous;
  }
}

test("large session files match in listing order, newest first", async () => {
  const word = uniqueWord();
  const padding = "x".repeat(LARGE_TEXT_LENGTH);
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

const QUERIES_AND_TEXTS = [
  { name: "ASCII in other letter case", query: "letter case", text: "Letter CASE" },
  { name: "beyond Latin-1 in other letter case", query: "страница 𐐨", text: "СТРАНИЦА 𐐀" },
  { name: "longer in UTF-8 than the query", query: "kkkkkkkk", text: "\u212a".repeat(8) },
  { name: "an umlaut", query: "über", text: "ÜBER" },
  { name: "a double quote", query: 'a "quoted" word', text: 'A "Quoted" word' },
  { name: "a newline and a backslash", query: "first\n\\second", text: "First\n\\Second" },
  { name: "a leading dash", query: "--files", text: "rg --files" },
  { name: "regex characters", query: "a.*(b)[c]$", text: "a.*(b)[c]$" },
];

test.each(QUERIES_AND_TEXTS)("a query finds its text: $name", async ({ query, text }) => {
  const file = await sessionFileWith(text);

  expect((await searchListing([file], query)).map((match) => match.snippet)).toEqual([text]);
});

test("regex characters in a query are taken literally", async () => {
  const file = await sessionFileWith("abbbc");

  expect(await searchListing([file], "ab*c")).toEqual([]);
});

test("a binary-looking file in a hidden, ignored folder is found, whatever the user's rg config says", async () => {
  const word = uniqueWord();
  const folder = join(root, `.hidden-${crypto.randomUUID()}`);
  await mkdir(folder);
  await writeFile(join(folder, ".ignore"), "*\n");
  const session = new TerminalSessionFile(root);
  session.user(word);
  const file = join(folder, "session.jsonl");
  // A NUL byte makes the file look binary.
  await writeFile(file, `${session.content()}\0\n`);
  const config = join(folder, "ripgreprc");
  await writeFile(config, "--max-filesize=1\n");

  const matches = await withEnvironment("RIPGREP_CONFIG_PATH", config, () => searchListing([file], word));
  expect(matches).toHaveLength(1);
});

test("a search without rg on the PATH is refused with an error naming rg", async () => {
  const file = await sessionFileWith("some text");

  const search = withEnvironment("PATH", root, () => searchListing([file], "some text"));
  await expect(search).rejects.toMatchObject({ code: "unavailable", message: expect.stringContaining("rg") });
});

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

test("a search finds what was written to a file since an earlier search read it", async () => {
  const [word, laterWord] = [uniqueWord(), uniqueWord()];
  const file = await sessionFileWith(word);
  expect(await searchListing([file], word)).toHaveLength(1);

  await rm(file);
  await rename(await sessionFileWith(`${word} ${laterWord}`), file);
  expect(await searchListing([file], laterWord)).toHaveLength(1);
});

test("a session file rg cannot read rejects the search", async () => {
  const unreadableFile = await sessionFileWith("secret");
  await chmod(unreadableFile, 0);

  await expect(searchListing([unreadableFile], "secret")).rejects.toMatchObject({ code: "unavailable" });
  await rm(unreadableFile);
});
