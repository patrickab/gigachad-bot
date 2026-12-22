// `search` on the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: a word of a turn's user
// or assistant text finds its session with a snippet and a transcript item id, an abandoned branch never matches,
// the workspace filter and the limit hold, a session file a terminal Pi wrote is found, and a file removed after the
// listing is skipped (the search group's handler on a faked listing) while other read errors reject.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, HarnessId, Json, ModelId, SearchMatch, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import type { CatalogueEntry } from "../../src/pi/catalogue";
import searchGroup, { type SearchInput } from "../../src/pi/service/search";
import type { GroupContext } from "../../src/pi/service/sessionMethods";
import type { Sessions } from "../../src/pi/service/sessions";
import { FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, streamedText } from "../support/fakePi";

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

  constructor(workspace: string) {
    this.lines = [{ type: "session", version: 3, id: this.id, timestamp: new Date().toISOString(), cwd: workspace }];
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

  async write(): Promise<void> {
    const folder = join(agentDir, "sessions", "--terminal--");
    await mkdir(folder, { recursive: true });
    const content = this.lines.map((line) => `${JSON.stringify(line)}\n`).join("");
    await writeFile(join(folder, `${this.id}.jsonl`), content);
  }

  private message(message: Fields): string {
    const id = (++this.entryCount).toString(16).padStart(8, "0");
    const timestamp = Date.now();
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

/** A catalogue entry for a session file at `file`, as the listing returns it. */
function listedSession(file: string, updatedAt: string): CatalogueEntry {
  const id = crypto.randomUUID() as SessionId;
  return { id, file, workspace: root, createdAt: updatedAt, updatedAt, title: "", model: null, thinking: null, lastTurn: null };
}

/** Runs the search group's handler on a session listing that names `files`, whichever of them exist on disk. */
async function searchListing(files: string[], word: string): Promise<SearchMatch[]> {
  const listed = files.map((file, index) => listedSession(file, `2030-01-0${index + 1}T00:00:00.000Z`));
  const sessions = {
    sessionsOnDisk: async () => listed,
    runningTurnOf: () => undefined,
    conversationOf: async (id: SessionId) => {
      const text = `hit ${word}`;
      return { items: [{ id: `item-${id}`, type: "assistant", text }] };
    },
  } as unknown as Sessions;
  let handler: ((input: SearchInput) => Promise<SearchMatch[]>) | undefined;
  const service = { registerMethod: (_name: string, registered: typeof handler) => (handler = registered) };
  await searchGroup.register({ service, sessions } as unknown as GroupContext);
  return handler!({ query: word });
}

test("a session file removed after the listing is no match, the others still match", async () => {
  const word = uniqueWord();
  const keptFile = join(root, `kept-${crypto.randomUUID()}.jsonl`);
  await writeFile(keptFile, `{"text":"${word}"}\n`);
  const removedFile = join(root, `removed-${crypto.randomUUID()}.jsonl`);

  const matches = await searchListing([keptFile, removedFile], word);
  expect(matches).toHaveLength(1);
});

test("a read error other than a missing file rejects the search", async () => {
  const unreadableFile = join(root, `directory-${crypto.randomUUID()}.jsonl`);
  await mkdir(unreadableFile);

  await expect(searchListing([unreadableFile], uniqueWord())).rejects.toMatchObject({ code: "EISDIR" });
});
