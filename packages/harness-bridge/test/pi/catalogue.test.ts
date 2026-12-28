// The session catalogue on throwaway sessions trees: the facts it lists per file, what it sees change between two
// looks, what it reads again (by its read counts), its persisted index and its refusals. Never `~/.pi/agent`.
import { afterEach, beforeEach, expect, jest, test } from "bun:test";
import { existsSync } from "node:fs";
import { appendFile, mkdir, mkdtemp, readdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { EngineError, type SessionId } from "../../src/contract";
import { INDEX_WRITE_INTERVAL_MS, SessionCatalogue, type CatalogueEntry, type LastTurnState } from "../../src/pi/catalogue";
import { activeBranch, parseSessionFile } from "../../src/pi/sessionFile";
import { readConversation } from "../../src/pi/transcriptItems";

let root: string;
let agentDir: string;
let stateDir: string;
let entryCount = 0;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-catalogue-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  await mkdir(join(agentDir, "sessions"), { recursive: true });
});
afterEach(async () => {
  await rm(root, { recursive: true, force: true });
});

type Line = Record<string, unknown>;

function header(id: string, extra: Line = {}): Line {
  return { type: "session", version: 3, id, timestamp: "2026-01-01T10:00:00.000Z", cwd: `/work/${id}`, ...extra };
}

/** An entry as Pi writes it: `type`, `id`, `parentId`, `timestamp` first; `lines` chains it. */
function entry(type: string, minute: number, fields: Line): Line {
  entryCount += 1;
  const id = entryCount.toString(16).padStart(8, "0");
  return { type, id, parentId: null, timestamp: `2026-01-01T10:${String(minute).padStart(2, "0")}:00.000Z`, ...fields };
}

function user(minute: number, text: string): Line {
  return entry("message", minute, { message: { role: "user", content: [{ type: "text", text }], timestamp: 0 } });
}

function assistant(minute: number, stopReason: string): Line {
  const usage = { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2 };
  const message = { role: "assistant", content: [{ type: "text", text: "ok" }], provider: "p", model: "m", stopReason, usage, timestamp: 0 };
  return entry("message", minute, { message });
}

function toolResult(minute: number): Line {
  return entry("message", minute, { message: { role: "toolResult", toolCallId: "t", content: [], timestamp: 0 } });
}

/** A custom entry as Pi writes it: `customType` and `data` before the entry's own fields. */
function turnMarker(minute: number): Line {
  const { type, ...rest } = entry("custom", minute, {});
  return { type, customType: "harness-bridge.turn", data: { turn: "turn-key" }, ...rest };
}

function turnHandledRecord(minute: number): Line {
  const { type, ...rest } = entry("custom", minute, {});
  return { type, customType: "harness-bridge.turn-handled", data: { turn: "turn-key" }, ...rest };
}

function stepStopRecord(minute: number): Line {
  const { type, ...rest } = entry("custom", minute, {});
  return { type, customType: "harness-bridge.step-stop", data: {}, ...rest };
}

/** The records as lines, each entry the child of the one before. */
function lines(...records: Line[]): string {
  return linesAfter(null, records);
}

function linesAfter(leafId: unknown, records: Line[]): string {
  let parentId = leafId;
  const chained = records.map((record) => {
    if (record.type === "session") return record;
    const child = { ...record, parentId };
    parentId = record.id;
    return child;
  });
  return chained.map((record) => JSON.stringify(record) + "\n").join("");
}

/** The records as lines that continue the session file at `path`. */
async function linesContinuing(path: string, ...records: Line[]): Promise<string> {
  const lastLine = JSON.parse((await readFile(path, "utf8")).trimEnd().split("\n").at(-1)!) as Line;
  return linesAfter(lastLine.type === "session" ? null : lastLine.id, records);
}

async function writeSession(relativePath: string, content: string): Promise<string> {
  const path = join(agentDir, "sessions", relativePath);
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, content);
  return path;
}

async function openCatalogue(): Promise<SessionCatalogue> {
  return SessionCatalogue.open({ agentDir, stateDir });
}

function byId(entries: CatalogueEntry[]): Map<string, CatalogueEntry> {
  return new Map(entries.map((listed) => [listed.id, listed]));
}

/** Every path below the sessions directory with its size and modification time. */
async function sessionsTreeSnapshot(): Promise<string[]> {
  const sessionsDirectory = join(agentDir, "sessions");
  const names = await readdir(sessionsDirectory, { recursive: true });
  const described = await Promise.all(
    names.map(async (name) => {
      const stats = await stat(join(sessionsDirectory, name));
      return `${name} ${stats.size} ${stats.mtimeMs}`;
    }),
  );
  return described.sort();
}

test("every session file is listed with the facts it alone tells; other files are skipped", async () => {
  const named = await writeSession(
    "--work-named--/a.jsonl",
    lines(
      header("named"),
      entry("model_change", 1, { provider: "anthropic", modelId: "old" }),
      entry("thinking_level_change", 1, { thinkingLevel: "low" }),
      user(2, "first question"),
      assistant(3, "stop"),
      entry("session_info", 4, { name: "Chosen name" }),
      entry("model_change", 5, { provider: "openai", modelId: "new" }),
      entry("thinking_level_change", 5, { thinkingLevel: "high" }),
    ),
  );
  await writeSession(
    "--work-child--/b.jsonl",
    lines(header("child", { parentSession: named }), user(2, "  Fix the login\nmore lines"), assistant(6, "error")),
  );
  await writeSession(
    "--work-tools--/c.jsonl",
    lines(
      header("tools", { parentSession: "/elsewhere/unknown.jsonl" }),
      user(2, "x".repeat(300)),
      assistant(3, "toolUse"),
      toolResult(4),
    ),
  );
  await writeSession("--work-marked--/d.jsonl", lines(header("marked"), user(1, "hi"), assistant(2, "stop"), turnMarker(3)));
  await writeSession("--work-aborted--/e.jsonl", lines(header("aborted"), user(1, "hi"), assistant(2, "aborted")));
  await writeSession("--work-empty--/f.jsonl", lines(header("empty")));
  await writeSession("--work-junk--/not-json.jsonl", "not json at all\n");
  await writeSession("--work-junk--/no-header.jsonl", lines(user(1, "no header")));
  await writeSession("--work-junk--/empty.jsonl", "");
  await writeSession("--work-junk--/notes.txt", lines(header("text-file")));
  const treeBefore = await sessionsTreeSnapshot();

  const catalogue = await openCatalogue();
  const listed = byId(await catalogue.list());

  expect([...listed.keys()].sort()).toEqual(["aborted", "child", "empty", "marked", "named", "tools"]);
  expect(listed.get("named")).toEqual({
    id: "named" as SessionId,
    file: named,
    workspace: "/work/named",
    isReadOnly: false,
    createdAt: "2026-01-01T10:00:00.000Z",
    updatedAt: "2026-01-01T10:05:00.000Z",
    title: "Chosen name",
    model: "openai/new",
    thinking: "high",
    lastTurn: "ended",
  } as CatalogueEntry);
  expect(listed.get("child")).toMatchObject({ title: "Fix the login", parent: "named", lastTurn: "failed", model: null });
  expect(listed.get("tools")?.title).toBe("x".repeat(100));
  expect(listed.get("tools")?.lastTurn).toBe("unended");
  expect(listed.get("tools")?.parent).toBeUndefined();
  expect(listed.get("marked")?.lastTurn).toBe("unended");
  expect(listed.get("aborted")?.lastTurn).toBe("ended");
  expect(listed.get("empty")).toMatchObject({
    title: "",
    model: null,
    thinking: null,
    lastTurn: null,
    updatedAt: "2026-01-01T10:00:00.000Z",
  });
  expect(await sessionsTreeSnapshot()).toEqual(treeBefore);
});

test("a turn whose message Pi handled without a run reads as ended", async () => {
  await writeSession(
    "--work-handled--/h.jsonl",
    lines(header("handled"), user(1, "hi"), assistant(2, "toolUse"), turnMarker(3), turnHandledRecord(4)),
  );

  const listed = byId(await (await openCatalogue()).list());

  expect(listed.get("handled")?.lastTurn).toBe("ended");
});

test("a turn stopped after a step reads as ended without the aborted answer", async () => {
  await writeSession("--work-stopped--/s.jsonl", lines(header("stopped"), user(1, "hi"), assistant(2, "toolUse"), stepStopRecord(3)));

  const listed = byId(await (await openCatalogue()).list());

  expect(listed.get("stopped")?.lastTurn).toBe("ended");
});

function customRecord(minute: number, customType: string, data: Line): Line {
  const { type, ...rest } = entry("custom", minute, {});
  return { type, customType, data, ...rest };
}

function injectedContext(minute: number): Line {
  const context = { text: "done", summary: "done", outcome: "success", source: { kind: "process", name: "build" }, react: true };
  const details = { turn: "turn-key", ...context };
  return entry("custom_message", minute, { customType: "harness-bridge.injected-context", content: "done", display: true, details });
}

function steer(minute: number): Line[] {
  const message = { role: "user", content: [{ type: "text", text: "also this" }], timestamp: minute };
  return [customRecord(minute, "harness-bridge.steer", { turn: "turn-key", timestamp: minute }), entry("message", minute, { message })];
}

const interruptedRecord = (minute: number) => customRecord(minute, "harness-bridge.turn-interrupted", { turn: "turn-key" });

/** The state of the last turn in the transcript of the session file at `path`. */
async function transcriptTurnState(path: string): Promise<LastTurnState> {
  const { header, entries } = parseSessionFile(await readFile(path));
  const result = readConversation(header.id as SessionId, activeBranch(entries)).turns().at(-1)!.result;
  if (result === undefined) return "unended";
  return result.status === "failed" ? "failed" : "ended";
}

const turnEnds: { name: string; state: LastTurnState; records: () => Line[] }[] = [
  { name: "answered", state: "ended", records: () => [assistant(3, "toolUse"), toolResult(4), assistant(5, "stop")] },
  { name: "failed", state: "failed", records: () => [assistant(3, "error")] },
  { name: "interrupted", state: "ended", records: () => [assistant(3, "aborted")] },
  { name: "interrupted by the service", state: "ended", records: () => [assistant(3, "toolUse"), interruptedRecord(4)] },
  { name: "handled without a run", state: "ended", records: () => [turnHandledRecord(3)] },
  { name: "stopped after a step", state: "ended", records: () => [assistant(3, "toolUse"), toolResult(4), stepStopRecord(5), assistant(6, "aborted")] },
  { name: "pruned after the answer", state: "ended", records: () => [assistant(3, "stop"), pruneNote(4), assistant(5, "toolUse"), toolResult(6)] },
  { name: "pruned, then failed on injected context", state: "failed", records: () => [assistant(3, "stop"), pruneNote(4), injectedContext(5), assistant(6, "error")] },
  { name: "pruned, then steered", state: "unended", records: () => [assistant(3, "stop"), pruneNote(4), ...steer(5)] },
  { name: "left open before an answer", state: "unended", records: () => [] },
  { name: "left open after a tool call", state: "unended", records: () => [assistant(3, "toolUse"), toolResult(4)] },
  { name: "left open after a tool call cut off by the token limit", state: "unended", records: () => [assistant(3, "length"), toolResult(4)] },
];

test.each(turnEnds)("a turn $name is listed as its transcript gives it, read line by line and whole", async ({ state, records }) => {
  const path = await writeSession("--work--/turn.jsonl", lines(header("turn"), turnMarker(1), user(2, "hi")));
  const growing = await openCatalogue();
  const listedState = async (catalogue: SessionCatalogue) => (await catalogue.list())[0]?.lastTurn;
  await growing.list();
  for (const record of records()) {
    await appendFile(path, await linesContinuing(path, record));
    expect(await listedState(growing)).toBe(await transcriptTurnState(path));
  }

  expect(await transcriptTurnState(path)).toBe(state);
  expect(await listedState(growing)).toBe(state);
  expect(await listedState(await openCatalogue())).toBe(state);
});

/** The custom message pi-context-prune stores before the step that prunes after an answer. */
function pruneNote(minute: number): Line {
  return entry("custom_message", minute, { customType: "context-prune-note", content: "prune", display: false, details: { count: 15 } });
}

test("context injected after a prune note, however long, lets the turn's end follow its messages again", async () => {
  const injected = entry("custom_message", 5, { customType: "harness-bridge.injected-context", content: "x".repeat(5000), display: true });
  const file = lines(header("reopened"), user(1, "hi"), assistant(2, "stop"), pruneNote(3), assistant(4, "toolUse"), injected, assistant(6, "error"));
  await writeSession("--work-reopened--/s.jsonl", file);
  expect(byId(await (await openCatalogue()).list()).get("reopened")?.lastTurn).toBe("failed");
});

test("a prune after the answer keeps the turn ended, also when read on from there; the next prompt opens a new one", async () => {
  const start = [header("pruned"), user(1, "hi"), assistant(2, "stop"), pruneNote(3)];
  const path = await writeSession("--work-pruned--/s.jsonl", lines(...start));
  const catalogue = await openCatalogue();
  const lastTurn = async () => byId(await catalogue.list()).get("pruned")?.lastTurn;
  expect(await lastTurn()).toBe("ended");

  await appendFile(path, await linesContinuing(path, assistant(4, "toolUse")));
  expect(await lastTurn()).toBe("ended");

  await appendFile(path, await linesContinuing(path, user(5, "more"), assistant(6, "toolUse")));
  expect(await lastTurn()).toBe("unended");
});

test("a blank latest session_info name clears the name: the title is the first user message's", async () => {
  await writeSession(
    "--work-cleared--/a.jsonl",
    lines(
      header("cleared"),
      user(1, "first question"),
      entry("session_info", 2, { name: "Chosen name" }),
      entry("session_info", 3, { name: "  " }),
    ),
  );

  const listed = byId(await (await openCatalogue()).list());

  expect(listed.get("cleared")?.title).toBe("first question");
});

test("a file that appears, grows or vanishes is seen; an unchanged file is not read again", async () => {
  const growing = await writeSession("--work--/growing.jsonl", lines(header("growing"), user(1, "hi"), assistant(2, "stop")));
  const vanishing = await writeSession("--work--/vanishing.jsonl", lines(header("vanishing")));
  await writeSession("--other--/steady.jsonl", lines(header("steady"), user(1, "steady"), assistant(2, "stop")));
  const catalogue = await openCatalogue();
  await catalogue.list();
  expect(catalogue.reads.files).toBe(3);

  const unchangedList = await catalogue.list();
  expect(catalogue.reads.files).toBe(3);
  expect(unchangedList.map((listed): string => listed.id).sort()).toEqual(["growing", "steady", "vanishing"]);

  const appended = await linesContinuing(growing, user(7, "again"), entry("session_info", 8, { name: "Renamed" }), assistant(9, "error"));
  const cutAt = appended.length - 10;
  await appendFile(growing, appended.slice(0, cutAt));
  await rm(vanishing);
  await writeSession("--new--/appeared.jsonl", lines(header("appeared"), user(3, "new one")));
  const bytesBefore = catalogue.reads.bytes;
  const afterChanges = byId(await catalogue.list());

  expect([...afterChanges.keys()].sort()).toEqual(["appeared", "growing", "steady"]);
  expect(afterChanges.get("appeared")?.title).toBe("new one");
  expect(afterChanges.get("growing")).toMatchObject({ title: "Renamed", lastTurn: "unended" });
  expect(catalogue.reads.files).toBe(5);
  const appearedSize = (await stat(join(agentDir, "sessions", "--new--/appeared.jsonl"))).size;
  expect(catalogue.reads.bytes - bytesBefore).toBe(appearedSize + cutAt + 1);

  await appendFile(growing, appended.slice(cutAt));
  const afterCompletedLine = byId(await catalogue.list());
  expect(afterCompletedLine.get("growing")).toMatchObject({ lastTurn: "failed", updatedAt: "2026-01-01T10:09:00.000Z" });
  expect(catalogue.reads.files).toBe(6);
});

test("upkeep usage entries do not move updatedAt, read whole or appended", async () => {
  const usage = (minute: number): Line =>
    entry("usage", minute, { kind: "cache_warm", provider: "p", model: "m", usage: { input: 1, output: 0 } });
  const path = await writeSession(
    "--work--/warmed.jsonl",
    lines(header("warmed"), user(1, "hi"), assistant(2, "stop"), usage(7)),
  );
  const catalogue = await openCatalogue();
  expect((await catalogue.list())[0]?.updatedAt).toBe("2026-01-01T10:02:00.000Z");

  const appended = await linesContinuing(path, usage(12), usage(17));
  await appendFile(path, appended);
  const bytesBefore = catalogue.reads.bytes;
  const afterAppend = await catalogue.list();

  expect(catalogue.reads.bytes - bytesBefore).toBe(appended.length + 1);
  expect(afterAppend[0]?.updatedAt).toBe("2026-01-01T10:02:00.000Z");
});

test("a file rewritten in place is read whole again", async () => {
  const path = await writeSession("--work--/rewritten.jsonl", lines(header("first"), user(1, "first")));
  const catalogue = await openCatalogue();
  await catalogue.list();
  await writeFile(path, lines(header("second"), user(1, "second title"), assistant(2, "stop")));

  const listed = await catalogue.list();
  expect(listed.map((listed) => [listed.id, listed.title])).toEqual([["second", "second title"]]);
});

test("a new catalogue on the same state dir reads only files changed since", async () => {
  await writeSession("--work--/kept.jsonl", lines(header("kept"), user(1, "kept")));
  const changed = await writeSession("--work--/changed.jsonl", lines(header("changed"), user(1, "changed")));
  const first = await openCatalogue();
  const firstList = await first.list();
  await first.close();
  await appendFile(changed, await linesContinuing(changed, assistant(2, "stop")));

  const second = await openCatalogue();
  const secondList = byId(await second.list());

  expect(second.reads.files).toBe(1);
  expect(secondList.get("kept")).toEqual(firstList.find((listed) => listed.id === "kept"));
  expect(secondList.get("changed")?.lastTurn).toBe("ended");
  expect(await readdir(stateDir)).toEqual(["catalogue-index.json"]);
});

test("many changes in a row write the index once, after the write interval and without holding up an answer", async () => {
  jest.useFakeTimers();
  try {
    const path = await writeSession("--work--/busy.jsonl", lines(header("busy")));
    const catalogue = await openCatalogue();
    for (let minute = 1; minute <= 20; minute++) {
      await appendFile(path, await linesContinuing(path, user(minute, "again")));
      await catalogue.get("busy" as SessionId);
    }
    expect(catalogue.reads.files).toBe(20);
    expect(existsSync(stateDir)).toBe(false);

    jest.advanceTimersByTime(INDEX_WRITE_INTERVAL_MS);
    const indexPath = join(stateDir, "catalogue-index.json");
    while (!existsSync(indexPath)) await readdir(root);
    const written = await stat(indexPath);
    await catalogue.close();

    // Each write replaces the file, so an unchanged inode means no second write.
    expect((await stat(indexPath)).ino).toBe(written.ino);
    const next = await openCatalogue();
    await next.list();
    expect(next.reads.files).toBe(0);
  } finally {
    jest.useRealTimers();
  }
});

test("of two files with one id the first path wins, and the other one once the winner is gone", async () => {
  const id = "twin" as SessionId;
  const later = await writeSession("--work--/b.jsonl", lines(header(id), user(1, "later path")));
  const other = await writeSession("--work--/c.jsonl", lines(header("other")));
  const catalogue = await openCatalogue();
  expect((await catalogue.get(id)).file).toBe(later);

  const first = await writeSession("--work--/a.jsonl", lines(header(id), user(1, "first path")));
  expect((await catalogue.list()).map((listed) => listed.file)).toEqual([first, other]);
  expect((await catalogue.get(id)).file).toBe(first);
  expect(await catalogue.fileAdded(later)).toBeNull();

  await rm(first);
  expect((await catalogue.get(id)).file).toBe(later);
  expect((await catalogue.list()).map((listed) => listed.file)).toEqual([later, other]);
});

test("a file rewritten under another id gives its former id to the other file of that id", async () => {
  const id = "twin" as SessionId;
  const first = await writeSession("--work--/a.jsonl", lines(header(id)));
  const second = await writeSession("--work--/b.jsonl", lines(header(id)));
  const catalogue = await openCatalogue();
  expect((await catalogue.get(id)).file).toBe(first);

  await writeFile(first, lines(header("renamed-session")));

  expect((await catalogue.get(id)).file).toBe(second);
  expect((await catalogue.get("renamed-session" as SessionId)).file).toBe(first);
});

test("parent follows a parent file that appears and vanishes, and names no file another one of its id hides", async () => {
  const child = "child" as SessionId;
  const parentPath = join(agentDir, "sessions", "--work--/parent.jsonl");
  await writeSession("--work--/child.jsonl", lines(header(child, { parentSession: parentPath })));
  const catalogue = await openCatalogue();
  const parentSeen = async () => {
    const listed = byId(await catalogue.list()).get(child)?.parent;
    expect((await catalogue.get(child)).parent).toBe(listed);
    return listed;
  };
  expect(await parentSeen()).toBeUndefined();

  await writeSession("--work--/parent.jsonl", lines(header("parent")));
  expect(await parentSeen()).toBe("parent" as SessionId);

  const hiding = await writeSession("--work--/a.jsonl", lines(header("parent")));
  expect(await parentSeen()).toBeUndefined();
  await rm(hiding);
  expect(await parentSeen()).toBe("parent" as SessionId);

  await rm(parentPath);
  expect(await parentSeen()).toBeUndefined();
});

test("get answers a session's entry, also one that appeared since the last look, and not_found for an unknown id", async () => {
  const catalogue = await openCatalogue();
  await catalogue.list();
  const path = await writeSession("--work--/later.jsonl", lines(header("later"), user(1, "later")));

  expect((await catalogue.get("later" as SessionId)).file).toBe(path);
  const unknown = catalogue.get("unknown" as SessionId);
  await expect(unknown).rejects.toBeInstanceOf(EngineError);
  await expect(unknown).rejects.toMatchObject({ code: "not_found" });
});

test("files the engine adds and removes are taken in by one call each", async () => {
  const catalogue = await openCatalogue();
  await catalogue.list();
  const path = await writeSession("--work--/added.jsonl", lines(header("added"), user(1, "added")));

  expect((await catalogue.fileAdded(path))?.id).toBe("added" as SessionId);
  await rm(path);
  await catalogue.fileRemoved(path);
  await expect(catalogue.get("added" as SessionId)).rejects.toMatchObject({ code: "not_found" });
});

test("a state dir inside the sessions directory is refused", async () => {
  const opening = SessionCatalogue.open({ agentDir, stateDir: join(agentDir, "sessions", "state") });
  await expect(opening).rejects.toMatchObject({ code: "invalid_input" });
});

test("a session opening with a skill is titled by the request after it, else by the skill's call", async () => {
  const skill = '<skill name="review" location="/lib/SKILL.md">\nReferences are relative to /lib.\n\nRead it.\n</skill>';
  await writeSession("--work-skill--/asked.jsonl", lines(header("asked"), user(1, `${skill}\n\nthe last commit`)));
  await writeSession("--work-skill--/bare.jsonl", lines(header("bare"), user(1, skill)));

  const listed = byId(await (await openCatalogue()).list());

  expect(listed.get("asked")?.title).toBe("the last commit");
  expect(listed.get("bare")?.title).toBe("$review");
});
