/** The zettelkasten tools (`src/tools/zettelkasten.ts`) through the MCP endpoint and the app's routes, on a temp folder of notes. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { cheapModel } from "../../src/gateway/cheapModel.ts";
import { createZettelkastenTools, type ZettelkastenTools } from "../../src/tools/zettelkasten.ts";
import { handleZettelkasten } from "../../src/zettelkasten/routes.ts";
import { fakeToolDeps, startToolServer, TEST_SESSION, type FakeToolDeps, type TestToolServer } from "../support/toolServer.ts";

const ANSWER = "# CRDTs: merging without a server\n\nReplicas converge without coordination.\n\n## Core idea\n\n- $a \\sqcup b$ is commutative";

let folder: string;
let stateFolder: string;
let zettelkasten: ZettelkastenTools;
let previousFolder: string | undefined;
let deps: FakeToolDeps;
let server: TestToolServer;
let requests: string[];
let answer: () => Promise<string>;
let sortRequests: string[];
let sorted: () => Promise<string>;

beforeEach(async () => {
  folder = await mkdtemp(join(tmpdir(), "zettelkasten-"));
  stateFolder = await mkdtemp(join(tmpdir(), "zettelkasten-state-"));
  previousFolder = process.env.GIGACHAD_ZETTELKASTEN_DIR;
  process.env.GIGACHAD_ZETTELKASTEN_DIR = folder;
  requests = [];
  answer = async () => ANSWER;
  sortRequests = [];
  sorted = async () => "databases";
  deps = fakeToolDeps({
    sessionWorkspace: async () => "/work",
    askAside: async (_session, request) => {
      requests.push(request);
      return answer();
    },
    askCheapModel: async (request) => {
      sortRequests.push(request);
      return sorted();
    },
  });
  zettelkasten = createZettelkastenTools(deps, join(stateFolder, "writes.json"));
  server = await startToolServer({ tools: zettelkasten.tools });
});
afterEach(async () => {
  await server.close();
  if (previousFolder === undefined) delete process.env.GIGACHAD_ZETTELKASTEN_DIR;
  else process.env.GIGACHAD_ZETTELKASTEN_DIR = previousFolder;
  await rm(folder, { recursive: true });
  await rm(stateFolder, { recursive: true });
});

/** Call the write tool and wait until its background work ended, which clears the status line. */
async function write(args: { [key: string]: string }) {
  const before = deps.statuses.length;
  const result = await server.callTool("zettelkasten_write", args);
  if (!result.isError) while (deps.statuses.slice(before).at(-1)?.text !== null) await Bun.sleep(1);
  return result;
}

const route = async (path: string, body?: unknown) => {
  const url = new URL(`http://host${path}`);
  const response = await handleZettelkasten(new Request(url, body === undefined ? {} : { method: "POST", body: JSON.stringify(body) }), url);
  return { status: response!.status, body: await response!.json() };
};

test("a note is written from the thread's own answer, shown in the thread and unread until it is opened", async () => {
  await write({ topic: "CRDTs", focus: "why merging commutes" });

  expect(requests[0]).toContain("why merging commutes");
  expect(deps.publishedUiParts.map(({ tool, content }) => ({ tool, content }))).toEqual([
    { tool: "zettelkasten_write", content: { name: "crdts-merging-without-a-server", title: "CRDTs: merging without a server" } },
  ]);
  const name = "crdts-merging-without-a-server";
  expect((await route(`/zettelkasten/note?name=${name}`)).body).toMatchObject({
    title: "CRDTs: merging without a server", summary: "Replicas converge without coordination.", isUnread: true, body: "## Core idea\n\n- $a \\sqcup b$ is commutative",
  });
  await route("/zettelkasten/read", { name });
  expect((await route("/zettelkasten/notes")).body).toMatchObject([{ name, isUnread: false }]);
});

test("the tool answers while the note is still being written", async () => {
  const { promise, resolve } = Promise.withResolvers<string>();
  answer = () => promise;
  expect((await server.callTool("zettelkasten_write", { topic: "CRDTs" })).isError).toBe(false);
  expect(await readdir(folder)).toEqual([]);
  resolve(ANSWER);
  while (deps.statuses.at(-1)?.text !== null) await Bun.sleep(1);
  expect(await readdir(join(folder, "databases"))).toHaveLength(1);
});

test("the cheap model sorts a new note, knowing the folders and what lies in them", async () => {
  await mkdir(join(folder, "Databases"));
  await writeFile(join(folder, "Databases", "mvcc.md"), "---\ntitle: MVCC\n---\ntext");
  sorted = async () => "No new folder: it is about storage.\n\n**Folder: `databases`**\n";
  await write({ topic: "CRDTs" });
  expect(sortRequests[0]).toContain("- Databases (MVCC)");
  expect(sortRequests[0]).toContain("CRDTs: merging without a server");
  expect(await readdir(folder)).toEqual(["Databases"]);
  expect((await server.callTool("zettelkasten_search", { query: "converge" })).text).toStartWith("- [Databases] crdts-merging-without-a-server:");
});

test.each([
  ["fails", async () => Promise.reject(new Error("no quota"))],
  ["names no folder", async () => "../../etc"],
  ["names a file", async () => "Folder: taken"],
])("a note stays unsorted when the cheap model %s", async (_case, sort) => {
  sorted = sort;
  await writeFile(join(folder, "taken"), "a file");
  await write({ topic: "CRDTs" });
  expect((await readdir(folder)).sort()).toEqual(["crdts-merging-without-a-server.md", "taken"]);
  expect(deps.errorNotices).toEqual([]);
});

test("a folder the user named is taken as it is, also for a revised note, which else keeps its folder", async () => {
  await write({ topic: "CRDTs", folder: "sync" });
  const note = "crdts-merging-without-a-server";
  await write({ topic: "CRDTs", note });
  expect(await readdir(join(folder, "sync"))).toEqual([`${note}.md`]);
  await write({ topic: "CRDTs", note, folder: "math" });
  expect(await readdir(join(folder, "math"))).toEqual([`${note}.md`]);
  expect((await server.callTool("zettelkasten_write", { topic: "CRDTs", folder: "../math" })).isError).toBe(true);
});

test("a new note gets the cheap model's tags, which know the ones in use, and the day it was written", async () => {
  await writeFile(join(folder, "raft.md"), "---\ntags: [consensus]\n---\ntext");
  sorted = async () => "Folder: databases\nTags: #Consensus, data types, ../x";
  await write({ topic: "CRDTs", folder: "sync" });
  expect(sortRequests[0]).toContain("consensus");
  const notes = (await route(`/zettelkasten/notes?query=${encodeURIComponent("#consensus converge")}`)).body;
  expect(notes).toMatchObject([{ folder: "sync", tags: ["consensus", "data-types"], created: expect.stringMatching(/^\d{4}-\d\d-\d\d$/) }]);
  expect((await route(`/zettelkasten/notes?query=${encodeURIComponent("#data")}`)).body).toEqual([]);
});

test("a note names the notes it links to outside code, and opening it does not count as a change", async () => {
  await writeFile(join(folder, "a.md"), "---\nunread: true\n---\n[[raft]] [[raft|again]] [[crdt]] `[[code]]`\n```\n[[fence]]\n```");
  const [before] = (await route("/zettelkasten/notes")).body as { links: string[]; updatedAt: string }[];
  expect(before!.links).toEqual(["raft", "crdt"]);
  await Bun.sleep(5);
  await route("/zettelkasten/read", { name: "a" });
  expect((await route("/zettelkasten/notes")).body).toMatchObject([{ isUnread: false, updatedAt: before!.updatedAt }]);
});

test("folders are created, renamed and deleted once empty, and a moved note keeps its name", async () => {
  await writeFile(join(folder, "raft.md"), "text");
  expect((await route("/zettelkasten/folders/create", { folder: "sync" })).status).toBe(200);
  expect((await route("/zettelkasten/folders/create", { folder: "Sync" })).status).toBe(409);
  expect((await route("/zettelkasten/folders/create", { folder: "../out" })).status).toBe(400);
  await route("/zettelkasten/move", { name: "raft", folder: "sync" });
  await route("/zettelkasten/folders/rename", { folder: "sync", to: "consensus" });
  expect((await route("/zettelkasten/notes")).body).toMatchObject([{ name: "raft", folder: "consensus" }]);
  expect((await route("/zettelkasten/folders/delete", { folder: "consensus" })).status).toBe(409);
  await route("/zettelkasten/move", { name: "raft", folder: "" });
  expect((await route("/zettelkasten/folders/delete", { folder: "consensus" })).status).toBe(200);
  expect((await route("/zettelkasten/folders")).body).toEqual([]);
  expect(await readdir(folder)).toEqual(["raft.md"]);
});

test("the cheap tier is factory.yaml's, else the factory's default", async () => {
  const defaults = join(folder, "packages", "agent-factory");
  await mkdir(defaults, { recursive: true });
  await writeFile(join(defaults, "defaults.yaml"), "models:\n  cheap: a/default\n");
  expect(await cheapModel(folder)).toBe("a/default");
  await writeFile(join(folder, "factory.yaml"), "settings:\n  models:\n    cheap: b/own\n");
  expect(await cheapModel(folder)).toBe("b/own");
});

test("a revision gets the old text and the other notes' names, and keeps the file and header entries added by hand", async () => {
  await writeFile(join(folder, "crdt.md"), "---\ntitle: CRDT\nsummary: Old\ntags: [sync]\n---\n\nOld text\n");
  await writeFile(join(folder, "raft.md"), "Raft by hand");
  await write({ topic: "CRDTs", note: "crdt" });

  expect(requests[0]).toContain("Old text");
  expect(requests[0]).toContain("- raft: raft");
  expect(requests[0]).not.toContain("- crdt:");
  const file = await readFile(join(folder, "crdt.md"), "utf8");
  expect(file).toContain("sync");
  expect(file).not.toContain("Old text");
});

test("an edit made by hand while a revision is written is kept, and the user and the agent hear of the failure", async () => {
  await writeFile(join(folder, "crdt.md"), "Old text");
  answer = async () => {
    await writeFile(join(folder, "crdt.md"), "Edited by hand");
    return ANSWER;
  };
  await write({ topic: "CRDTs", note: "crdt" });

  expect(await readFile(join(folder, "crdt.md"), "utf8")).toBe("Edited by hand");
  expect(deps.errorNotices).toHaveLength(1);
  expect(deps.wakes).toEqual([{ session: TEST_SESSION, line: deps.errorNotices[0]!.text }]);
});

test("a title or summary the user changed while a revision is written is kept", async () => {
  await writeFile(join(folder, "crdt.md"), "---\ntitle: CRDT\nsummary: Old\n---\n\nText\n");
  const edited = "---\ntitle: CRDT\nsummary: My own summary\n---\n\nText\n";
  answer = async () => {
    await writeFile(join(folder, "crdt.md"), edited);
    return ANSWER;
  };
  await write({ topic: "CRDTs", note: "crdt" });
  expect(await readFile(join(folder, "crdt.md"), "utf8")).toBe(edited);
  expect(deps.errorNotices).toHaveLength(1);
});

test("a stored note whose link cannot be shown is reported as written", async () => {
  deps.publishUiPart = async () => Promise.reject(new Error("HTTP 500"));
  await write({ topic: "CRDTs" });
  expect(deps.errorNotices[0]!.text).toContain("was written as crdts-merging-without-a-server, but its link could not be shown");
});

test("the next start clears the status line of a note a restart lost, and reports it once", async () => {
  answer = () => new Promise(() => undefined);
  await server.callTool("zettelkasten_write", { topic: "CRDTs" });
  while (deps.statuses.length === 0) await Bun.sleep(1);
  await zettelkasten.reportLostNotes();
  expect(deps.errorNotices).toEqual([]);

  const restarted = () => createZettelkastenTools(deps, join(stateFolder, "writes.json"));
  await restarted().reportLostNotes();
  await restarted().reportLostNotes();
  expect(deps.statuses.at(-1)).toEqual({ ...deps.statuses[0]!, text: null });
  expect(deps.errorNotices).toHaveLength(1);
  expect(deps.wakes).toHaveLength(1);
});

test("notes keep any name given by hand, text between rules stays, and what is no file hides no note", async () => {
  await mkdir(join(folder, "R&D"));
  await writeFile(join(folder, "R&D", "What is Raft (intro).md"), "---\nImportant intro\n---\nMore");
  await symlink(join(folder, "R&D"), join(folder, "link.md"));
  expect((await route("/zettelkasten/notes")).body).toMatchObject([{ name: "What is Raft (intro)", folder: "R&D" }]);
  expect((await server.callTool("zettelkasten_read", { note: "What is Raft (intro)" })).text).toContain("Important intro");
  sorted = async () => "Folder: R&D";
  await write({ topic: "CRDTs" });
  expect(await readdir(join(folder, "R&D"))).toHaveLength(2);
});

test("opening a note removes only its unread mark from the header", async () => {
  const file = join(folder, "raft.md");
  await writeFile(file, "---\n# mine\nid: 007\nunread: true\nv: 1.10\n---\n\nText\n");
  await route("/zettelkasten/read", { name: "raft" });
  expect(await readFile(file, "utf8")).toBe("---\n# mine\nid: 007\nv: 1.10\n---\n\nText\n");
  await writeFile(file, "---\nunread: true\n---\n\nText\n");
  await route("/zettelkasten/read", { name: "raft" });
  expect(await readFile(file, "utf8")).toBe("Text\n");
});

test("tags behind a bold label all count", async () => {
  sorted = async () => "**Folder:** databases\n**Tags:** consensus, sync";
  await write({ topic: "CRDTs" });
  expect((await route("/zettelkasten/notes")).body).toMatchObject([{ folder: "databases", tags: ["consensus", "sync"] }]);
});

test("an answer that is no note stores nothing", async () => {
  answer = async () => "I cannot do that.";
  await write({ topic: "CRDTs" });
  expect(await readdir(folder)).toEqual([]);
  expect(deps.publishedUiParts).toEqual([]);
  expect(deps.errorNotices).toHaveLength(1);
});

test("a second note with the same title gets a name of its own", async () => {
  await write({ topic: "CRDTs" });
  await write({ topic: "CRDTs" });
  expect((await readdir(join(folder, "databases"))).sort()).toEqual(["crdts-merging-without-a-server-2.md", "crdts-merging-without-a-server.md"]);
});

test("search finds words anywhere in a note, titles first, and read answers the text", async () => {
  await writeFile(join(folder, "a.md"), "---\ntitle: Consensus\n---\nraft elects a leader");
  await writeFile(join(folder, "b.md"), "---\ntitle: Raft\n---\nlog replication");
  await writeFile(join(folder, "c.md"), "unrelated");

  expect((await server.callTool("zettelkasten_search", { query: "RAFT" })).text).toBe("- b: Raft\n- a: Consensus");
  expect((await server.callTool("zettelkasten_read", { note: "b" })).text).toContain("log replication");
});

test.each(["../secret", "missing", "", ".hidden"])("the name %p reaches no file", async (name) => {
  await writeFile(join(folder, ".hidden.md"), "private");
  expect((await server.callTool("zettelkasten_read", { note: name })).isError).toBe(true);
  expect((await route("/zettelkasten/delete", { name })).status).toBe(404);
});

test("a deleted note is gone from disk", async () => {
  await writeFile(join(folder, "a.md"), "text");
  expect((await route("/zettelkasten/delete", { name: "a" })).status).toBe(200);
  expect(await readdir(folder)).toEqual([]);
});

test("the user edits a note with its header; a broken header or a note changed meanwhile is refused", async () => {
  await writeFile(join(folder, "raft.md"), "---\ntitle: Raft\nunread: true\n---\n\nOld text\n");
  const read = async () => (await route("/zettelkasten/note?name=raft")).body as { source: string };
  const { source } = await read();
  expect(source).toStartWith("---\ntitle: Raft");

  const edited = "---\ntitle: Raft consensus\ntags: [sync, logs]\ncreated: 2026-01-01\n---\n\nNew";
  expect((await route("/zettelkasten/edit", { name: "raft", source: edited, replaced: source })).status).toBe(200);
  expect(await read()).toMatchObject({ title: "Raft consensus", tags: ["sync", "logs"], created: "2026-01-01", isUnread: false, body: "New", length: 3, source: `${edited}\n` });

  expect((await route("/zettelkasten/edit", { name: "raft", source: "late", replaced: source })).status).toBe(409);
  expect((await route("/zettelkasten/edit", { name: "raft", source: "---\ntitle: [a\n---\ntext", replaced: `${edited}\n` })).status).toBe(400);
  expect((await read()).source).toBe(`${edited}\n`);
});
