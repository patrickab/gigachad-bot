/** The map tools (`map-tools.ts`) registered on a stand-in Pi, against a real git repo and memory-store under the case's root. */
import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { headCommit, readDirectories, readNote } from "memory-store/repo-map";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { git } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { snapshotCommit } from "../base/git.ts";
import { readMapUse } from "../agents/map-use.ts";
import { runCommand } from "../base/run.ts";
import { writtenLog } from "../agents/scouts.ts";
import { mapToolContext, type MapAgent, type MapToolContext } from "../actions/map-tools.ts";
import { registerMapTools, registerSupervisorMapRead } from "./map-tools.ts";

useCoreFixture();

const PLAN = "repo/plan";
const storeRoot = () => join(caseDir, "stores");
const CODER: MapAgent = { role: "coder", author: { role: "coder", id: "task-1" }, plan: PLAN, session: "session-1" };

type Result = { isError?: boolean; content: { text: string }[]; details?: { version?: string } };
type Tool = { execute: (id: string, params: unknown, signal?: undefined, onUpdate?: undefined, ctx?: ExtensionContext) => Promise<Result> };

/** `map_read` and `map_write` over `context`. */
function mapTools(context: MapToolContext): { read: (params: unknown) => Promise<Result>; write: (params: unknown) => Promise<Result> } {
  const registered = new Map<string, Tool>();
  const pi = { registerTool: (tool: Tool & { name: string }) => registered.set(tool.name, tool) };
  registerMapTools(pi as unknown as ExtensionAPI, ["map_read", "map_write"], async () => context);
  return { read: (params) => registered.get("map_read")!.execute("call", params), write: (params) => registered.get("map_write")!.execute("call", params) };
}

/** A repository with `src/a.ts`; the plan's store folder exists, so map-use lines are recorded. */
function repoWithSource(): string {
  const repo = makeRepo();
  mkdirSync(join(repo, "src"));
  writeFileSync(join(repo, "src/a.ts"), "/** A-HEADER */\nexport const a = 1;\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "src");
  mkdirSync(join(storeRoot(), PLAN), { recursive: true });
  return repo;
}

/** The recorded reads of `plan`: what each showed. */
const readsOf = async (plan: string | null) =>
  (await readMapUse(plan)).flatMap((use) => (use.kind === "read" ? [[use.target, use.path, use.level, use.state]] : []));

/** The overview `directory` shows in the commit at HEAD; null without one. */
async function overviewAtHead(repo: string, directory: string) {
  const { directories } = await readDirectories(repo, { store: "repo", commit: await headCommit(repo) });
  return directories.find((candidate) => candidate.path === directory)!.overview;
}

const SRC_OVERVIEW = { summary: "SRC-SUMMARY", description: "SRC-DESCRIPTION" };

test("map_read answers the index, with files on request, which alone is recorded", async () => {
  const repo = repoWithSource();
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  await tools.write({ directory: "src", ...SRC_OVERVIEW });

  const index = (await tools.read({})).content[0].text;
  expect(index).toContain("SRC-SUMMARY");
  expect(index).not.toContain("a.ts");
  expect((await tools.read({ files: true })).content[0].text).toContain("a.ts");
  expect(await readsOf(PLAN)).toEqual([["directory", "", "short", "none"]]);
});

test("each folder, file, usage and index read is recorded once with its level and the reader's session and run, an unknown path is not", async () => {
  const repo = repoWithSource();
  mkdirSync(join(repo, "test"));
  writeFileSync(join(repo, "test/d.test.ts"), "/** D-HEADER */\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "test");
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  await tools.write({ directory: "src", ...SRC_OVERVIEW });

  await tools.read({ directories: ["src"], detail: "full" });
  await tools.read({ files: ["src/a.ts", "src/missing.ts", "test/d.test.ts"], detail: "reduced" });
  await tools.read({ files: ["src/a.ts", "src/missing.ts"], detail: "usage" });
  await tools.read({ directories: ["src"], files: true });
  await tools.read({ directories: ["src"], files: false });
  await tools.read({ directories: ["test"], files: true });

  expect(await readsOf(PLAN)).toEqual([
    ["directory", "src", "full", "current"],
    ["file", "src/a.ts", "reduced", "current"],
    ["file", "test/d.test.ts", "reduced", null],
    ["file", "src/a.ts", "usage", null],
    ["directory", "src", "short", "current"],
    ["directory", "test", "full", null],
  ]);
  const reads = (await readMapUse(PLAN)).filter((use) => use.kind === "read");
  for (const read of reads) expect(read).toMatchObject({ role: "coder", session: "session-1", run: "task-1" });
});

test("a supervisor's read is recorded with its session, outside every plan", async () => {
  const repo = repoWithSource();
  let tool: Tool | undefined;
  registerSupervisorMapRead({ registerTool: (registered: Tool) => void (tool = registered) } as unknown as ExtensionAPI);
  const ctx = { cwd: repo, sessionManager: { getSessionId: () => "supervisor-1" } } as unknown as ExtensionContext;

  expect((await tool!.execute("call", { files: ["src/a.ts"], detail: "full" }, undefined, undefined, ctx)).isError).toBeUndefined();

  const [read, ...others] = await readMapUse(null);
  expect(read).toMatchObject({ kind: "read", role: "supervisor", session: "supervisor-1", run: "", target: "file", path: "src/a.ts", level: "full" });
  expect(others).toEqual([]);
});

test("map_read with detail usage answers users and tests of the files at the context's commit, and only for files", async () => {
  const repo = repoWithSource();
  writeFileSync(join(repo, "src/use.ts"), 'import { a } from "./a.ts";\nvoid a;\n');
  writeFileSync(join(repo, "src/a.test.ts"), 'import { a } from "./a.ts";\nvoid a;\n');
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "users");
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  writeFileSync(join(repo, "src/later.ts"), 'import { a } from "./a.ts";\nvoid a;\n');

  const usage = (await tools.read({ files: ["src/a.ts"], detail: "usage" })).content[0].text;
  for (const user of ["src/use.ts", "src/a.test.ts"]) expect(usage).toContain(user);
  expect(usage).not.toContain("src/later.ts");
  // The full view keeps its own `Imported by` of mapped files; users per export and tests are the usage's alone
  const full = (await tools.read({ files: ["src/a.ts"], detail: "full" })).content[0].text;
  for (const usageOnly of ["src/a.test.ts", "production:"]) expect(full).not.toContain(usageOnly);

  for (const params of [{ directories: ["src"] }, { directories: ["src"], files: ["src/a.ts"] }, { directories: ["src"], files: true }, { files: true }, {}]) {
    expect((await tools.read({ ...params, detail: "usage" })).isError).toBe(true);
  }
});

test("map_read of one directory with `files` answers the index of everything below it", async () => {
  const repo = repoWithSource();
  mkdirSync(join(repo, "src/pi"));
  mkdirSync(join(repo, "lib"));
  writeFileSync(join(repo, "src/pi/b.ts"), "/** B-HEADER */\n");
  writeFileSync(join(repo, "lib/c.ts"), "/** C-HEADER */\n");
  mkdirSync(join(repo, "test"));
  writeFileSync(join(repo, "test/helper.ts"), "/** HELPER-HEADER */\n");
  writeFileSync(join(repo, "test/d.test.ts"), "/** D-HEADER */\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "nested");
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  const textOf = async (params: unknown) => (await tools.read(params)).content[0].text;

  const directoriesOnly = await textOf({ directories: ["src/"], files: false });
  expect(directoriesOnly).toContain("src/");
  expect(directoriesOnly).toContain("pi/");
  for (const absent of ["lib/", "a.ts", "b.ts"]) expect(directoriesOnly).not.toContain(absent);

  const withFiles = await textOf({ directories: ["src"], files: true });
  for (const present of ["a.ts", "b.ts"]) expect(withFiles).toContain(present);
  expect(withFiles).not.toContain("c.ts");

  // The index leaves test directories out: their own view answers
  expect(await textOf({ directories: ["test"], files: true })).toContain("d.test.ts");
  const helpersOnly = await textOf({ directories: ["test"], files: false });
  expect(helpersOnly).toContain("helper.ts");
  expect(helpersOnly).not.toContain("d.test.ts");

  expect(await textOf({ directories: ["missing"], files: true })).toContain("unknown");
  expect(await textOf({ directories: [""], files: true })).toBe(await textOf({ files: true }));
  expect(await textOf({ directories: [""], files: false })).toBe(await textOf({}));
});

test("a structured overview is written, read in full, confirmed, and refused on an old base with the present one", async () => {
  const repo = repoWithSource();
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));

  const first = await tools.write({
    directory: "src/",
    ...SRC_OVERVIEW,
    boundaries: ["SRC-BOUNDARY"],
    whereToChange: [{ change: "SRC-CHANGE", paths: ["src/a.ts"] }],
  });
  expect(first.isError).toBeUndefined();
  const firstVersion = first.details!.version!;
  const view = (await tools.read({ directories: ["src"], detail: "full" })).content[0].text;
  for (const part of [firstVersion, "SRC-DESCRIPTION", "SRC-BOUNDARY", "SRC-CHANGE", "A-HEADER"]) expect(view).toContain(part);

  const confirmed = await tools.write({ directory: "src", base: firstVersion });
  expect(confirmed.isError).toBeUndefined();
  const refused = await tools.write({ directory: "src", base: firstVersion, summary: "LATE", description: "LATE" });
  expect(refused.isError).toBe(true);
  for (const part of [confirmed.details!.version!, "SRC-SUMMARY", "SRC-DESCRIPTION"]) expect(refused.content[0].text).toContain(part);
  const overview = await overviewAtHead(repo, "src");
  expect(overview).toMatchObject({ version: confirmed.details!.version, parts: { summary: "SRC-SUMMARY", boundaries: ["SRC-BOUNDARY"] } });

  const writes = (await readMapUse(PLAN)).flatMap((use) => (use.kind === "write" ? [use.outcome] : []));
  expect(writes).toEqual(["replace", "confirm", "refused"]);
});

test("a directories list logs one read per found directory and answers an unknown one as unknown", async () => {
  const repo = repoWithSource();
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  await tools.write({ directory: "src", ...SRC_OVERVIEW });

  const views = (await tools.read({ directories: ["src", "missing", ""], detail: "reduced" })).content[0].text;
  expect(views).toContain("SRC-DESCRIPTION");
  expect(views).toContain("unknown");
  expect(views).not.toContain("A-HEADER");

  expect(await readsOf(PLAN)).toEqual([
    ["directory", "src", "reduced", "current"],
    ["directory", "", "reduced", "none"],
  ]);
});

test("a coder's overview of its uncommitted change is current once the same content is committed", async () => {
  const repo = repoWithSource();
  writeFileSync(join(repo, "src/b.ts"), "/** B-HEADER */\nexport const b = 2;\n");
  const snapshot = await snapshotCommit(runCommand, repo, "snapshot");
  const tools = mapTools(await mapToolContext(repo, snapshot, CODER));

  expect((await tools.write({ directory: "src", ...SRC_OVERVIEW })).isError).toBeUndefined();
  const staleAtHead = (await overviewAtHead(repo, "src"))!;
  expect(staleAtHead.stale).toEqual([{ kind: "file_removed", path: "src/b.ts" }]);

  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "b");
  expect((await overviewAtHead(repo, "src"))!.stale).toEqual([]);
});

test("a scout's write outside its writes is refused and writes nothing; an accepted one lands in its written log", async () => {
  const repo = repoWithSource();
  const scoutDir = join(caseDir, "scout");
  mkdirSync(scoutDir);
  const scout: MapAgent = { role: "scout", author: { role: "scout", id: "scout-1" }, plan: PLAN, session: "" };
  const tools = mapTools({ ...(await mapToolContext(repo, await headCommit(repo), scout)), writes: ["src"], scoutDir });

  const outside = await tools.write({ directory: "", summary: "ROOT", description: "ROOT" });
  expect(outside.isError).toBe(true);
  expect(await overviewAtHead(repo, "")).toBeNull();
  expect((await tools.write({ directory: "./src", ...SRC_OVERVIEW })).isError).toBeUndefined();

  expect((await writtenLog(scoutDir).state()).map((item) => item.path)).toEqual(["src"]);
  expect((await readMapUse(PLAN)).map((use) => use.kind === "write" && [use.role, use.author, use.directory, use.outcome])).toEqual([
    ["scout", "scout-1", "", "refused"],
    ["scout", "scout-1", "src", "replace"],
  ]);
});

const NOTE = { summary: "Exports a", description: "Holds the constant a.", consumes: [], provides: ["a"] };

/** The content hash `map_read` shows for `file`. */
async function contentHashRead(tools: ReturnType<typeof mapTools>, file: string): Promise<string> {
  const note = (await tools.read({ files: [file], detail: "full" })).content[0].text;
  return note.match(/Content hash: `([^`]+)`/)![1]!;
}

const noteUses = async () => (await readMapUse(PLAN)).flatMap((use) => (use.kind === "note" ? [[use.author, use.path, use.outcome]] : []));

test("a note written with the hash map_read gave is stored under the context's author; another hash is refused and writes nothing", async () => {
  const repo = repoWithSource();
  writeFileSync(join(repo, "src/b.ts"), "/** B-HEADER */\nexport const b = 2;\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "b");
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));

  const refused = await tools.write({ file: "src/b.ts", contentHash: "0".repeat(64), ...NOTE });
  expect(refused.isError).toBe(true);
  expect((await readNote(repo, "src/b.ts", { store: "repo" })).note).toBeNull();

  const written = await tools.write({ file: "src/a.ts", contentHash: await contentHashRead(tools, "src/a.ts"), ...NOTE });
  expect(written.isError).toBeUndefined();
  expect((await readNote(repo, "src/a.ts", { store: "repo" })).note).toMatchObject({ summary: NOTE.summary, author: CODER.author });

  expect(await noteUses()).toEqual([
    ["task-1", "src/b.ts", "refused"],
    ["task-1", "src/a.ts", "write"],
  ]);
});

test("a confirm of several paths logs one line per path", async () => {
  const repo = repoWithSource();
  writeFileSync(join(repo, "src/b.ts"), "/** B-HEADER */\nexport const b = 2;\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "b");
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  for (const file of ["src/a.ts", "src/b.ts"]) await tools.write({ file, contentHash: await contentHashRead(tools, file), ...NOTE });

  expect((await tools.write({ confirm: ["src/a.ts", "src/b.ts"] })).isError).toBeUndefined();
  expect((await noteUses()).slice(2)).toEqual([
    ["task-1", "src/a.ts", "confirm"],
    ["task-1", "src/b.ts", "confirm"],
  ]);
});

test("a scout with empty writes may write a note but not an overview", async () => {
  const repo = repoWithSource();
  const scoutDir = join(caseDir, "scout");
  mkdirSync(scoutDir);
  const scout: MapAgent = { role: "scout", author: { role: "scout", id: "scout-1" }, plan: PLAN, session: "" };
  const tools = mapTools({ ...(await mapToolContext(repo, await headCommit(repo), scout)), writes: [], scoutDir });

  expect((await tools.write({ directory: "src", ...SRC_OVERVIEW })).isError).toBe(true);
  expect((await tools.write({ file: "src/a.ts", contentHash: await contentHashRead(tools, "src/a.ts"), ...NOTE })).isError).toBeUndefined();

  expect((await readNote(repo, "src/a.ts", { store: "repo" })).note).toMatchObject({ author: scout.author });
  expect((await writtenLog(scoutDir).state()).map((item) => item.path)).toEqual(["src/a.ts"]);
});

test("a files list answers an unknown file as unknown beside the found ones; a note's entry line is stored and shown", async () => {
  const repo = repoWithSource();
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  const written = await tools.write({ file: "src/a.ts", contentHash: await contentHashRead(tools, "src/a.ts"), ...NOTE, entry: "A-ENTRY" });
  expect(written.isError).toBeUndefined();
  expect((await readNote(repo, "src/a.ts", { store: "repo" })).note).toMatchObject({ entry: "A-ENTRY" });

  const views = (await tools.read({ files: ["src/a.ts", "src/missing.ts"], detail: "reduced" })).content[0].text;
  expect(views).toContain("A-ENTRY");
  expect(views).toContain("unknown");
  expect(views).not.toContain("Content hash");
});

/** A repository with `src/a.ts` and `src/f0.ts` … `src/f{count - 1}.ts`, committed. */
function repoWithFiles(count: number): string {
  const repo = repoWithSource();
  for (let index = 0; index < count; index++) writeFileSync(join(repo, `src/f${index}.ts`), `/** F${index} */\nexport const f${index} = ${index};\n`);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "files");
  return repo;
}

type BatchDetails = { written: { path: string; version: string }[]; refused: { path: string; reason: string }[] };

test("a batch writes each note on its own: a wrong hash refuses only its entry", async () => {
  const repo = repoWithFiles(2);
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  const notes = [
    { file: "src/f0.ts", contentHash: await contentHashRead(tools, "src/f0.ts"), ...NOTE },
    { file: "src/f1.ts", contentHash: "0".repeat(64), ...NOTE },
    { file: "src/a.ts", contentHash: await contentHashRead(tools, "src/a.ts"), ...NOTE },
  ];

  const answer = await tools.write({ notes });
  expect(answer.isError).toBeUndefined();
  const details = answer.details as unknown as BatchDetails;
  expect(details.written.map((entry) => entry.path)).toEqual(["src/f0.ts", "src/a.ts"]);
  expect(details.refused.map((entry) => entry.path)).toEqual(["src/f1.ts"]);
  expect(details.refused[0]!.reason).not.toBe("");
  const [first, last] = details.written;
  expect(answer.content[0].text.split("\n")).toEqual([
    "written 2, refused 1",
    `src/f0.ts: written, version ${first!.version}`,
    `src/f1.ts: refused: ${details.refused[0]!.reason}`,
    `src/a.ts: written, version ${last!.version}`,
  ]);
  expect((await readNote(repo, "src/f1.ts", { store: "repo" })).note).toBeNull();
  expect((await readNote(repo, "src/a.ts", { store: "repo" })).note).toMatchObject({ summary: NOTE.summary, author: CODER.author });
  expect(await noteUses()).toEqual([
    ["task-1", "src/f0.ts", "write"],
    ["task-1", "src/f1.ts", "refused"],
    ["task-1", "src/a.ts", "write"],
  ]);
});

test("a batch whose shared read fails records every note as refused", async () => {
  const repo = repoWithFiles(1);
  const context = await mapToolContext(repo, await headCommit(repo), CODER);
  const tools = mapTools({ ...context, cwd: join(caseDir, "missing") });
  const notes = ["src/f0.ts", "src/a.ts"].map((file) => ({ file, contentHash: "0".repeat(64), ...NOTE }));

  expect((await tools.write({ notes })).isError).toBe(true);
  expect(await noteUses()).toEqual([
    ["task-1", "src/f0.ts", "refused"],
    ["task-1", "src/a.ts", "refused"],
  ]);
});

test("a scout's batch adds each written path to its written log", async () => {
  const repo = repoWithFiles(1);
  const scoutDir = join(caseDir, "scout");
  mkdirSync(scoutDir);
  const scout: MapAgent = { role: "scout", author: { role: "scout", id: "scout-1" }, plan: PLAN, session: "" };
  const tools = mapTools({ ...(await mapToolContext(repo, await headCommit(repo), scout)), writes: [], scoutDir });
  const notes = await Promise.all(["src/a.ts", "src/f0.ts"].map(async (file) => ({ file, contentHash: await contentHashRead(tools, file), ...NOTE })));

  expect((await tools.write({ notes })).isError).toBeUndefined();
  expect((await writtenLog(scoutDir).state()).map((item) => item.path)).toEqual(["src/a.ts", "src/f0.ts"]);
});

test("a batch that is empty, too long, names a file twice or mixes modes is refused and writes nothing", async () => {
  const repo = repoWithSource();
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  const note = { file: "src/a.ts", contentHash: await contentHashRead(tools, "src/a.ts"), ...NOTE };
  const refusedCalls = [
    { notes: [] },
    { notes: Array.from({ length: 151 }, (_, index) => ({ ...note, file: `src/x${index}.ts` })) },
    { notes: [note, note] },
    { notes: [note], confirm: ["src/a.ts"] },
  ];

  for (const params of refusedCalls) expect((await tools.write(params)).isError).toBe(true);
  expect((await readNote(repo, "src/a.ts", { store: "repo" })).note).toBeNull();
  expect(await noteUses()).toEqual([]);
});

test("a long map_read answer states its size, its parts and its largest views at its start, holds every line and is logged once per view", async () => {
  const repo = repoWithSource();
  const names = Array.from({ length: 400 }, (_, index) => `file-with-a-rather-long-name-to-fill-the-answer-${index}.ts`);
  for (const name of names) writeFileSync(join(repo, "src", name), "export const a = 1;\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "many");
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));

  const params = { directories: ["", "src"], detail: "full" };
  const first = (await tools.read(params)).content[0].text;
  const [, kilobytes, stated] = /^\[The whole answer: (\d+) KB in (\d+) parts\. Largest: src \(\d+ KB\), the root \(\d+ KB\)\.\]\n/.exec(first)!;
  const count = Number(stated);
  expect(first).toContain(`[Part 1 of ${count}. Not shown yet`);
  const parts = [first];
  for (let part = 2; part <= count; part++) parts.push((await tools.read({ ...params, part })).content[0].text);
  const beyond = await tools.read({ ...params, part: count + 1 });
  const readBytes = parts.reduce((total, text) => total + Buffer.byteLength(text), 0);
  expect(Math.abs(readBytes / 1_000 - Number(kilobytes))).toBeLessThan(count);

  for (const text of parts) expect(Buffer.byteLength(text)).toBeLessThanOrEqual(18_000);
  for (const name of names) expect(parts.join("\n")).toContain(name);
  expect(beyond.isError).toBe(true);
  expect(beyond.content[0].text).toContain(`this answer has ${count} parts`);
  expect((await readMapUse(PLAN)).filter((use) => use.kind === "read")).toHaveLength(2);
});

const idOf = (directory: string, length = 12): string => createHash("sha256").update(directory).digest("hex").slice(0, length);

test("folders and files are read in one call at its one level, and views without a level are refused", async () => {
  const repo = repoWithSource();
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  await tools.write({ directory: "src", ...SRC_OVERVIEW });

  const views = (await tools.read({ directories: ["src"], files: ["src/a.ts"], detail: "reduced" })).content[0].text;
  for (const part of ["SRC-DESCRIPTION", "A-HEADER"]) expect(views).toContain(part);
  for (const params of [{ directories: ["src"] }, { files: ["src/a.ts"] }, { directories: ["src"], files: ["src/a.ts"] }]) {
    const refused = await tools.read(params);
    expect(refused.isError).toBe(true);
    for (const level of ["short", "reduced", "full"]) expect(refused.content[0].text).toContain(level);
  }

  expect(await readsOf(PLAN)).toEqual([
    ["directory", "src", "reduced", "current"],
    ["file", "src/a.ts", "reduced", "current"],
  ]);
});

test("a folder ID reads the folder, its file, a file's usage and the index below it as its path does; the log holds full paths", async () => {
  const repo = repoWithSource();
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));
  const id = idOf("src");
  const callsByAddress = (directory: string) => [
    { directories: [directory], detail: "reduced" },
    { files: [`${directory}/a.ts`], detail: "short" },
    { files: [`${directory}/a.ts`], detail: "usage" },
    { directories: [directory], files: true },
  ];

  const answersTo = async (calls: object[]) => {
    const answers: string[] = [];
    for (const params of calls) answers.push((await tools.read(params)).content[0].text);
    return answers;
  };
  const byId = await answersTo(callsByAddress(id));
  const readsById = await readsOf(PLAN);
  expect(byId).toEqual(await answersTo(callsByAddress("src")));
  expect(readsById).toEqual([
    ["directory", "src", "reduced", "none"],
    ["file", "src/a.ts", "short", "current"],
    ["file", "src/a.ts", "usage", null],
    ["directory", "src", "short", "none"],
  ]);
});

test("a moved, an ambiguous and an unknown address are answered with full paths beside the found ones", async () => {
  const repo = repoWithSource();
  mkdirSync(join(repo, "old"));
  writeFileSync(join(repo, "old/moved.ts"), "/** MOVED-HEADER */\nexport const moved = 1;\n");
  const directories = Array.from({ length: 17 }, (_, index) => `many-${index}`);
  for (const directory of directories) {
    mkdirSync(join(repo, directory));
    writeFileSync(join(repo, directory, "index.ts"), `export const name = "${directory}";\n`);
  }
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "folders");
  git(repo, "mv", "old", "new");
  git(repo, "commit", "--quiet", "-m", "move");
  // Of 17 folders two share the first of 16 hexadecimal digits
  const sharedDigit = directories.map((directory) => idOf(directory, 1)).find((digit, index, digits) => digits.indexOf(digit) !== index)!;
  const candidates = directories.filter((directory) => idOf(directory, 1) === sharedDigit);
  const tools = mapTools(await mapToolContext(repo, await headCommit(repo), CODER));

  const unresolved = [idOf("old"), sharedDigit, "missing"];
  const views = (await tools.read({ directories: [...unresolved, "src"], files: ["src/a.ts"], detail: "short" })).content[0].text;
  const entryOf = (text: string, address: string) => text.split(/^(?=# )/m).find((entry) => entry.startsWith(`# ${address} `));
  for (const directory of ["old/", "new/"]) expect(entryOf(views, idOf("old"))).toContain(directory);
  for (const candidate of candidates) expect(entryOf(views, sharedDigit)).toContain(`${candidate}/`);
  expect(entryOf(views, "missing")).toContain("unknown");
  expect(entryOf(views, "src/a.ts")).toContain("A-HEADER");

  const usage = (await tools.read({ files: [`${idOf("old")}/moved.ts`, "src/a.ts"], detail: "usage" })).content[0].text;
  expect(entryOf(usage, `${idOf("old")}/moved.ts`)).toContain("new/");
  expect(usage).toContain("# src/a.ts\n");
  expect((await tools.read({ directories: [idOf("old")], files: true })).content[0].text).toContain("new/");

  expect(await readsOf(PLAN)).toEqual([
    ["directory", "src", "short", "none"],
    ["file", "src/a.ts", "short", "current"],
    ["file", "src/a.ts", "usage", null],
  ]);
});
