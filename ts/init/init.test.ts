import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { Log, line, record, text } from "memory-store";
import { IN_REPOSITORY_STORE_DIRECTORY, repoStoreName } from "../git.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "../module-map/test-support.ts";
import { readNote, readNoteVersions } from "../notes/read.ts";
import { writeNote } from "../notes/write.ts";
import { readPage, writeOverview } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import type { Author } from "../types.ts";
import { AGENTS_BLOCK_END, AGENTS_BLOCK_START } from "./agents-block.ts";
import { init, undo } from "./init.ts";

afterEach(cleanUpTestWorld);

const coder: Author = { role: "coder", id: "c-1" };
const scout: Author = { role: "scout", id: "s-2" };
const AGENTS_TEXT = "# Agents\n\nOwn rules.\n";
const FOREIGN_ENTRY = "plans/plan.jsonl";
const MEMORY_STORE_MARKER = ".memory_store";
const OUTSIDE_LOCK_FILE = "notes/ts/a.ts.lock";

/** The record the pinned factory wrote to the single `overviews.jsonl` of a legacy store. */
const legacyOverviewVersion = record("overview", {
  describe: "One version of the overview of a directory",
  fields: { directory: line(), text: text(), author_role: line(), author_id: line(), baseline: text() },
});

interface World {
  repository: string;
  root: string;
  /** The outside store's directory. */
  outside: string;
}

/** A committed repository without a store. */
async function createWorld(): Promise<World> {
  const repository = createRepository();
  writeRepositoryFile(repository, "README.md", "# Readme\n");
  writeRepositoryFile(repository, "ts/a.ts", "/** Alpha module. */\nexport const a = 1;\n");
  commitAll(repository, "initial");
  const root = createTemporaryDirectory();
  return { repository, root, outside: join(root, await repoStoreName(repository)) };
}

async function writeTestNote(world: World, summary: string, author: Author): Promise<void> {
  const { contentHash } = await readNote(world.repository, "ts/a.ts", { root: world.root });
  await writeNote({ repositoryDir: world.repository, root: world.root, path: "ts/a.ts", contentHash: contentHash!, author, summary, description: "", consumes: [], provides: [] });
}

/**
 * createWorld with an outside store holding a legacy overview of `ts`, overviews of the root and `ts` in their own
 * logs, two note versions of ts/a.ts, a lock file, a foreign entry and memory-store's marker; plus an untracked AGENTS.md.
 */
async function createStoredWorld(): Promise<World> {
  const world = await createWorld();
  const legacyLog = new Log(legacyOverviewVersion, join(world.outside, "overviews.jsonl"), {});
  const baseline = JSON.stringify({ files: {}, children: {} });
  const legacy = await legacyLog.add({ directory: "ts", text: "Legacy sources.", author_role: coder.role, author_id: coder.id, baseline }, "coder:c-1");
  const options = { repositoryDir: world.repository, root: world.root, store: await repoStoreName(world.repository) };
  await writeOverview({ ...options, directory: "", base: null, author: coder, text: "The root." });
  await writeOverview({ ...options, directory: "ts", base: legacy.id, author: scout, text: "The sources." });
  await writeTestNote(world, "Alpha v1.", coder);
  await writeTestNote(world, "Alpha v2.", scout);
  writeFileAt(join(world.outside, OUTSIDE_LOCK_FILE), "lock");
  writeFileAt(join(world.outside, FOREIGN_ENTRY), "{}\n");
  writeRepositoryFile(world.repository, "AGENTS.md", AGENTS_TEXT);
  return world;
}

function writeFileAt(path: string, content: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}

/** What the API answers about the stored versions. */
async function readStoredVersions(world: World): Promise<unknown> {
  const options = { root: world.root, store: await repoStoreName(world.repository) };
  return {
    rootPage: await readPage(world.repository, "", options),
    tsPage: await readPage(world.repository, "ts", options),
    note: await readNote(world.repository, "ts/a.ts", options),
    noteVersions: await readNoteVersions(world.repository, "ts/a.ts", options),
  };
}

/** Every file under `directory` (without .git) with its bytes. */
function filesWithContent(directory: string): Record<string, string> {
  if (!existsSync(directory)) return {};
  const entries = readdirSync(directory, { recursive: true, withFileTypes: true });
  const files = entries.filter((entry) => entry.isFile());
  const paths = files.map((entry) => relative(directory, join(entry.parentPath, entry.name))).filter((path) => !path.startsWith(".git/"));
  return Object.fromEntries(paths.sort().map((path) => [path, readFileSync(join(directory, path), "utf8")]));
}

const snapshotOf = (world: World): unknown => ({ repository: filesWithContent(world.repository), root: filesWithContent(world.root) });

const storeDirectoryOf = (world: World): string => join(world.repository, IN_REPOSITORY_STORE_DIRECTORY);

/** Git's view of the checkout: HEAD, the index, changes of tracked files. */
function gitState(repository: string): string[] {
  return [git(repository, "rev-parse", "HEAD"), git(repository, "ls-files", "--stage"), git(repository, "diff")];
}

describe("init", () => {
  test("moves every version into the checkout: the reads answer the same", async () => {
    const world = await createStoredWorld();
    const before = await readStoredVersions(world);

    expect((await init(world.repository, { root: world.root })).length).toBeGreaterThan(0);

    expect(await readStoredVersions(world)).toEqual(before);
    const store = await resolveStore(world.repository);
    expect(store.inRepository).toBe(true);
    expect(store.directory).toBe(storeDirectoryOf(world));
    expect(Object.keys(filesWithContent(store.directory))).toEqual([
      ".gitignore",
      "notes/ts/a.ts.jsonl",
      "overviews.jsonl",
      "overviews/.root.jsonl",
      "overviews/ts.jsonl",
    ]);
    expect(Object.keys(filesWithContent(world.outside))).toEqual([MEMORY_STORE_MARKER, FOREIGN_ENTRY]);
  });

  test("changes no git state, adds only .repo-map/ and AGENTS.md, and git ignores what is no log", async () => {
    const world = await createStoredWorld();
    git(world.repository, "rm", "-q", "--cached", "--ignore-unmatch", "AGENTS.md");
    const before = gitState(world.repository);

    await init(world.repository, { root: world.root });
    writeFileAt(join(storeDirectoryOf(world), "notes/ts/a.ts.lock"), "lock");

    expect(gitState(world.repository)).toEqual(before);
    const untrackedFiles = git(world.repository, "ls-files", "--others", "--exclude-standard").split("\n");
    expect(untrackedFiles).toEqual([
      ".repo-map/.gitignore",
      ".repo-map/notes/ts/a.ts.jsonl",
      ".repo-map/overviews.jsonl",
      ".repo-map/overviews/.root.jsonl",
      ".repo-map/overviews/ts.jsonl",
      "AGENTS.md",
    ]);
    const agentsText = readFileSync(join(world.repository, "AGENTS.md"), "utf8");
    expect(agentsText.startsWith(AGENTS_TEXT)).toBe(true);
    expect(agentsText).toContain(AGENTS_BLOCK_START);
  });

  test("a second run answers no change and changes no byte", async () => {
    const world = await createStoredWorld();
    await init(world.repository, { root: world.root });
    const before = snapshotOf(world);

    expect(await init(world.repository, { root: world.root })).toEqual([]);
    expect(snapshotOf(world)).toEqual(before);
  });

  test("malformed markers reject the run with nothing moved and nothing written", async () => {
    const world = await createStoredWorld();
    writeRepositoryFile(world.repository, "AGENTS.md", `${AGENTS_BLOCK_END}\n${AGENTS_TEXT}`);
    const before = snapshotOf(world);

    await expect(init(world.repository, { root: world.root })).rejects.toThrow();
    expect(snapshotOf(world)).toEqual(before);
  });

  test("without an outside store: the ignore file only, and a new AGENTS.md with the block", async () => {
    const world = await createWorld();

    await init(world.repository, { root: world.root });

    expect(Object.keys(filesWithContent(storeDirectoryOf(world)))).toEqual([".gitignore"]);
    expect(readFileSync(join(world.repository, "AGENTS.md"), "utf8").startsWith(AGENTS_BLOCK_START)).toBe(true);
    expect(existsSync(world.outside)).toBe(false);
  });
});

describe("undo", () => {
  test("restores the outside store, removes .repo-map/ and the block it added", async () => {
    const world = await createStoredWorld();
    const before = await readStoredVersions(world);
    await init(world.repository, { root: world.root });

    expect((await undo(world.repository, { root: world.root })).length).toBeGreaterThan(0);

    expect(await readStoredVersions(world)).toEqual(before);
    expect((await resolveStore(world.repository, { root: world.root })).directory).toBe(world.outside);
    expect(existsSync(storeDirectoryOf(world))).toBe(false);
    expect(readFileSync(join(world.repository, "AGENTS.md"), "utf8")).toBe(AGENTS_TEXT);
    expect(await undo(world.repository, { root: world.root })).toEqual([]);
  });

  test("deletes an AGENTS.md init created", async () => {
    const world = await createWorld();
    await init(world.repository, { root: world.root });

    await undo(world.repository, { root: world.root });

    expect(existsSync(join(world.repository, "AGENTS.md"))).toBe(false);
  });

  test("is refused with nothing changed when the outside store holds repo-map's files", async () => {
    const world = await createStoredWorld();
    await init(world.repository, { root: world.root });
    writeFileAt(join(world.outside, "notes/README.md.jsonl"), "");
    const before = snapshotOf(world);

    await expect(undo(world.repository, { root: world.root })).rejects.toThrow(world.outside);
    expect(snapshotOf(world)).toEqual(before);
  });
});
