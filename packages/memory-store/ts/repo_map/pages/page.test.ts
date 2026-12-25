/** Tests of ./page.ts on temporary git repositories: the page of a directory, its overview's writes, versions and stale reasons. */
import { afterEach, describe, expect, test } from "bun:test";
import { readdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { Log, line, record, text } from "../../index.ts";
import {
  cleanUpTestWorld,
  commitAll,
  createCommittedRepository,
  createTemporaryDirectory,
  git,
  writeRepositoryFile,
} from "../module-map/test-support.ts";
import { CACHE_DIRECTORY } from "../analysis/cache.ts";
import { MAX_LINE_CHARS } from "../module-map/module-lines.ts";
import {
  RepoMapError,
  type Author,
  type Overview,
  type OverviewPartsWrite,
  type OverviewWrite,
  type StaleReason,
  type WriteResult,
} from "../types.ts";
import { readNote } from "../notes/read.ts";
import type { FileNote } from "../notes/types.ts";
import { readDirectories } from "../notes/snapshot.ts";
import { writeNote } from "../notes/write.ts";
import { directoryContentsOf, readPage, writeOverview } from "./page.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";
const MAX_TEXT_CHARACTERS = 4_000;
const coder: Author = { role: "coder", id: "c-1" };
const scout: Author = { role: "scout", id: "s-2" };

/** A repository with sources, a child folder, tests and an ignored folder, plus an empty store root. */
interface World {
  repositoryDir: string;
  storeRoot: string;
  firstCommit: string;
}

function createWorld(): World {
  const { repositoryDir, commit: firstCommit } = createCommittedRepository({
    ".repomapignore": "ts/gen/\n",
    "ts/a.ts": "/** Alpha module. */\nexport const a = 1;\n",
    "ts/b.ts": "// Beta.\nexport const b = 2;\n",
    "ts/plain.ts": "export const plain = 3;\n",
    "ts/a.test.ts": "// Alpha tests.\n",
    "ts/tests/helper.ts": "// Helper.\n",
    "ts/gen/out.ts": "// Generated.\n",
    "ts/sub/c.ts": "/** Gamma. */\n",
  });
  return { repositoryDir, storeRoot: createTemporaryDirectory(), firstCommit };
}

function read(world: World, directory: string, commit?: string) {
  return readPage(world.repositoryDir, directory, { store: STORE, root: world.storeRoot, commit });
}

function write(world: World, request: Pick<OverviewWrite, "directory" | "base"> & Partial<OverviewWrite>): Promise<WriteResult> {
  return writeOverview({ repositoryDir: world.repositoryDir, store: STORE, root: world.storeRoot, author: coder, ...request });
}

function writtenOf(result: WriteResult): Overview {
  if (!result.ok) throw new Error(`expected a written overview, got stale_base with ${JSON.stringify(result.current)}`);
  return result.overview;
}

/** Write a first overview of `directory`; answer it. */
async function writeFirst(world: World, directory: string, text: string): Promise<Overview> {
  return writtenOf(await write(world, { directory, base: null, text }));
}

async function expectRepoMapError(promise: Promise<unknown>, code: RepoMapError["code"]): Promise<void> {
  const error = await promise.catch((caught: unknown) => caught);
  expect(error).toBeInstanceOf(RepoMapError);
  expect((error as RepoMapError).code).toBe(code);
}

describe("directoryContentsOf", () => {
  test("lists exactly the own files and direct child directories, in tree order", () => {
    const tree = {
      paths: [
        "README.md",
        "ts/",
        "ts/a.ts",
        "ts/sub/",
        "ts/sub/c.ts",
        "ts/sub/deep/",
        "ts/sub/deep/d.ts",
        "ts/subway/",
        "ts/subway/e.ts",
        "ts/z.ts",
      ],
      excluded: [],
    };
    const headers = new Map([["ts/a.ts", "Alpha."]]);

    const contentsOf = (directory: string) => {
      const { files, childPaths } = directoryContentsOf(tree, directory, headers);
      return { files: files.map((file) => file.path), childPaths };
    };

    expect(contentsOf("")).toEqual({ files: ["README.md"], childPaths: ["ts"] });
    expect(contentsOf("ts")).toEqual({ files: ["ts/a.ts", "ts/z.ts"], childPaths: ["ts/sub", "ts/subway"] });
    expect(contentsOf("ts/sub")).toEqual({ files: ["ts/sub/c.ts"], childPaths: ["ts/sub/deep"] });
    expect(contentsOf("ts/subway")).toEqual({ files: ["ts/subway/e.ts"], childPaths: [] });
    expect(contentsOf("ts/sub/deep/d.ts")).toEqual({ files: [], childPaths: [] });
    expect(directoryContentsOf(tree, "ts", headers).files[0]).toEqual({ path: "ts/a.ts", header: "Alpha." });
  });
});

describe("readPage", () => {
  test("shows the own files with the headers of the commit, the children and no tests, whatever the disk holds", async () => {
    const world = createWorld();
    writeRepositoryFile(world.repositoryDir, "ts/a.ts", "/** Alpha v2. */\n");
    const secondCommit = commitAll(world.repositoryDir, "second");
    writeRepositoryFile(world.repositoryDir, "ts/a.ts", "/** Alpha on disk. */\n");
    writeRepositoryFile(world.repositoryDir, "ts/disk-only.ts", "// Not committed.\n");

    const atFirst = await read(world, "ts", world.firstCommit);
    const atHead = await read(world, "ts");

    expect(atFirst).toEqual({
      directory: "ts",
      commit: world.firstCommit,
      overview: null,
      files: [
        { path: "ts/a.ts", header: "Alpha module." },
        { path: "ts/b.ts", header: "Beta." },
        { path: "ts/plain.ts", header: null },
      ],
      children: [{ path: "ts/sub", overviewLine: null }],
    });
    expect(atHead.commit).toBe(secondCommit);
    expect(atHead.files[0]).toEqual({ path: "ts/a.ts", header: "Alpha v2." });
  });

  test("the root page holds the root files and the top-level folders", async () => {
    const world = createWorld();
    const page = await read(world, "");
    expect(page.files).toEqual([{ path: ".repomapignore", header: null }]);
    expect(page.children).toEqual([{ path: "ts", overviewLine: null }]);
  });

  test("a child shows the first line of its overview", async () => {
    const world = createWorld();
    await writeFirst(world, "ts/sub", "Gamma folder.\nMore detail.");
    expect((await read(world, "ts")).children).toEqual([{ path: "ts/sub", overviewLine: "Gamma folder." }]);
  });

  test.each(["nope", "ts/tests", "ts/gen", "ts/a.ts", "./ts", "ts/"])("%p is no_such_directory", async (directory) => {
    const world = createWorld();
    await expectRepoMapError(read(world, directory), "no_such_directory");
  });

  test("a read leaves nothing in the store root but the checkout record and the parse cache", async () => {
    const world = createWorld();
    await read(world, "ts");
    const isParseCache = (path: string) => path.startsWith(join(STORE, CACHE_DIRECTORY));
    const entries = readdirSync(world.storeRoot, { recursive: true }).map(String).filter((path) => !isParseCache(path));
    expect(entries.sort()).toEqual([STORE, join(STORE, ".repo-map-checkout.json")]);
  });

  test("the overview of a removed directory shows neither as page nor as child line", async () => {
    const world = createWorld();
    await writeFirst(world, "ts/sub", "Gamma folder.");
    rmSync(join(world.repositoryDir, "ts/sub"), { recursive: true });
    commitAll(world.repositoryDir, "remove sub");

    expect((await read(world, "ts")).children).toEqual([]);
    await expectRepoMapError(read(world, "ts/sub"), "no_such_directory");
  });
});

/** A change to the repository after the overview of "ts" was written, and the reasons it gives. */
interface StalenessCase {
  name: string;
  before?: (world: World) => Promise<void>;
  change: (world: World) => Promise<void>;
  expected: StaleReason[];
}

const commitFile = (path: string, content: string) => async (world: World) => {
  writeRepositoryFile(world.repositoryDir, path, content);
  commitAll(world.repositoryDir, `write ${path}`);
};

const commitRemoval = (path: string) => async (world: World) => {
  rmSync(join(world.repositoryDir, path), { recursive: true });
  commitAll(world.repositoryDir, `remove ${path}`);
};

const writeSubOverview = async (world: World) => {
  await writeFirst(world, "ts/sub", "Gamma folder.");
};

const stalenessCases: StalenessCase[] = [
  { name: "a file came", change: commitFile("ts/new.ts", "// New.\n"), expected: [{ kind: "file_added", path: "ts/new.ts" }] },
  { name: "a file went", change: commitRemoval("ts/b.ts"), expected: [{ kind: "file_removed", path: "ts/b.ts" }] },
  {
    name: "a header changed",
    change: commitFile("ts/a.ts", "/** Alpha changed. */\nexport const a = 1;\n"),
    expected: [{ kind: "header_changed", path: "ts/a.ts" }],
  },
  { name: "a child directory came", change: commitFile("ts/more/x.ts", "// X.\n"), expected: [{ kind: "child_added", path: "ts/more" }] },
  { name: "a child directory went", change: commitRemoval("ts/sub"), expected: [{ kind: "child_removed", path: "ts/sub" }] },
  {
    name: "a child's text was first written",
    change: writeSubOverview,
    expected: [{ kind: "child_overview_replaced", path: "ts/sub" }],
  },
  {
    name: "a child's text changed",
    before: writeSubOverview,
    change: async (world) => {
      const child = (await read(world, "ts/sub")).overview as Overview;
      writtenOf(await write(world, { directory: "ts/sub", base: child.version, text: "Gamma, rewritten." }));
    },
    expected: [{ kind: "child_overview_replaced", path: "ts/sub" }],
  },
  {
    name: "only code below a header changed",
    change: commitFile("ts/a.ts", "/** Alpha module. */\nexport const a = 42;\n"),
    expected: [],
  },
  {
    name: "the commit was amended with the same content",
    change: async (world) => {
      git(world.repositoryDir, "commit", "-q", "--amend", "-m", "amended");
    },
    expected: [],
  },
  {
    name: "a child was confirmed",
    before: writeSubOverview,
    change: async (world) => {
      const child = (await read(world, "ts/sub")).overview as Overview;
      writtenOf(await write(world, { directory: "ts/sub", base: child.version, author: scout }));
    },
    expected: [],
  },
];

describe("writeOverview staleness", () => {
  test.each(stalenessCases)("$name", async ({ before, change, expected }) => {
    const world = createWorld();
    await before?.(world);
    const written = await writeFirst(world, "ts", "The sources.");
    expect(written.stale).toEqual([]);
    expect((await read(world, "ts")).overview?.stale).toEqual([]);

    await change(world);

    expect((await read(world, "ts")).overview?.stale).toEqual(expected);
  });
});

describe("writeOverview", () => {
  test("a confirm keeps the text, takes the new author and clears the reasons", async () => {
    const world = createWorld();
    const first = await writeFirst(world, "ts", "The sources.");
    await commitFile("ts/new.ts", "// New.\n")(world);

    const confirmed = writtenOf(await write(world, { directory: "ts", base: first.version, author: scout }));

    expect(confirmed).toMatchObject({ text: "The sources.", author: scout, stale: [] });
    expect(confirmed.version).not.toBe(first.version);
    expect((await read(world, "ts")).overview).toEqual(confirmed);
  });

  test("an older base answers stale_base with the newer text and stores nothing", async () => {
    const world = createWorld();
    const first = await writeFirst(world, "ts", "First.");
    const second = writtenOf(await write(world, { directory: "ts", base: first.version, text: "Second." }));

    const refused = await write(world, { directory: "ts", base: first.version, text: "Third." });

    expect(refused).toEqual({ ok: false, reason: "stale_base", current: second });
    expect((await read(world, "ts")).overview).toEqual(second);
  });

  test("of two first writes the second answers stale_base with the first text and stores nothing", async () => {
    const world = createWorld();
    const first = await writeFirst(world, "ts", "First.");

    const refused = await write(world, { directory: "ts", base: null, text: "Also first." });

    expect(refused).toEqual({ ok: false, reason: "stale_base", current: first });
    expect((await read(world, "ts")).overview).toEqual(first);
  });

  test("stores the text trimmed", async () => {
    const world = createWorld();
    expect((await writeFirst(world, "ts", "  The sources.\n\n")).text).toBe("The sources.");
  });

  const refusedWrites: { name: string; request: Partial<OverviewWrite>; code: RepoMapError["code"] }[] = [
    { name: "an empty text", request: { text: "  \n " }, code: "invalid_text" },
    { name: "an oversized text", request: { text: "x".repeat(MAX_TEXT_CHARACTERS + 1) }, code: "invalid_text" },
    { name: "an empty author role", request: { author: { role: " ", id: "c-1" } }, code: "invalid_author" },
    { name: "a two-line author id", request: { author: { role: "coder", id: "c\n1" } }, code: "invalid_author" },
    { name: "an unknown directory", request: { directory: "nope" }, code: "no_such_directory" },
    { name: "a confirm without overview", request: { text: undefined }, code: "no_overview" },
    { name: "a base without overview", request: { base: "v-unknown" }, code: "no_overview" },
  ];

  test.each(refusedWrites)("$name is refused and stores no overview", async ({ request, code }) => {
    const world = createWorld();
    await expectRepoMapError(write(world, { directory: "ts", base: null, text: "The sources.", ...request }), code);
    expect((await read(world, "ts")).overview).toBeNull();
  });

  test("a text of exactly the limit is stored", async () => {
    const world = createWorld();
    const text = "x".repeat(MAX_TEXT_CHARACTERS);
    expect((await writeFirst(world, "ts", text)).text).toBe(text);
  });
});

describe("the store of readPage and writeOverview", () => {
  test("a page shows an overview only the legacy log holds, and a write based on it becomes the page's overview", async () => {
    const world = createWorld();
    const legacyOverviewVersion = record("overview", {
      describe: "One version of the overview of a directory",
      fields: { directory: line(), text: text(), author_role: line(), author_id: line(), baseline: text() },
    });
    const legacyLogFile = join(world.storeRoot, STORE, "overviews.jsonl");
    const legacyBaseline = JSON.stringify({ files: {}, children: {} });
    const legacyItem = await new Log(legacyOverviewVersion, legacyLogFile, {}).add(
      { directory: "ts", text: "Legacy sources.", author_role: scout.role, author_id: scout.id, baseline: legacyBaseline },
      "scout:s-2",
    );
    const legacyLogText = readFileSync(legacyLogFile, "utf8");

    const legacyOverview = (await read(world, "ts")).overview;
    expect(legacyOverview).toMatchObject({ text: "Legacy sources.", version: legacyItem.id, author: scout, time: legacyItem.at });

    const rewritten = writtenOf(await write(world, { directory: "ts", base: legacyItem.id, text: "New sources." }));
    expect((await read(world, "ts")).overview).toEqual(rewritten);
    expect(rewritten.version).not.toBe(legacyItem.id);
    expect(readFileSync(legacyLogFile, "utf8")).toBe(legacyLogText);
  });
});

describe("the overview version of a tree", () => {
  const masterHeader = "/** Gamma. */\n";
  const branchHeader = "/** Gamma on the branch. */\n";

  /** "ts/sub" with an overview written for each of two headers of its file, the branch's last, and the commit of each. */
  async function createTwoBranchWorld() {
    const world = createWorld();
    const masterOverview = await writeFirst(world, "ts/sub", "Master text.");
    const branchCommit = commitWrite(world, "ts/sub/c.ts", branchHeader);
    const branchOverview = writtenOf(await write(world, { directory: "ts/sub", base: masterOverview.version, text: "Branch text." }));
    const masterCommit = commitWrite(world, "ts/sub/c.ts", masterHeader);
    return { world, masterOverview, masterCommit, branchOverview, branchCommit };
  }

  test("a page shows the newest version written for its tree, not stale, whichever was written last", async () => {
    const { world, masterOverview, masterCommit, branchOverview, branchCommit } = await createTwoBranchWorld();

    expect((await read(world, "ts/sub", masterCommit)).overview).toEqual({ ...masterOverview, stale: [] });
    expect((await read(world, "ts/sub", branchCommit)).overview).toEqual({ ...branchOverview, stale: [] });
  });

  test("a tree no version was written for shows the newest version, stale", async () => {
    const { world, branchOverview } = await createTwoBranchWorld();
    const otherCommit = commitWrite(world, "ts/sub/c.ts", "/** Neither. */\n");

    const { overview } = await read(world, "ts/sub", otherCommit);

    expect(overview).toEqual({ ...branchOverview, stale: [{ kind: "header_changed", path: "ts/sub/c.ts" }] });
  });

  test("ancestors follow the version chosen for the tree at every level, in pages and in the whole map", async () => {
    const { world, masterCommit, branchCommit } = await createTwoBranchWorld();
    const masterParent = writtenOf(await write(world, { directory: "ts", base: null, text: "Master parent.", commit: masterCommit }));
    const masterRoot = writtenOf(await write(world, { directory: "", base: null, text: "Master root.", commit: masterCommit }));

    const staleParent = (await read(world, "ts", branchCommit)).overview;
    expect(staleParent?.stale).toEqual([{ kind: "child_overview_replaced", path: "ts/sub" }]);

    const branchParent = writtenOf(await write(world, { directory: "ts", base: masterParent.version, text: "Branch parent.", commit: branchCommit }));
    const branchRoot = writtenOf(await write(world, { directory: "", base: masterRoot.version, text: "Branch root.", commit: branchCommit }));

    for (const [commit, root, parent] of [[masterCommit, masterRoot, masterParent], [branchCommit, branchRoot, branchParent]] as const) {
      expect((await read(world, "", commit)).overview).toEqual(root);
      expect((await read(world, "ts", commit)).overview).toEqual(parent);
      const { directories } = await readDirectories(world.repositoryDir, { store: STORE, root: world.storeRoot, commit });
      expect(directories.map(({ overview }) => overview?.version)).toEqual([root.version, parent.version, (await read(world, "ts/sub", commit)).overview?.version]);
    }
  });

  test("a confirm of the version this tree shows is accepted though another tree's is newer, and keeps its text", async () => {
    const { world, masterOverview, branchOverview, branchCommit } = await createTwoBranchWorld();

    const confirmed = writtenOf(await write(world, { directory: "ts/sub", base: masterOverview.version, author: scout }));

    expect(confirmed).toMatchObject({ text: "Master text.", author: scout, stale: [] });
    expect((await read(world, "ts/sub")).overview).toEqual(confirmed);
    expect((await read(world, "ts/sub", branchCommit)).overview).toEqual(branchOverview);
  });

  test("of concurrent writes on the version this tree shows exactly one is stored", async () => {
    const { world, masterOverview } = await createTwoBranchWorld();

    const texts = ["One.", "Two.", "Three."];
    const results = await Promise.all(texts.map((text) => write(world, { directory: "ts/sub", base: masterOverview.version, text })));

    expect(results.filter((result) => result.ok)).toHaveLength(1);
  });
});

/** Write `content` to `path` and commit it; answer the commit. */
function commitWrite(world: World, path: string, content: string): string {
  writeRepositoryFile(world.repositoryDir, path, content);
  return commitAll(world.repositoryDir, `write ${path}`);
}

/** Write a note on `path` against its content on disk; answer the stored note. */
async function writeNoteOn(world: World, path: string, summary: string): Promise<FileNote> {
  const storeOptions = { store: STORE, root: world.storeRoot };
  const { contentHash } = await readNote(world.repositoryDir, path, storeOptions);
  if (contentHash === null) throw new Error(`expected ${path} to have content`);
  await writeNote({ repositoryDir: world.repositoryDir, path, contentHash, author: coder, summary, description: "", consumes: [], provides: [], ...storeOptions });
  return (await readNote(world.repositoryDir, path, storeOptions)).note as FileNote;
}

describe("readPage with notes", () => {
  test("a noted file carries its note and its state at the page's commit, whatever the disk holds", async () => {
    const world = createWorld();
    const importingAlpha = "/** Alpha module. */\nimport { b } from \"./b.ts\";\nexport const a = b;\n";
    const notedCommit = commitWrite(world, "ts/a.ts", importingAlpha);
    const note = await writeNoteOn(world, "ts/a.ts", "Alpha re-exports beta.");
    const importChangedCommit = commitWrite(world, "ts/b.ts", "// Beta.\nexport const b = 3;\n");
    const fileChangedCommit = commitWrite(world, "ts/a.ts", `${importingAlpha}export const more = 1;\n`);
    writeRepositoryFile(world.repositoryDir, "ts/a.ts", "/** Alpha on disk. */\n");

    const noteOfAlpha = async (commit: string) => (await read(world, "ts", commit)).files.find((file) => file.path === "ts/a.ts");
    expect(await noteOfAlpha(notedCommit)).toEqual({ path: "ts/a.ts", header: "Alpha module.", note, noteStatus: { state: "current" } });
    expect((await noteOfAlpha(importChangedCommit))?.noteStatus).toEqual({ state: "check", changedImports: ["ts/b.ts"] });
    expect((await noteOfAlpha(fileChangedCommit))?.noteStatus).toEqual({ state: "stale" });
  });

  test("writing or replacing a note leaves the overview's stale reasons as they were", async () => {
    const world = createWorld();
    await writeFirst(world, "ts", "The sources.");
    commitWrite(world, "ts/new.ts", "// New.\n");
    const reasonsBefore = (await read(world, "ts")).overview?.stale;
    expect(reasonsBefore).toEqual([{ kind: "file_added", path: "ts/new.ts" }]);

    await writeNoteOn(world, "ts/a.ts", "Alpha.");
    expect((await read(world, "ts")).overview?.stale).toEqual(reasonsBefore);
    await writeNoteOn(world, "ts/a.ts", "Alpha, replaced.");
    expect((await read(world, "ts")).overview?.stale).toEqual(reasonsBefore);
  });
});

const sourceParts: OverviewPartsWrite = {
  summary: "  The sources. ",
  description: "\n Alpha and beta.\n",
  boundaries: [" No I/O. "],
  whereToChange: [{ change: " A new export ", paths: ["ts/sub", " ts/a.ts", "ts/a.ts"] }],
};

/** Write `parts` as the first overview of "ts"; answer it. */
async function writeFirstParts(world: World, parts: OverviewPartsWrite = sourceParts): Promise<Overview> {
  return writtenOf(await write(world, { directory: "ts", base: null, parts }));
}

describe("writeOverview with parts", () => {
  test("reads back with trimmed, normalised parts and a text that starts with the summary and shows the rows", async () => {
    const world = createWorld();
    const written = await writeFirstParts(world);

    expect(written.parts).toEqual({
      summary: "The sources.",
      description: "Alpha and beta.",
      boundaries: ["No I/O."],
      whereToChange: [{ change: "A new export", paths: ["ts/a.ts", "ts/sub"] }],
    });
    expect(written.text).toBe("The sources.\n\nAlpha and beta.\n\nBoundaries:\n- No I/O.\n\nWhere to change:\n- A new export: `ts/a.ts`, `ts/sub`");
    expect((await read(world, "ts")).overview).toEqual(written);
    expect((await read(world, "")).children).toEqual([{ path: "ts", overviewLine: "The sources." }]);
  });

  test("a version with rows reads with them and its parent written before stays current", async () => {
    const world = createWorld();
    await write(world, { directory: "ts/sub", base: null, parts: subParts });
    await writeFirstParts(world);
    const storedLog = readFileSync(join(world.storeRoot, STORE, "overviews", "ts", "sub.jsonl"), "utf8");
    expect(storedLog).toContain("Where to change:");

    expect((await read(world, "ts/sub")).overview?.text).toBe("Gamma folder.\n\nHolds gamma.\n\nWhere to change:\n- Gamma: `ts/sub/c.ts`");
    expect((await read(world, "ts")).overview?.stale).toEqual([]);
  });

  test.each([
    { name: "omitted", description: undefined },
    { name: "empty", description: " \n " },
  ])("a write with an $name description is stored with description \"\" and a text without an empty paragraph", async ({ description }) => {
    const world = createWorld();
    const written = await writeFirstParts(world, { summary: "The sources.", description, boundaries: ["No I/O."] });
    const overview = (await read(world, "ts")).overview;

    expect(written.parts.description).toBe("");
    expect(overview?.parts.description).toBe("");
    expect(overview?.text).toBe("The sources.\n\nBoundaries:\n- No I/O.");
  });

  const withRow = (paths: string[], change = "A change"): Partial<OverviewPartsWrite> => ({ whereToChange: [{ change, paths }] });
  const refusedParts: { name: string; parts: Partial<OverviewPartsWrite> }[] = [
    { name: "an empty summary", parts: { summary: "  " } },
    { name: "a two-line summary", parts: { summary: "One.\nTwo." } },
    { name: "a summary over the line limit", parts: { summary: "x".repeat(MAX_LINE_CHARS + 1) } },
    { name: "an oversized description", parts: { description: "x".repeat(MAX_TEXT_CHARACTERS + 1) } },
    { name: "an empty boundary", parts: { boundaries: ["Fine.", " "] } },
    { name: "a two-line boundary", parts: { boundaries: ["One.\nTwo."] } },
    { name: "a row with an empty change", parts: withRow(["ts/a.ts"], " ") },
    { name: "a row with a two-line change", parts: withRow(["ts/a.ts"], "One\nTwo") },
    { name: "a row without paths", parts: withRow([]) },
    { name: "a row path absent from the tree", parts: withRow(["ts/nope.ts"]) },
    { name: "a row path outside the directory", parts: withRow([".repomapignore"]) },
    { name: "a row path that is the directory itself", parts: withRow(["ts"]) },
    { name: "a row path with a leading ./", parts: withRow(["./ts/a.ts"]) },
    { name: "a row directory with a trailing /", parts: withRow(["ts/sub/"]) },
    { name: "a row path that is a test file", parts: withRow(["ts/a.test.ts"]) },
    { name: "a row path that is excluded", parts: withRow(["ts/gen/out.ts"]) },
  ];

  test.each(refusedParts)("$name is refused with invalid_overview and stores nothing", async ({ parts }) => {
    const world = createWorld();
    await expectRepoMapError(write(world, { directory: "ts", base: null, parts: { ...sourceParts, ...parts } }), "invalid_overview");
    expect((await read(world, "ts")).overview).toBeNull();
  });

  test("text and parts together are refused with invalid_overview and store nothing", async () => {
    const world = createWorld();
    await expectRepoMapError(write(world, { directory: "ts", base: null, text: "The sources.", parts: sourceParts }), "invalid_overview");
    expect((await read(world, "ts")).overview).toBeNull();
  });

  test("a summary of exactly the line limit is stored", async () => {
    const world = createWorld();
    const summary = "x".repeat(MAX_LINE_CHARS);
    expect((await writeFirstParts(world, { ...sourceParts, summary })).parts.summary).toBe(summary);
  });

  test("a free-prose write reads with summary null and its text as description", async () => {
    const world = createWorld();
    const written = await writeFirst(world, "ts", "The sources.\nMore.");
    const freeProse = { summary: null, description: "The sources.\nMore.", boundaries: [], whereToChange: [] };
    expect(written.parts).toEqual(freeProse);
    expect((await read(world, "ts")).overview?.parts).toEqual(freeProse);
  });

  test("a log line stored without the parts field reads with summary null and its text as description", async () => {
    const world = createWorld();
    const versionWithoutParts = record("directory-overview", {
      describe: "One version of the overview of the directory the log belongs to",
      fields: { text: text(), author_role: line(), author_id: line(), baseline: text() },
    });
    const logFile = join(world.storeRoot, STORE, "overviews", "ts.jsonl");
    const baseline = JSON.stringify({ files: {}, children: {} });
    await new Log(versionWithoutParts, logFile, {}).add({ text: "Old sources.", author_role: coder.role, author_id: coder.id, baseline }, "coder:c-1");

    const overview = (await read(world, "ts")).overview;
    expect(overview).toMatchObject({ text: "Old sources.", parts: { summary: null, description: "Old sources.", boundaries: [], whereToChange: [] } });
  });

  test("a confirm keeps the parts and the text", async () => {
    const world = createWorld();
    const first = await writeFirstParts(world);
    const confirmed = writtenOf(await write(world, { directory: "ts", base: first.version, author: scout }));
    expect(confirmed).toMatchObject({ text: first.text, parts: first.parts, author: scout });
  });

  const subParts: OverviewPartsWrite = { summary: "Gamma folder.", description: "Holds gamma.", whereToChange: [{ change: "Gamma", paths: ["ts/sub/c.ts"] }] };
  const rewrites: { name: string; parts: OverviewPartsWrite; expected: StaleReason[] }[] = [
    { name: "unchanged parts leave the parent current", parts: { ...subParts, summary: " Gamma folder. " }, expected: [] },
    {
      name: "changed parts mark the parent",
      parts: { ...subParts, description: "Holds gamma, rewritten." },
      expected: [{ kind: "child_overview_replaced", path: "ts/sub" }],
    },
  ];

  test.each(rewrites)("rewriting a child: $name", async ({ parts, expected }) => {
    const world = createWorld();
    const child = writtenOf(await write(world, { directory: "ts/sub", base: null, parts: subParts }));
    await writeFirstParts(world);

    writtenOf(await write(world, { directory: "ts/sub", base: child.version, parts }));

    expect((await read(world, "ts")).overview?.stale).toEqual(expected);
  });
});
