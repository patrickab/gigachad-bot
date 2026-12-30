/** Tests of writing and confirming overviews: which version a tree shows, why it is stale and what is refused. */
import { afterEach, describe, expect, test } from "bun:test";
import { readdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import {
  cleanUpTestWorld,
  commitAll,
  createCommittedRepository,
  createTemporaryDirectory,
  git,
  writeRepositoryFile,
  writeTestNote,
} from "../module-map/test-support.ts";
import { CACHE_DIRECTORY } from "../analysis/cache.ts";
import { MAX_LINE_CHARS } from "../module-map/module-lines.ts";
import {
  RepoMapError,
  type Author,
  type Overview,
  type OverviewConfirm,
  type OverviewPartsWrite,
  type StaleReason,
  type WriteResult,
} from "../types.ts";
import { headCommit } from "../git.ts";
import { readDirectories } from "../notes/snapshot.ts";
import { confirmOverview, directoryContentsOf, writeOverview } from "./page.ts";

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

/** The overview `directory` shows at `commit` (default HEAD); undefined when it is no directory there. */
async function shownOverview(world: World, directory: string, commit?: string): Promise<Overview | null | undefined> {
  const options = { store: STORE, root: world.storeRoot, commit: commit ?? (await headCommit(world.repositoryDir)) };
  const { directories } = await readDirectories(world.repositoryDir, options);
  return directories.find((candidate) => candidate.path === directory)?.overview;
}

type ConfirmRequest = Pick<OverviewConfirm, "directory" | "base"> & Partial<OverviewConfirm>;

function write(world: World, request: ConfirmRequest & { parts: OverviewPartsWrite }): Promise<WriteResult> {
  return writeOverview({ repositoryDir: world.repositoryDir, store: STORE, root: world.storeRoot, author: coder, ...request });
}

function confirm(world: World, request: ConfirmRequest): Promise<WriteResult> {
  return confirmOverview({ repositoryDir: world.repositoryDir, store: STORE, root: world.storeRoot, author: coder, ...request });
}

function writtenOf(result: WriteResult): Overview {
  if (!result.ok) throw new Error(`expected a written overview, got stale_base with ${JSON.stringify(result.current)}`);
  return result.overview;
}

async function writeFirst(world: World, directory: string, summary: string): Promise<Overview> {
  return writtenOf(await write(world, { directory, base: null, parts: { summary } }));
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

describe("the directories of an overview", () => {
  test.each(["nope", "ts/tests", "ts/gen", "ts/a.ts", "./ts", "ts/"])("a write of %p is no_such_directory", async (directory) => {
    const world = createWorld();
    await expect(write(world, { directory, base: null, parts: { summary: "The sources." } })).rejects.toMatchObject({ code: "no_such_directory" });
  });

  test("a read leaves nothing in the store root but the checkout record and the parse cache", async () => {
    const world = createWorld();
    await shownOverview(world, "ts");
    const isParseCache = (path: string) => path.startsWith(join(STORE, CACHE_DIRECTORY));
    const entries = readdirSync(world.storeRoot, { recursive: true }).map(String).filter((path) => !isParseCache(path));
    expect(entries.sort()).toEqual([STORE, join(STORE, ".repo-map-checkout.json")]);
  });

  test("the overview of a removed directory is not shown", async () => {
    const world = createWorld();
    await writeFirst(world, "ts/sub", "Gamma folder.");
    rmSync(join(world.repositoryDir, "ts/sub"), { recursive: true });
    commitAll(world.repositoryDir, "remove sub");

    expect(await shownOverview(world, "ts/sub")).toBeUndefined();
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
      const child = await shownOverview(world, "ts/sub") as Overview;
      writtenOf(await write(world, { directory: "ts/sub", base: child.version, parts: { summary: "Gamma, rewritten." } }));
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
      const child = await shownOverview(world, "ts/sub") as Overview;
      writtenOf(await confirm(world, { directory: "ts/sub", base: child.version, author: scout }));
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
    expect((await shownOverview(world, "ts"))?.stale).toEqual([]);

    await change(world);

    expect((await shownOverview(world, "ts"))?.stale).toEqual(expected);
  });
});

describe("writeOverview", () => {
  test("a confirm keeps the text, takes the new author and clears the reasons", async () => {
    const world = createWorld();
    const first = await writeFirst(world, "ts", "The sources.");
    await commitFile("ts/new.ts", "// New.\n")(world);

    const confirmed = writtenOf(await confirm(world, { directory: "ts", base: first.version, author: scout }));

    expect(confirmed).toMatchObject({ text: "The sources.", author: scout, stale: [] });
    expect(confirmed.version).not.toBe(first.version);
    expect(await shownOverview(world, "ts")).toEqual(confirmed);
  });

  test("an older base answers stale_base with the newer text and stores nothing", async () => {
    const world = createWorld();
    const first = await writeFirst(world, "ts", "First.");
    const second = writtenOf(await write(world, { directory: "ts", base: first.version, parts: { summary: "Second." } }));

    const refused = await write(world, { directory: "ts", base: first.version, parts: { summary: "Third." } });

    expect(refused).toEqual({ ok: false, reason: "stale_base", current: second });
    expect(await shownOverview(world, "ts")).toEqual(second);
  });

  const refusedWrites: { name: string; request: Partial<OverviewConfirm>; code: RepoMapError["code"] }[] = [
    { name: "an empty author role", request: { author: { role: " ", id: "c-1" } }, code: "invalid_author" },
    { name: "a two-line author id", request: { author: { role: "coder", id: "c\n1" } }, code: "invalid_author" },
    { name: "an unknown directory", request: { directory: "nope" }, code: "no_such_directory" },
    { name: "a base without overview", request: { base: "v-unknown" }, code: "no_overview" },
  ];

  test.each(refusedWrites)("$name is refused and stores no overview", async ({ request, code }) => {
    const world = createWorld();
    await expect(write(world, { directory: "ts", base: null, parts: { summary: "The sources." }, ...request })).rejects.toMatchObject({ code });
    expect(await shownOverview(world, "ts")).toBeNull();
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
    const branchOverview = writtenOf(await write(world, { directory: "ts/sub", base: masterOverview.version, parts: { summary: "Branch text." } }));
    const masterCommit = commitWrite(world, "ts/sub/c.ts", masterHeader);
    return { world, masterOverview, masterCommit, branchOverview, branchCommit };
  }

  test("a tree shows the newest version written for its tree, not stale, whichever was written last", async () => {
    const { world, masterOverview, masterCommit, branchOverview, branchCommit } = await createTwoBranchWorld();

    expect(await shownOverview(world, "ts/sub", masterCommit)).toEqual({ ...masterOverview, stale: [] });
    expect(await shownOverview(world, "ts/sub", branchCommit)).toEqual({ ...branchOverview, stale: [] });
  });

  test("a tree no version was written for shows the newest version, stale", async () => {
    const { world, branchOverview } = await createTwoBranchWorld();
    const otherCommit = commitWrite(world, "ts/sub/c.ts", "/** Neither. */\n");

    const overview = await shownOverview(world, "ts/sub", otherCommit);

    expect(overview).toEqual({ ...branchOverview, stale: [{ kind: "header_changed", path: "ts/sub/c.ts" }] });
  });

  test("a tree no version fits shows the version with the fewest reasons against it, though another tree's is newer", async () => {
    const { world, masterOverview } = await createTwoBranchWorld();
    const grownCommit = commitWrite(world, "ts/sub/new.ts", "// New.\n");

    const overview = await shownOverview(world, "ts/sub", grownCommit);

    expect(overview).toEqual({ ...masterOverview, stale: [{ kind: "file_added", path: "ts/sub/new.ts" }] });
  });

  test.each([
    { name: "write", summary: "Neither text.", store: (world: World, base: string) => write(world, { directory: "ts/sub", base, parts: { summary: "Neither text." } }) },
    { name: "confirm", summary: "Master text.", store: (world: World, base: string) => confirm(world, { directory: "ts/sub", base }) },
  ])("a $name on a base from before another tree's write is stored while no version fits", async ({ summary, store }) => {
    const { world, masterOverview } = await createTwoBranchWorld();
    commitWrite(world, "ts/sub/c.ts", "/** Neither. */\n");

    const stored = writtenOf(await store(world, masterOverview.version));

    expect(stored).toMatchObject({ text: summary, stale: [] });
    expect(await shownOverview(world, "ts/sub")).toEqual(stored);
  });

  test("ancestors follow the version chosen for the tree at every level, in one directory and in the whole map", async () => {
    const { world, masterCommit, branchCommit } = await createTwoBranchWorld();
    const masterParent = writtenOf(await write(world, { directory: "ts", base: null, parts: { summary: "Master parent." }, commit: masterCommit }));
    const masterRoot = writtenOf(await write(world, { directory: "", base: null, parts: { summary: "Master root." }, commit: masterCommit }));

    const staleParent = await shownOverview(world, "ts", branchCommit);
    expect(staleParent?.stale).toEqual([{ kind: "child_overview_replaced", path: "ts/sub" }]);

    const branchParent = writtenOf(await write(world, { directory: "ts", base: masterParent.version, parts: { summary: "Branch parent." }, commit: branchCommit }));
    const branchRoot = writtenOf(await write(world, { directory: "", base: masterRoot.version, parts: { summary: "Branch root." }, commit: branchCommit }));

    for (const [commit, root, parent] of [[masterCommit, masterRoot, masterParent], [branchCommit, branchRoot, branchParent]] as const) {
      expect(await shownOverview(world, "", commit)).toEqual(root);
      expect(await shownOverview(world, "ts", commit)).toEqual(parent);
      const { directories } = await readDirectories(world.repositoryDir, { store: STORE, root: world.storeRoot, commit });
      expect(directories.map(({ overview }) => overview?.version)).toEqual([root.version, parent.version, (await shownOverview(world, "ts/sub", commit))?.version]);
    }
  });

  test("a confirm of the version this tree shows is accepted though another tree's is newer, and keeps its text", async () => {
    const { world, masterOverview, branchOverview, branchCommit } = await createTwoBranchWorld();

    const confirmed = writtenOf(await confirm(world, { directory: "ts/sub", base: masterOverview.version, author: scout }));

    expect(confirmed).toMatchObject({ text: "Master text.", author: scout, stale: [] });
    expect(await shownOverview(world, "ts/sub")).toEqual(confirmed);
    expect(await shownOverview(world, "ts/sub", branchCommit)).toEqual(branchOverview);
  });
});

function commitWrite(world: World, path: string, content: string): string {
  writeRepositoryFile(world.repositoryDir, path, content);
  return commitAll(world.repositoryDir, `write ${path}`);
}

describe("a carried overview", () => {
  /** `ts` and `ts/sub` with overviews, then renamed to `lib`; answers what `lib` shows. */
  async function createRenamedWorld(): Promise<{ world: World; carried: Overview }> {
    const world = createWorld();
    await writeFirst(world, "ts/sub", "Gamma folder.");
    await write(world, { directory: "ts", base: null, parts: { summary: "The sources.", whereToChange: [{ change: "Beta", paths: ["ts/b.ts"] }] } });
    git(world.repositoryDir, "mv", "ts", "lib");
    writeRepositoryFile(world.repositoryDir, ".repomapignore", "lib/gen/\n");
    commitAll(world.repositoryDir, "rename");
    const carried = (await shownOverview(world, "lib"))!;
    expect(carried).toMatchObject({ carriedFrom: "ts", stale: [] });
    return { world, carried };
  }

  const logOf = (world: World, directory: string): string => readFileSync(join(world.storeRoot, STORE, "overviews", `${directory}.jsonl`), "utf8");
  const movedRows = [{ change: "Beta", paths: ["lib/b.ts"] }];

  test.each([
    {
      name: "confirmed",
      store: (world: World, base: string) => confirm(world, { directory: "lib", base, author: scout }),
      parts: { summary: "The sources.", whereToChange: movedRows },
    },
    {
      name: "replaced",
      store: (world: World, base: string) => write(world, { directory: "lib", base, author: scout, parts: { summary: "The library." } }),
      parts: { summary: "The library.", whereToChange: [] },
    },
  ])("is $name by its version and stored under the new path, the earlier log unchanged", async ({ store, parts }) => {
    const { world, carried } = await createRenamedWorld();
    const earlierLog = logOf(world, "ts");

    const stored = writtenOf(await store(world, carried.version));

    expect(stored).toMatchObject({ author: scout, stale: [], parts });
    expect("carriedFrom" in stored).toBe(false);
    expect(await shownOverview(world, "lib")).toEqual(stored);
    expect(logOf(world, "lib")).toContain(stored.version);
    expect(logOf(world, "ts")).toBe(earlierLog);
  });

  test("keeps its parent current when it is confirmed", async () => {
    const { world } = await createRenamedWorld();
    const carriedChild = await shownOverview(world, "lib/sub");
    writtenOf(await confirm(world, { directory: "lib/sub", base: carriedChild!.version }));

    expect(await shownOverview(world, "lib")).toMatchObject({ carriedFrom: "ts", stale: [] });
  });

  test("is answered to a writer that names none of its versions, and nothing is stored", async () => {
    const { world, carried } = await createRenamedWorld();

    expect(await write(world, { directory: "lib", base: null, parts: { summary: "Unread." } })).toEqual({ ok: false, reason: "stale_base", current: carried });
    expect(await shownOverview(world, "lib")).toEqual(carried);
  });
});

describe("overviews and notes", () => {
  test("writing or replacing a note leaves the overview's stale reasons as they were", async () => {
    const world = createWorld();
    await writeFirst(world, "ts", "The sources.");
    commitWrite(world, "ts/new.ts", "// New.\n");
    const reasonsBefore = (await shownOverview(world, "ts"))?.stale;
    expect(reasonsBefore).toEqual([{ kind: "file_added", path: "ts/new.ts" }]);

    const noteOptions = { store: STORE, root: world.storeRoot, author: coder };
    await writeTestNote(world.repositoryDir, "ts/a.ts", { summary: "Alpha." }, noteOptions);
    expect((await shownOverview(world, "ts"))?.stale).toEqual(reasonsBefore);
    await writeTestNote(world.repositoryDir, "ts/a.ts", { summary: "Alpha, replaced." }, noteOptions);
    expect((await shownOverview(world, "ts"))?.stale).toEqual(reasonsBefore);
  });
});

const sourceParts: OverviewPartsWrite = {
  summary: "  The sources. ",
  description: "\n Alpha and beta.\n",
  boundaries: [" No I/O. "],
  whereToChange: [{ change: " A new export ", paths: ["ts/sub", " ts/a.ts", "ts/a.ts"] }],
};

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
    expect(await shownOverview(world, "ts")).toEqual(written);
  });

  test("a version with rows reads with them and its parent written before stays current", async () => {
    const world = createWorld();
    await write(world, { directory: "ts/sub", base: null, parts: subParts });
    await writeFirstParts(world);
    const storedLog = readFileSync(join(world.storeRoot, STORE, "overviews", "ts", "sub.jsonl"), "utf8");
    expect(storedLog).toContain("Where to change:");

    expect((await shownOverview(world, "ts/sub"))?.text).toBe("Gamma folder.\n\nHolds gamma.\n\nWhere to change:\n- Gamma: `ts/sub/c.ts`");
    expect((await shownOverview(world, "ts"))?.stale).toEqual([]);
  });

  test.each([
    { name: "omitted", description: undefined },
    { name: "empty", description: " \n " },
  ])("a write with an $name description is stored with description \"\" and a text without an empty paragraph", async ({ description }) => {
    const world = createWorld();
    const written = await writeFirstParts(world, { summary: "The sources.", description, boundaries: ["No I/O."] });
    const overview = await shownOverview(world, "ts");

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
    await expect(write(world, { directory: "ts", base: null, parts: { ...sourceParts, ...parts } })).rejects.toMatchObject({ code: "invalid_overview" });
    expect(await shownOverview(world, "ts")).toBeNull();
  });

  test("a summary of exactly the line limit is stored", async () => {
    const world = createWorld();
    const summary = "x".repeat(MAX_LINE_CHARS);
    expect((await writeFirstParts(world, { ...sourceParts, summary })).parts.summary).toBe(summary);
  });

  test("a description of exactly the limit is stored", async () => {
    const world = createWorld();
    const description = "x".repeat(MAX_TEXT_CHARACTERS);
    expect((await writeFirstParts(world, { ...sourceParts, description })).parts.description).toBe(description);
  });

  test("a confirm keeps the parts and the text and clears the reasons", async () => {
    const world = createWorld();
    const first = await writeFirstParts(world);
    await commitFile("ts/new.ts", "// New.\n")(world);
    const confirmed = writtenOf(await confirm(world, { directory: "ts", base: first.version, author: scout }));
    expect(confirmed).toMatchObject({ text: first.text, parts: first.parts, author: scout, stale: [] });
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

    expect((await shownOverview(world, "ts"))?.stale).toEqual(expected);
  });
});
