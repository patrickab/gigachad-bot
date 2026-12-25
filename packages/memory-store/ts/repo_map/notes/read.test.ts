/** Tests of ./read.ts on temporary git repositories: the state of notes on disk and at a commit, and what a read answers. */
import { afterEach, describe, expect, mock, spyOn, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import * as fsPromises from "node:fs/promises";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createTemporaryDirectory, git, writeRepositoryFile } from "../module-map/test-support.ts";
import { cacheEntriesDirectory } from "../analysis/cache.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError } from "../types.ts";
import { noteStates, readCurrentBaselines, readFileViews, readNote, readNotes, readNoteVersions } from "./read.ts";
import { readRepository } from "./snapshot.ts";
import type { FileEntry, FileState } from "./types.ts";
import { appendNote } from "./versions.ts";

afterEach(cleanUpTestWorld);

interface TestWorld {
  repositoryDir: string;
  root: string;
}

/** A repository holding `files`, committed, with its own empty memory-store root. */
function createWorld(files: Record<string, string>): TestWorld {
  return { repositoryDir: createCommittedRepository(files).repositoryDir, root: createTemporaryDirectory() };
}

/** Store a note on each of `paths` against the working tree as it is now. */
async function noteFiles(world: TestWorld, ...paths: string[]): Promise<void> {
  const store = await resolveStore(world.repositoryDir, { root: world.root });
  const baselines = await readCurrentBaselines(world.repositoryDir, paths);
  for (const path of paths) {
    const content = { summary: `Note of ${path}.`, description: "", consumes: [], provides: [], invariants: [], state: [], facts: [] };
    await appendNote(store, { path, content, author: { role: "coder", id: "c1" }, baseline: baselines.get(path)! });
  }
}

async function stateOf(world: TestWorld, path: string, commit?: string): Promise<FileState> {
  const [entry] = await noteStates(world.repositoryDir, [path], { root: world.root, commit });
  return entry!.status.state;
}

describe("note states", () => {
  test("a noted file is current, stale after a change and current again when the content is restored", async () => {
    const world = createWorld({ "src/a.ts": "// A.\nexport const a = 1;\n" });
    await noteFiles(world, "src/a.ts");
    expect(await stateOf(world, "src/a.ts")).toBe("current");

    writeRepositoryFile(world.repositoryDir, "src/a.ts", "// A.\nexport const a = 2;\n");
    expect(await stateOf(world, "src/a.ts")).toBe("stale");
    const [staleEntry] = await noteStates(world.repositoryDir, ["src/a.ts"], { root: world.root });
    expect(staleEntry!.summary).toBe("Note of src/a.ts.");

    writeRepositoryFile(world.repositoryDir, "src/a.ts", "// A.\nexport const a = 1;\n");
    expect(await stateOf(world, "src/a.ts")).toBe("current");
  });

  test("each worktree reads the note written for its own content; content no version matches reads the newest as stale", async () => {
    const world = createWorld({ "a.ts": "export const a = 1;\n" });
    const storeNote = async (repositoryDir: string, summary: string) => {
      const store = await resolveStore(repositoryDir, { root: world.root });
      const baseline = (await readCurrentBaselines(repositoryDir, ["a.ts"])).get("a.ts")!;
      const content = { summary, description: "", consumes: [], provides: [], invariants: [], state: [], facts: [] };
      await appendNote(store, { path: "a.ts", content, author: { role: "coder", id: "c1" }, baseline });
    };
    const readIn = async (repositoryDir: string, commit?: string) => {
      const { summary, status } = await readNote(repositoryDir, "a.ts", { root: world.root, commit });
      return [summary, status.state];
    };
    await storeNote(world.repositoryDir, "Landed code.");
    const worktree = join(createTemporaryDirectory(), "worktree");
    git(world.repositoryDir, "worktree", "add", "-q", "-b", "task", worktree);
    writeRepositoryFile(worktree, "a.ts", "export const a = 2;\n");
    await storeNote(worktree, "Unlanded code.");

    expect(await readIn(world.repositoryDir)).toEqual(["Landed code.", "current"]);
    expect(await readIn(worktree)).toEqual(["Unlanded code.", "current"]);
    expect(await readIn(worktree, "HEAD")).toEqual(["Landed code.", "current"]);

    writeRepositoryFile(world.repositoryDir, "a.ts", "export const a = 3;\n");
    expect(await readIn(world.repositoryDir)).toEqual(["Unlanded code.", "stale"]);
  });

  test("a changed import makes a TypeScript and a Python importer check, never a file of another type", async () => {
    const world = createWorld({
      "src/a.ts": 'import { b } from "./b";\n',
      "src/b.ts": "export const b = 1;\n",
      "pkg/__init__.py": "",
      "pkg/main.py": "from pkg import util\n",
      "pkg/util.py": "X = 1\n",
      "docs/guide.md": 'import { b } from "../src/b";\nfrom pkg import util\n',
    });
    await noteFiles(world, "src/a.ts", "pkg/main.py", "docs/guide.md");

    writeRepositoryFile(world.repositoryDir, "src/b.ts", "export const b = 2;\n");
    writeRepositoryFile(world.repositoryDir, "pkg/util.py", "X = 2\n");

    const entries = await noteStates(world.repositoryDir, ["src/a.ts", "pkg/main.py", "docs/guide.md"], { root: world.root });
    expect(entries.map((entry) => [entry.path, entry.status])).toEqual([
      ["docs/guide.md", { state: "current" }],
      ["pkg/main.py", { state: "check", changedImports: ["pkg/util.py"] }],
      ["src/a.ts", { state: "check", changedImports: ["src/b.ts"] }],
    ]);
  });

  test("disk and commit give the same hash and state for the same content; a commit read ignores the disk", async () => {
    const world = createWorld({ "a.ts": "// A.\n" });
    await noteFiles(world, "a.ts");
    const fromDisk = await readNote(world.repositoryDir, "a.ts", { root: world.root });
    const fromCommit = await readNote(world.repositoryDir, "a.ts", { root: world.root, commit: "HEAD" });
    expect(fromCommit.contentHash).toBe(fromDisk.contentHash);
    expect(fromCommit.status).toEqual({ state: "current" });
    expect(fromDisk.status).toEqual({ state: "current" });

    writeRepositoryFile(world.repositoryDir, "a.ts", "// A changed.\n");
    const afterChange = await readNote(world.repositoryDir, "a.ts", { root: world.root, commit: "HEAD" });
    expect(afterChange.contentHash).toBe(fromDisk.contentHash);
    expect(afterChange.status).toEqual({ state: "current" });
    expect(await stateOf(world, "a.ts")).toBe("stale");
  });

  test("an amend and a rebase that leave content unchanged change no state", async () => {
    const world = createWorld({ "a.ts": 'import "./b";\n', "b.ts": "// B.\n" });
    await noteFiles(world, "a.ts");

    git(world.repositoryDir, "commit", "-q", "--amend", "-m", "amended");
    expect(await stateOf(world, "a.ts", "HEAD")).toBe("current");

    const mainBranch = git(world.repositoryDir, "rev-parse", "--abbrev-ref", "HEAD");
    git(world.repositoryDir, "checkout", "-q", "-b", "side");
    writeRepositoryFile(world.repositoryDir, "side.ts", "// Side.\n");
    commitAll(world.repositoryDir, "side");
    git(world.repositoryDir, "checkout", "-q", mainBranch);
    writeRepositoryFile(world.repositoryDir, "main.ts", "// Main.\n");
    commitAll(world.repositoryDir, "main");
    git(world.repositoryDir, "checkout", "-q", "side");
    git(world.repositoryDir, "rebase", "-q", mainBranch);

    expect(await stateOf(world, "a.ts", "HEAD")).toBe("current");
    expect(await stateOf(world, "a.ts")).toBe("current");
  });

  test("a tracked file removed from disk stays in the read, stale when noted; an unreadable file rejects naming it", async () => {
    const world = createWorld({ "a.ts": "// A.\n", "b.ts": "// B.\n" });
    await noteFiles(world, "a.ts");
    rmSync(join(world.repositoryDir, "a.ts"));
    rmSync(join(world.repositoryDir, "b.ts"));

    const entries = await noteStates(world.repositoryDir, ["a.ts", "b.ts"], { root: world.root });
    expect(entries.map((entry) => [entry.path, entry.status.state])).toEqual([
      ["a.ts", "stale"],
      ["b.ts", "unexplored"],
    ]);
    expect((await readNote(world.repositoryDir, "a.ts", { root: world.root })).contentHash).toBeNull();

    writeRepositoryFile(world.repositoryDir, "locked.ts", "// Locked.\n");
    commitAll(world.repositoryDir, "a file to lock");
    chmodSync(join(world.repositoryDir, "locked.ts"), 0o000);
    const error = await noteStates(world.repositoryDir, ["locked.ts"], { root: world.root }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toContain("locked.ts");
  });

  test("a tracked symlink has no content, the same read from disk and at HEAD", async () => {
    const world = createWorld({ "a.ts": "// A.\n" });
    symlinkSync("a.ts", join(world.repositoryDir, "link.ts"));
    commitAll(world.repositoryDir, "a link");

    const fromDisk = await readNote(world.repositoryDir, "link.ts", { root: world.root });
    const fromCommit = await readNote(world.repositoryDir, "link.ts", { root: world.root, commit: "HEAD" });
    expect(fromDisk).toEqual(fromCommit);
    expect(fromDisk).toMatchObject({ contentHash: null, summary: null, imports: [], status: { state: "unexplored" } });
  });

  describe("a large file without note and without import analysis", () => {
    const LARGE_FILE = "assets/large.bin";
    const LARGE_FILE_BYTES = 4 * 1024 * 1024;

    afterEach(() => mock.restore());

    /** The entry of LARGE_FILE from a read of the whole repository, and whether that read read it whole. */
    async function readLargeFile(world: TestWorld): Promise<{ entry: FileEntry; isReadWhole: boolean }> {
      const readFileSpy = spyOn(fsPromises, "readFile");
      const snapshot = await readRepository(world.repositoryDir, { root: world.root });
      const isReadWhole = readFileSpy.mock.calls.some(([path]) => String(path).endsWith(LARGE_FILE));
      readFileSpy.mockRestore();
      const { importedBy: _importedBy, ...entry } = snapshot.files.find((file) => file.path === LARGE_FILE)!;
      return { entry, isReadWhole };
    }

    test("is read only up to its header without an orphan note, whole with one, and reads the same either way", async () => {
      const world = createWorld({ "a.ts": "// A.\n", [LARGE_FILE]: "x".repeat(LARGE_FILE_BYTES) });
      await noteFiles(world, "a.ts");
      const expectedEntry: FileEntry = { path: LARGE_FILE, status: { state: "unexplored" }, summary: null, note: null, imports: [] };

      const withoutOrphan = await readLargeFile(world);
      expect(withoutOrphan).toEqual({ entry: expectedEntry, isReadWhole: false });

      git(world.repositoryDir, "rm", "-q", "a.ts");
      commitAll(world.repositoryDir, "a.ts gone, its note an orphan");
      const withOrphan = await readLargeFile(world);
      expect(withOrphan).toEqual({ entry: expectedEntry, isReadWhole: true });
    });
  });

  test("noteStates leaves out a deleted, a test and an excluded path and answers each other path once, sorted", async () => {
    const world = createWorld({
      "b.ts": "// B.\n",
      "a.ts": "// A.\n",
      "gone.ts": "// Gone.\n",
      "a.test.ts": "// Test.\n",
      "vendor/lib.ts": "// Vendored.\n",
      ".repomapignore": "vendor/\n",
    });
    git(world.repositoryDir, "rm", "-q", "gone.ts");

    const paths = ["b.ts", "gone.ts", "a.test.ts", "vendor/lib.ts", "a.ts", "b.ts", "never.ts"];
    const entries = await noteStates(world.repositoryDir, paths, { root: world.root });
    expect(entries.map((entry) => entry.path)).toEqual(["a.ts", "b.ts"]);
  });
});

describe("readNote", () => {
  test("answers imports and importedBy consistently, and no_such_file outside the tree", async () => {
    const world = createWorld({
      "src/a.ts": 'import { b } from "./b";\nimport "./c";\n',
      "src/b.ts": 'import "./c";\n',
      "src/c.ts": "// C.\n",
    });
    const read = (path: string) => readNote(world.repositoryDir, path, { root: world.root });
    const [a, b, c] = await Promise.all([read("src/a.ts"), read("src/b.ts"), read("src/c.ts")]);

    expect([a.imports, a.importedBy]).toEqual([["src/b.ts", "src/c.ts"], []]);
    expect([b.imports, b.importedBy]).toEqual([["src/c.ts"], ["src/a.ts"]]);
    expect([c.imports, c.importedBy]).toEqual([[], ["src/a.ts", "src/b.ts"]]);
    expect(c.summary).toBe("C.");

    const error = await read("src/missing.ts").catch((caught: unknown) => caught);
    expect((error as RepoMapError).code).toBe("no_such_file");
  });

  test("gives the edges of a TypeScript path alias and a Python package import", async () => {
    const world = createWorld({
      "web/tsconfig.json": '{ "compilerOptions": { "baseUrl": ".", "paths": { "@/*": ["src/*"] } } }',
      "web/src/app.ts": 'import { b } from "@/lib/b";\n',
      "web/src/lib/b.ts": "export const b = 1;\n",
      "py/pkg/__init__.py": "",
      "py/pkg/util.py": "X = 1\n",
      "py/main.py": "from pkg import util\n",
    });
    const read = (path: string) => readNote(world.repositoryDir, path, { root: world.root });
    const [app, main] = await Promise.all([read("web/src/app.ts"), read("py/main.py")]);

    expect(app.imports).toEqual(["web/src/lib/b.ts"]);
    expect(main.imports).toEqual(["py/pkg/util.py"]);
  });

  test("a read with a temporary root leaves its parse cache in the store under that root", async () => {
    const world = createWorld({ "src/a.ts": 'import { b } from "./b";\n', "src/b.ts": "export const b = 1;\n" });
    await readNote(world.repositoryDir, "src/a.ts", { root: world.root });

    const store = await resolveStore(world.repositoryDir, { root: world.root });
    expect(store.directory.startsWith(world.root)).toBe(true);
    expect(existsSync(cacheEntriesDirectory(store.directory))).toBe(true);
  });
});

describe("readNotes", () => {
  test("equals the entries of readFileViews plus the content hash, with a carried note and importers that were not asked", async () => {
    const world = createWorld({
      "src/old.ts": 'import { used } from "./used";\nexport const moved = used;\n',
      "src/used.ts": "export const used = 1;\n",
      "src/z-importer.ts": 'import { used } from "./used";\n',
      "src/a-importer.ts": 'import { used } from "./used";\n',
      "src/checked.ts": 'import "./a-importer";\n',
      "docs/guide.md": "# Guide\n",
    });
    await noteFiles(world, "src/old.ts", "src/used.ts", "src/z-importer.ts", "src/checked.ts");
    git(world.repositoryDir, "mv", "src/old.ts", "src/new.ts");
    writeRepositoryFile(world.repositoryDir, "src/a-importer.ts", 'import { used } from "./used";\nused;\n');
    commitAll(world.repositoryDir, "move and change");

    const askedPaths = ["src/used.ts", "src/new.ts", "src/checked.ts", "docs/guide.md"];
    for (const commit of [undefined, "HEAD"]) {
      const options = { root: world.root, commit };
      const notes = await readNotes(world.repositoryDir, askedPaths, options);
      const views = await readFileViews(world.repositoryDir, options);
      const askedViews = views.filter((view) => askedPaths.includes(view.path));
      const baselines = await readCurrentBaselines(world.repositoryDir, askedPaths);

      expect([...notes.values()]).toEqual(askedViews.map((view) => ({ ...view, contentHash: baselines.get(view.path)!.content })));
      expect(notes.get("src/new.ts")!.carriedFrom).toBe("src/old.ts");
      expect(notes.get("src/checked.ts")!.status).toEqual({ state: "check", changedImports: ["src/a-importer.ts"] });
      expect(notes.get("src/used.ts")!.importedBy).toEqual(["src/a-importer.ts", "src/new.ts", "src/z-importer.ts"]);
    }
  });
});

describe("readNoteVersions", () => {
  test("refuses a path with a `..` segment", async () => {
    const world = createWorld({ "a.ts": "// A.\n" });
    const error = await readNoteVersions(world.repositoryDir, "src/../a.ts", { root: world.root }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(RepoMapError);
    expect((error as RepoMapError).code).toBe("no_such_file");
  });
});

describe("carry-over of a moved file's note", () => {
  const MOVED_CONTENT = "// Moved.\nexport const moved = 1;\n";

  /** The entry of `path` from noteStates, readNote and readRepository; fails when they differ. */
  async function carriedEntryOf(world: TestWorld, path: string, commit?: string): Promise<FileEntry> {
    const options = { root: world.root, commit };
    const [stateEntry] = await noteStates(world.repositoryDir, [path], options);
    const { importedBy: _readImportedBy, contentHash: _contentHash, ...readEntry } = await readNote(world.repositoryDir, path, options);
    const snapshot = await readRepository(world.repositoryDir, options);
    const { importedBy: _snapshotImportedBy, ...snapshotEntry } = snapshot.files.find((file) => file.path === path)!;
    expect(readEntry).toEqual(stateEntry!);
    expect(snapshotEntry).toEqual(stateEntry!);
    return stateEntry!;
  }

  test("a file moved with unchanged content reads with its note, current, carried from the earlier path", async () => {
    const world = createWorld({ "src/old.ts": MOVED_CONTENT, "other.ts": "// Other.\n" });
    await noteFiles(world, "src/old.ts");
    const [noted] = await noteStates(world.repositoryDir, ["src/old.ts"], { root: world.root });
    mkdirSync(join(world.repositoryDir, "lib"));
    git(world.repositoryDir, "mv", "src/old.ts", "lib/new.ts");
    const moveCommit = commitAll(world.repositoryDir, "move");

    for (const commit of [undefined, moveCommit]) {
      const entry = await carriedEntryOf(world, "lib/new.ts", commit);
      expect(entry).toMatchObject({ status: { state: "current" }, summary: "Note of src/old.ts.", carriedFrom: "src/old.ts" });
      expect(entry.note).toEqual(noted!.note);
      expect("carriedFrom" in (await carriedEntryOf(world, "other.ts", commit))).toBe(false);
    }
  });

  const notCarried: [string, (world: TestWorld) => Promise<void>][] = [
    [
      "the content differs by one byte",
      async (world) => {
        await noteFiles(world, "old.ts");
        git(world.repositoryDir, "mv", "old.ts", "new.ts");
        writeRepositoryFile(world.repositoryDir, "new.ts", `${MOVED_CONTENT} `);
      },
    ],
    [
      "the earlier path is still a file of the tree",
      async (world) => {
        await noteFiles(world, "old.ts");
        writeRepositoryFile(world.repositoryDir, "new.ts", MOVED_CONTENT);
      },
    ],
    [
      "the new path has a note of its own",
      async (world) => {
        writeRepositoryFile(world.repositoryDir, "new.ts", MOVED_CONTENT);
        commitAll(world.repositoryDir, "copy");
        await noteFiles(world, "old.ts", "new.ts");
        git(world.repositoryDir, "rm", "-q", "old.ts");
      },
    ],
    [
      "two notes under paths outside the tree have that baseline content",
      async (world) => {
        writeRepositoryFile(world.repositoryDir, "twin.ts", MOVED_CONTENT);
        commitAll(world.repositoryDir, "twin");
        await noteFiles(world, "old.ts", "twin.ts");
        git(world.repositoryDir, "rm", "-q", "old.ts", "twin.ts");
        writeRepositoryFile(world.repositoryDir, "new.ts", MOVED_CONTENT);
      },
    ],
  ];

  test.each(notCarried)("no note is carried when %s", async (_case, arrange) => {
    const world = createWorld({ "old.ts": MOVED_CONTENT });
    await arrange(world);
    commitAll(world.repositoryDir, "arranged");

    const entry = await carriedEntryOf(world, "new.ts");
    expect("carriedFrom" in entry).toBe(false);
    expect(entry.note?.summary ?? null).not.toBe("Note of old.ts.");
  });

  test("orphan logs are opened only when a file read has no own note", async () => {
    const world = createWorld({ "a.ts": "// A.\n" });
    await noteFiles(world, "a.ts");
    const store = await resolveStore(world.repositoryDir, { root: world.root });
    const malformedLog = join(store.directory, "notes", "gone.ts.jsonl");
    mkdirSync(join(store.directory, "notes"), { recursive: true });
    writeFileSync(malformedLog, "no json\n");

    expect((await readRepository(world.repositoryDir, { root: world.root })).files.map((file) => file.path)).toEqual(["a.ts"]);

    writeRepositoryFile(world.repositoryDir, "b.ts", "// B.\n");
    commitAll(world.repositoryDir, "b without note");
    const error = await noteStates(world.repositoryDir, ["b.ts"], { root: world.root }).catch((caught: unknown) => caught);
    expect((error as RepoMapError).code).toBe("store_malformed");
  });
});
