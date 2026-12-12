import { afterEach, describe, expect, test } from "bun:test";
import { rmSync, symlinkSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "../module-map/test-support.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError } from "../types.ts";
import { noteStates, readCurrentBaselines, readNote, readNoteVersions } from "./read.ts";
import type { FileState } from "./types.ts";
import { appendNote } from "./versions.ts";

afterEach(cleanUpTestWorld);

interface TestWorld {
  repositoryDir: string;
  root: string;
}

/** A repository holding `files`, committed, with its own empty memory-store root. */
function createWorld(files: Record<string, string>): TestWorld {
  const repositoryDir = createRepository();
  for (const [path, content] of Object.entries(files)) writeRepositoryFile(repositoryDir, path, content);
  commitAll(repositoryDir, "first");
  return { repositoryDir, root: createTemporaryDirectory() };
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

    symlinkSync("loop.ts", join(world.repositoryDir, "loop.ts"));
    commitAll(world.repositoryDir, "a link to itself");
    const error = await noteStates(world.repositoryDir, ["loop.ts"], { root: world.root }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toContain("loop.ts");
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
});

describe("readNoteVersions", () => {
  test("refuses a path with a `..` segment", async () => {
    const world = createWorld({ "a.ts": "// A.\n" });
    const error = await readNoteVersions(world.repositoryDir, "src/../a.ts", { root: world.root }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(RepoMapError);
    expect((error as RepoMapError).code).toBe("no_such_file");
  });
});
