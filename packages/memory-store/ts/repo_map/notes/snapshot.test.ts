/** Tests the read of a repository's whole map and of its directories alone. */
import { afterEach, describe, expect, test } from "bun:test";
import { appendFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createTemporaryDirectory, git, writeRepositoryFile, writeTestNote, writeTestOverview } from "../module-map/test-support.ts";
import { resolveStore } from "../store.ts";
import type { Author, StoreOptions } from "../types.ts";
import { readDirectories, readRepository } from "./snapshot.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";
const coder: Author = { role: "coder", id: "c-1" };

interface World {
  repositoryDir: string;
  options: StoreOptions;
}

/** A committed repository with sources, a test file, an excluded folder and nested folders, plus an empty store root. */
function createWorld(): World {
  const { repositoryDir } = createCommittedRepository({
    ".repomapignore": "src/gen/\n",
    "README.md": "# Readme\n",
    "src/a.ts": '/** Alpha. */\nimport { b } from "./lib/b";\nimport { c } from "./lib/c";\n',
    "src/a.test.ts": 'import "./a";\n',
    "src/gen/out.ts": "// Generated.\n",
    "src/lib/b.ts": "// Beta.\nexport const b = 1;\n",
    "src/lib/c.ts": 'import { b } from "./b";\nexport const c = b;\n',
    "src/gone.ts": "// Gone soon.\n",
  });
  return { repositoryDir, options: { store: STORE, root: createTemporaryDirectory() } };
}

async function noteFiles(world: World, ...paths: string[]): Promise<void> {
  for (const path of paths) await writeTestNote(world.repositoryDir, path, {}, { ...world.options, author: coder });
}

async function writeFirstOverview(world: World, directory: string): Promise<void> {
  await writeTestOverview(world.repositoryDir, directory, {}, { ...world.options, author: coder });
}

/** A world with notes and overviews, then changes committed so that notes and overviews are partly stale. */
async function createNotedWorld(): Promise<World> {
  const world = createWorld();
  await noteFiles(world, "src/a.ts", "src/lib/c.ts", "src/gone.ts");
  await writeFirstOverview(world, "");
  await writeFirstOverview(world, "src");
  await writeFirstOverview(world, "src/lib");
  writeRepositoryFile(world.repositoryDir, "src/lib/b.ts", "// Beta changed.\nexport const b = 2;\n");
  writeRepositoryFile(world.repositoryDir, "src/lib/new.ts", "export const fresh = 1;\n");
  rmSync(join(world.repositoryDir, "src/gone.ts"));
  commitAll(world.repositoryDir, "second");
  return world;
}

test("the files are the module tree's files, sorted, with status, summary and latest note; a removed file's note is absent", async () => {
  const world = await createNotedWorld();
  const snapshot = await readRepository(world.repositoryDir, world.options);

  const fileFacts = snapshot.files.map((file) => [file.path, file.status, file.summary, file.note?.summary ?? null]);
  expect(fileFacts).toEqual([
    [".repomapignore", { state: "unexplored" }, null, null],
    ["README.md", { state: "unexplored" }, null, null],
    ["src/a.ts", { state: "check", changedImports: ["src/lib/b.ts"] }, "Note of src/a.ts.", "Note of src/a.ts."],
    ["src/lib/b.ts", { state: "current" }, "Beta changed.", null],
    ["src/lib/c.ts", { state: "check", changedImports: ["src/lib/b.ts"] }, "Note of src/lib/c.ts.", "Note of src/lib/c.ts."],
    ["src/lib/new.ts", { state: "unexplored" }, null, null],
  ]);
  expect(snapshot.files.find((file) => file.path === "src/a.ts")?.note?.author).toEqual(coder);
});

test("the directories are the root and every folder with a shown file, each with its overview and stale reasons", async () => {
  const world = await createNotedWorld();
  const snapshot = await readRepository(world.repositoryDir, world.options);

  expect(snapshot.directories.map((directory) => directory.path)).toEqual(["", "src", "src/lib"]);
  expect(snapshot.directories.map((directory) => directory.overview?.text)).toEqual(["About .", "About src.", "About src/lib."]);
  const libOverview = snapshot.directories.find((directory) => directory.path === "src/lib")?.overview;
  expect(libOverview?.stale.map((reason) => reason.kind)).toEqual(["header_changed", "file_added"]);
});

test("imports and importedBy are inverse", async () => {
  const world = await createNotedWorld();
  const { files } = await readRepository(world.repositoryDir, world.options);

  const importEdges = files.flatMap((file) => file.imports.map((imported) => `${file.path} -> ${imported}`)).sort();
  const importedByEdges = files.flatMap((file) => file.importedBy.map((importer) => `${importer} -> ${file.path}`)).sort();
  expect(importEdges).toEqual(["src/a.ts -> src/lib/b.ts", "src/a.ts -> src/lib/c.ts", "src/lib/c.ts -> src/lib/b.ts"]);
  expect(importedByEdges).toEqual(importEdges);
});

test("two reads of unchanged inputs are deeply equal", async () => {
  const world = await createNotedWorld();
  const first = await readRepository(world.repositoryDir, world.options);
  const second = await readRepository(world.repositoryDir, world.options);
  expect(second).toEqual(first);
});

test("the interfaces are the names files offer, with definition and importers from every directory, the same on the working tree and its commit", async () => {
  const world = createWorld();
  writeRepositoryFile(world.repositoryDir, "src/lib/b.ts", "// Beta.\n/** The beta value. */\nexport const b: number = 1;\n");
  writeRepositoryFile(world.repositoryDir, "src/lib/b.test.ts", 'import { b } from "../a";\n');
  writeRepositoryFile(world.repositoryDir, "py/pkg/util.py", 'def helper(x: int) -> int:\n    """Help."""\n    return x\n');
  writeRepositoryFile(world.repositoryDir, "py/main.py", "from pkg.util import helper\nimport pkg.util\n");
  const commit = commitAll(world.repositoryDir, "interfaces");

  const { interfaces } = await readRepository(world.repositoryDir, world.options);
  expect(interfaces).toEqual([
    { path: "py/pkg/util.py", name: "helper", kind: "function", line: 1, endLine: 3, description: "Help.", documentation: "Help.", signature: "def helper(x: int) -> int", importedBy: ["py/main.py"], useCount: 0, useCountByImporter: { "py/main.py": 0 } },
    { path: "src/lib/b.ts", name: "b", kind: "constant", line: 3, endLine: 3, description: "The beta value.", documentation: "The beta value.", signature: "export const b: number", importedBy: ["src/a.ts", "src/lib/c.ts"], useCount: 1, useCountByImporter: { "src/a.ts": 0, "src/lib/c.ts": 1 } },
    { path: "src/lib/c.ts", name: "c", kind: "constant", line: 2, endLine: 2, description: "", documentation: "", signature: "export const c", importedBy: ["src/a.ts"], useCount: 0, useCountByImporter: { "src/a.ts": 0 } },
  ]);
  const atCommit = await readRepository(world.repositoryDir, { ...world.options, commit });
  expect(atCommit.interfaces).toEqual(interfaces);
});

test("diagnostics list a file with a syntax error, whose tree still gives its edges, the same on the working tree and its commit", async () => {
  const world = createWorld();
  writeRepositoryFile(world.repositoryDir, "src/broken.ts", 'import { b } from "./lib/b";\nexport const x = (;\n');
  writeRepositoryFile(world.repositoryDir, "notes.xyz", "anything (\n");
  const commit = commitAll(world.repositoryDir, "broken");

  const snapshot = await readRepository(world.repositoryDir, world.options);
  expect(snapshot.diagnostics).toEqual({ parseErrorFiles: ["src/broken.ts"] });
  expect(snapshot.files.find((file) => file.path === "src/broken.ts")?.imports).toEqual(["src/lib/b.ts"]);
  const atCommit = await readRepository(world.repositoryDir, { ...world.options, commit });
  expect(atCommit.diagnostics).toEqual(snapshot.diagnostics);
});

/** Append git conflict marker lines to the log at `logPath` of the world's store. */
async function damageLog(world: World, ...logPath: string[]): Promise<void> {
  const store = await resolveStore(world.repositoryDir, world.options);
  appendFileSync(join(store.directory, ...logPath), "<<<<<<< HEAD\n=======\n>>>>>>> other\n");
}

test("a store file holding git conflict marker lines rejects the read with store_malformed", async () => {
  const world = await createNotedWorld();
  await damageLog(world, "notes", "src", "a.ts.jsonl");
  await expect(readRepository(world.repositoryDir, world.options)).rejects.toMatchObject({ code: "store_malformed" });
});

describe("the overviews of a renamed folder", () => {
  const whereToChange = [{ change: "Beta", paths: ["old/b.ts", "old/sub"] }];

  /** `old` with a file `old/b.ts` and the folder `old/sub`, both with an overview. */
  async function createDescribedWorld(): Promise<World> {
    const files = { "old/a.ts": "// Alpha.\n", "old/b.ts": "// Beta.\n", "old/sub/c.ts": "// Gamma.\n", "x/kept.ts": "// X.\n", "y/kept.ts": "// Y.\n" };
    const world = { repositoryDir: createCommittedRepository(files).repositoryDir, options: { store: STORE, root: createTemporaryDirectory() } };
    const writeOptions = { ...world.options, author: coder };
    await writeTestOverview(world.repositoryDir, "old/sub", { whereToChange: [{ change: "Gamma", paths: ["old/sub/c.ts"] }] }, writeOptions);
    await writeTestOverview(world.repositoryDir, "old", { whereToChange }, writeOptions);
    return world;
  }

  /** The overview each directory shows, the same in both reads, at the commit and on the working tree. */
  async function shownOverviews({ repositoryDir, options }: World) {
    const { directories } = await readDirectories(repositoryDir, options);
    expect((await readRepository(repositoryDir, options)).directories).toEqual(directories);
    expect((await readDirectories(repositoryDir, { ...options, commit: "HEAD" })).directories).toEqual(directories);
    return new Map(directories.map(({ path, overview }) => [path, overview]));
  }

  test("follow it and its subfolder, current and with the paths of the new place; a header changed later is their only stale reason", async () => {
    const world = await createDescribedWorld();
    const before = await shownOverviews(world);
    git(world.repositoryDir, "mv", "old", "new");
    commitAll(world.repositoryDir, "rename");

    const renamed = await shownOverviews(world);
    const { version, author, time } = before.get("old")!;
    expect(renamed.get("new")).toMatchObject({ version, author, time, carriedFrom: "old", stale: [] });
    expect(renamed.get("new")!.parts.whereToChange).toEqual([{ change: "Beta", paths: ["new/b.ts", "new/sub"] }]);
    expect(renamed.get("new/sub")).toMatchObject({ carriedFrom: "old/sub", stale: [], parts: { whereToChange: [{ change: "Gamma", paths: ["new/sub/c.ts"] }] } });

    writeRepositoryFile(world.repositoryDir, "new/b.ts", "// Beta changed.\n");
    commitAll(world.repositoryDir, "header");
    const changed = await shownOverviews(world);
    expect(changed.get("new")!.stale).toEqual([{ kind: "header_changed", path: "new/b.ts" }]);
    expect(changed.get("new/sub")!.stale).toEqual([]);
  });

  test("follow nowhere when its files went to two places", async () => {
    const world = await createDescribedWorld();
    git(world.repositoryDir, "mv", "old/a.ts", "x/a.ts");
    git(world.repositoryDir, "mv", "old/b.ts", "y/b.ts");
    commitAll(world.repositoryDir, "split");
    git(world.repositoryDir, "rm", "-rq", "old");
    commitAll(world.repositoryDir, "delete the rest");

    const overviews = await shownOverviews(world);
    expect([overviews.get("x"), overviews.get("y")]).toEqual([null, null]);
  });
});

describe("the directories read", () => {
  /** `createNotedWorld` with a directory without overview and one whose overview is current, then an uncommitted header and a deleted file. */
  async function createChangedWorld(): Promise<World & { commit: string }> {
    const world = await createNotedWorld();
    writeRepositoryFile(world.repositoryDir, "bare/d.ts", "// Delta.\n");
    writeRepositoryFile(world.repositoryDir, "calm/e.ts", "// Epsilon.\n");
    const commit = commitAll(world.repositoryDir, "third");
    await writeFirstOverview(world, "calm");
    writeRepositoryFile(world.repositoryDir, "src/a.ts", "/** Alpha on disk. */\n");
    rmSync(join(world.repositoryDir, "src/lib/c.ts"));
    return { ...world, commit };
  }

  test("its directories equal those of the whole read and its headers cover the tree's files, at a commit and on a changed working tree", async () => {
    const { repositoryDir, options, commit } = await createChangedWorld();

    for (const readOptions of [{ ...options, commit }, options]) {
      const { directories, headers } = await readDirectories(repositoryDir, readOptions);
      const snapshot = await readRepository(repositoryDir, readOptions);
      expect(directories).toEqual(snapshot.directories);
      expect([...headers.keys()].sort()).toEqual(snapshot.files.map((file) => file.path));

      const staleKinds = Object.fromEntries(directories.map(({ path, overview }) => [path, overview?.stale.map((reason) => reason.kind) ?? null]));
      expect(staleKinds).toMatchObject({ bare: null, calm: [] });
      expect(staleKinds["src/lib"]).toEqual(expect.arrayContaining(["header_changed", "file_added"]));
      expect(staleKinds["src"]).toContain("child_overview_replaced");
    }
    const atCommit = await readDirectories(repositoryDir, { ...options, commit });
    const onDisk = await readDirectories(repositoryDir, options);
    expect([atCommit.headers.get("src/a.ts"), onDisk.headers.get("src/a.ts")]).toEqual(["Alpha.", "Alpha on disk."]);
    expect(onDisk.headers.get("src/lib/c.ts")).toBeNull();
  });

  test("a malformed note log does not fail it, a malformed overview log rejects with store_malformed", async () => {
    const world = await createNotedWorld();
    const { directories } = await readRepository(world.repositoryDir, world.options);
    await damageLog(world, "notes", "src", "a.ts.jsonl");
    expect((await readDirectories(world.repositoryDir, world.options)).directories).toEqual(directories);

    await damageLog(world, "overviews", "src.jsonl");
    await expect(readDirectories(world.repositoryDir, world.options)).rejects.toMatchObject({ code: "store_malformed" });
  });
});
