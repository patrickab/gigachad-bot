import { afterEach, describe, expect, test } from "bun:test";
import { appendFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { readPage, writeOverview } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError, type Author, type StoreOptions } from "../types.ts";
import { readCurrentBaselines } from "./read.ts";
import { readDirectories, readRepository } from "./snapshot.ts";
import { appendNote } from "./versions.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";
const coder: Author = { role: "coder", id: "c-1" };

interface World {
  repositoryDir: string;
  options: StoreOptions;
}

/** A committed repository with sources, a test file, an excluded folder and nested folders, plus an empty store root. */
function createWorld(): World {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, ".repomapignore", "src/gen/\n");
  writeRepositoryFile(repositoryDir, "README.md", "# Readme\n");
  writeRepositoryFile(repositoryDir, "src/a.ts", '/** Alpha. */\nimport { b } from "./lib/b";\nimport { c } from "./lib/c";\n');
  writeRepositoryFile(repositoryDir, "src/a.test.ts", 'import "./a";\n');
  writeRepositoryFile(repositoryDir, "src/gen/out.ts", "// Generated.\n");
  writeRepositoryFile(repositoryDir, "src/lib/b.ts", "// Beta.\nexport const b = 1;\n");
  writeRepositoryFile(repositoryDir, "src/lib/c.ts", 'import { b } from "./b";\nexport const c = b;\n');
  writeRepositoryFile(repositoryDir, "src/gone.ts", "// Gone soon.\n");
  commitAll(repositoryDir, "initial");
  return { repositoryDir, options: { store: STORE, root: createTemporaryDirectory() } };
}

async function noteFiles(world: World, ...paths: string[]): Promise<void> {
  const store = await resolveStore(world.repositoryDir, world.options);
  const baselines = await readCurrentBaselines(world.repositoryDir, paths);
  for (const path of paths) {
    const content = { summary: `Note of ${path}.`, description: "", consumes: [], provides: [], invariants: [], state: [], facts: [] };
    await appendNote(store, { path, content, author: coder, baseline: baselines.get(path)! });
  }
}

async function writeFirstOverview(world: World, directory: string): Promise<void> {
  await writeOverview({ repositoryDir: world.repositoryDir, ...world.options, author: coder, directory, base: null, text: `About ${directory}.` });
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

test("the directories are the root and every folder with a shown file, each with the overview and stale reasons readPage gives at HEAD", async () => {
  const world = await createNotedWorld();
  const snapshot = await readRepository(world.repositoryDir, world.options);

  expect(snapshot.directories.map((directory) => directory.path)).toEqual(["", "src", "src/lib"]);
  for (const directory of snapshot.directories) {
    const page = await readPage(world.repositoryDir, directory.path, world.options);
    expect(directory.overview).toEqual(page.overview);
  }
  const libOverview = snapshot.directories.find((directory) => directory.path === "src/lib")?.overview;
  expect(libOverview?.stale.map((reason) => reason.kind)).toEqual(["header_changed", "file_added"]);
});

test("a directory without overview has null", async () => {
  const world = createWorld();
  const snapshot = await readRepository(world.repositoryDir, world.options);
  expect(snapshot.directories.map((directory) => directory.overview)).toEqual([null, null, null]);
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

async function expectStoreMalformed(read: Promise<unknown>): Promise<void> {
  const error = await read.catch((caught: unknown) => caught);
  expect(error).toBeInstanceOf(RepoMapError);
  expect((error as RepoMapError).code).toBe("store_malformed");
}

test("a store file holding git conflict marker lines rejects the read with store_malformed", async () => {
  const world = await createNotedWorld();
  await damageLog(world, "notes", "src", "a.ts.jsonl");
  await expectStoreMalformed(readRepository(world.repositoryDir, world.options));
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
    await expectStoreMalformed(readDirectories(world.repositoryDir, world.options));
  });
});
