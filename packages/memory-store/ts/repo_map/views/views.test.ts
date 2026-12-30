/** Tests of the map's views: what the repository index, directory views and file views answer at each detail level. */
import { afterEach, describe, expect, test } from "bun:test";
import {
  cleanUpTestWorld,
  commitAll,
  createCommittedRepository,
  createRepository,
  createTemporaryDirectory,
  writeRepositoryFile,
  writeTestNote,
  writeTestOverview,
} from "../module-map/test-support.ts";
import type { Author, StoreOptions } from "../types.ts";
import type { FileInterface } from "../notes/types.ts";
import { folderIdsOf } from "../folder-ids.ts";
import type { DirectoryMapView, FileMapView, MapDetail, MapViewEntry, MapViewRequest, TestDirectoryView } from "./types.ts";
import { readMapViews, readRepositoryIndex } from "./views.ts";

afterEach(cleanUpTestWorld);

const coder: Author = { role: "coder", id: "c-1" };

const directoryRequests = (paths: string[], detail: MapDetail) => paths.map((path): MapViewRequest => ({ kind: "directory", path, detail }));
const fileRequests = (paths: string[], detail: MapDetail) => paths.map((path): MapViewRequest => ({ kind: "file", path, detail }));

interface World {
  repositoryDir: string;
  options: StoreOptions;
  firstCommit: string;
}

/**
 * A committed repository with notes and overviews:
 * - "" and "app" with a stale overview, "lib" with a current one, "lib/deep" and "shared" unexplored
 * - app/main.ts imports lib/util.ts; lib/util.ts imports lib/deep/x.ts (inside lib) and shared/s.ts
 */
async function createWorld(): Promise<World> {
  const { repositoryDir, commit: firstCommit } = createCommittedRepository({
    "README.md": "# Readme\n",
    "app/main.ts": 'import { util } from "../lib/util";\n',
    "lib/util.ts": 'import { x } from "./deep/x";\nimport { s } from "../shared/s";\nexport const util = x + s;\n',
    "lib/plain.ts": "// Plain.\nexport const plain = 1;\n",
    "lib/util.test.ts": 'import "./util";\n',
    "lib/deep/x.ts": "export const x = 1;\n",
    "shared/s.ts": "export const s = 1;\n",
  });
  const world = { repositoryDir, options: { store: "repo", root: createTemporaryDirectory() }, firstCommit };

  await noteFile(world, "lib/util.ts", "Joins x and s.", "Start of the lib.");
  await noteFile(world, "app/main.ts", "The app.");
  const writeOptions = { ...world.options, author: coder };
  await writeTestOverview(repositoryDir, "", { summary: "The root." }, writeOptions);
  await writeTestOverview(repositoryDir, "app", { summary: "The app.", description: "Runs the app." }, writeOptions);
  await writeTestOverview(repositoryDir, "lib", { summary: "The library.", description: "Shared helpers." }, writeOptions);
  writeRepositoryFile(repositoryDir, "app/extra.ts", "export const extra = 1;\n");
  commitAll(repositoryDir, "second");
  return world;
}

/** The directories of `createWorld` with their IDs. */
const WORLD_IDS = folderIdsOf(["", "app", "lib", "lib/deep", "shared"]);
const worldId = (directory: string): string => WORLD_IDS.get(directory)!;

async function noteFile(world: World, path: string, summary: string, entry?: string): Promise<void> {
  await writeTestNote(world.repositoryDir, path, { summary, description: `About ${path}.`, entry }, { ...world.options, author: coder });
}

function asDirectory(entry: MapViewEntry | undefined): DirectoryMapView {
  if (entry?.kind !== "directory") throw new Error(`expected a directory view, got ${JSON.stringify(entry)}`);
  return entry;
}

function asFile(entry: MapViewEntry | undefined): FileMapView {
  if (entry?.kind !== "file") throw new Error(`expected a file view, got ${JSON.stringify(entry)}`);
  return entry;
}

describe("the repository index", () => {
  test("every directory, sorted, with ID, state and summary", async () => {
    const world = await createWorld();
    const index = await readRepositoryIndex(world.repositoryDir, world.options);

    expect(index.directories).toEqual([
      { path: "", id: worldId(""), state: "stale", summary: "The root." },
      { path: "app", id: worldId("app"), state: "stale", summary: "The app." },
      { path: "lib", id: worldId("lib"), state: "current", summary: "The library." },
      { path: "lib/deep", id: worldId("lib/deep"), state: "unexplored", summary: null },
      { path: "shared", id: worldId("shared"), state: "unexplored", summary: null },
    ]);
  });

  test("with files, each directory holds its own files only, sorted, with status, summary and entry", async () => {
    const world = await createWorld();
    const index = await readRepositoryIndex(world.repositoryDir, { ...world.options, files: true });

    const filesByDirectory = Object.fromEntries(index.directories.map((directory) => [directory.path, directory.files]));
    expect(filesByDirectory["lib"]).toEqual([
      { path: "lib/plain.ts", status: { state: "current" }, summary: "Plain." },
      { path: "lib/util.ts", status: { state: "current" }, summary: "Joins x and s.", entry: "Start of the lib." },
    ]);
    expect(filesByDirectory["lib/deep"]?.map((file) => file.path)).toEqual(["lib/deep/x.ts"]);
    expect(index.directories.every((directory) => directory.files !== undefined)).toBe(true);
  });
});

describe("the views", () => {
  test("a directory's summary is its overview's at every detail level, null without overview", async () => {
    const world = await createWorld();
    const summaryAt = async (directory: string, detail: MapDetail) => {
      const [view] = await readMapViews(world.repositoryDir, directoryRequests([directory], detail), world.options);
      return asDirectory(view).summary;
    };

    for (const detail of ["short", "reduced", "full"] as const) {
      expect(await summaryAt("", detail)).toBe("The root.");
      expect(await summaryAt("lib", detail)).toBe("The library.");
      expect(await summaryAt("shared", detail)).toBeNull();
    }
    const index = await readRepositoryIndex(world.repositoryDir, world.options);
    expect(index.directories.find((directory) => directory.path === "")?.summary).toBe("The root.");
  });

  test("each detail level holds its fields for files and directories", async () => {
    const world = await createWorld();
    const read = (detail: MapDetail) =>
      Promise.all([
        readMapViews(world.repositoryDir, fileRequests(["lib/util.ts"], detail), world.options),
        readMapViews(world.repositoryDir, directoryRequests(["lib"], detail), world.options),
      ]);

    const [[shortFile], [shortDirectory]] = await read("short");
    const fileLine = { path: "lib/util.ts", status: { state: "current" }, summary: "Joins x and s.", entry: "Start of the lib." } as const;
    const directoryLine = { path: "lib", id: worldId("lib"), state: "current", summary: "The library." } as const;
    expect(shortFile).toEqual({ kind: "file", ...fileLine, directoryId: worldId("lib") });
    expect(shortDirectory).toEqual({
      kind: "directory",
      ...directoryLine,
      files: [{ path: "lib/plain.ts", status: { state: "current" }, summary: "Plain." }, fileLine],
    });

    const [[reducedFile], [reducedDirectory]] = await read("reduced");
    const { note, ...reducedFileLine } = asFile(reducedFile);
    const { overview, ...reducedDirectoryLine } = asDirectory(reducedDirectory);
    expect(reducedFileLine).toEqual(asFile(shortFile));
    expect(note?.description).toBe("About lib/util.ts.");
    expect(reducedDirectoryLine).toEqual({ kind: "directory", ...directoryLine });
    expect(overview?.parts.description).toBe("Shared helpers.");

    const [[fullFile], [fullDirectory]] = await read("full");
    expect(asFile(fullFile).full?.note).toEqual(note!);
    expect(asDirectory(fullDirectory).full?.overview).toEqual(overview!);
  });

  test("files and directories at different levels in one call answer in request order, each as a call of its own does", async () => {
    const world = await createWorld();
    const mixes: MapViewRequest[][] = [
      [...fileRequests(["app/main.ts"], "reduced"), ...directoryRequests(["lib"], "short"), ...fileRequests(["absent.ts"], "short"), ...directoryRequests(["app"], "reduced")],
      [...directoryRequests(["app"], "short"), ...fileRequests(["lib/util.ts"], "full"), ...directoryRequests([""], "reduced"), ...fileRequests(["lib/util.ts"], "short")],
      [...fileRequests(["lib/util.ts"], "full"), ...directoryRequests(["lib"], "full"), ...directoryRequests(["lib"], "short"), ...fileRequests(["shared/s.ts"], "reduced")],
    ];

    for (const requests of mixes) {
      const together = await readMapViews(world.repositoryDir, requests, world.options);
      const oneByOne = await Promise.all(requests.map((request) => readMapViews(world.repositoryDir, [request], world.options)));
      expect(together.map(({ path }) => path)).toEqual(requests.map(({ path }) => path));
      expect(together).toEqual(oneByOne.flat());
    }
  });

  test("a file without note and a directory without overview hold null at reduced", async () => {
    const world = await createWorld();
    const requests = [...fileRequests(["lib/plain.ts"], "reduced"), ...directoryRequests(["shared"], "reduced")];
    const [file, directory] = await readMapViews(world.repositoryDir, requests, world.options);

    expect(asFile(file).note).toBeNull();
    expect(asDirectory(directory).overview).toBeNull();
  });

  test("request order and duplicates are kept; paths that are no directory or file of the map are unknown alone", async () => {
    const world = await createWorld();
    const directories = ["lib", "absent", "lib/", "lib/util.ts", "", "lib"];
    const files = ["lib/util.ts", "lib/util.test.ts", "absent.ts", "lib", "app/main.ts", "lib/util.ts"];

    for (const detail of ["short", "full"] as const) {
      const directoryViews = await readMapViews(world.repositoryDir, directoryRequests(directories, detail), world.options);
      expect(directoryViews.map((entry) => [entry.kind, entry.path])).toEqual([
        ["directory", "lib"],
        ["unknown", "absent"],
        ["unknown", "lib/"],
        ["unknown", "lib/util.ts"],
        ["directory", ""],
        ["directory", "lib"],
      ]);

      const fileViews = await readMapViews(world.repositoryDir, fileRequests(files, detail), world.options);
      expect(fileViews.map((entry) => [entry.kind, entry.path])).toEqual([
        ["file", "lib/util.ts"],
        ["test-file", "lib/util.test.ts"],
        ["unknown", "absent.ts"],
        ["unknown", "lib"],
        ["file", "app/main.ts"],
        ["file", "lib/util.ts"],
      ]);
    }
  });

  test("a directory's full view: subdirectories, files, entry points, and imports across subtrees only", async () => {
    const world = await createWorld();
    const [lib] = await readMapViews(world.repositoryDir, directoryRequests(["lib"], "full"), world.options);
    const full = asDirectory(lib).full!;

    expect(full.subdirectories).toEqual([{ path: "lib/deep", id: worldId("lib/deep"), state: "unexplored", summary: null }]);
    expect(full.files.map((file) => file.path)).toEqual(["lib/plain.ts", "lib/util.ts"]);
    expect(full.entryPoints).toEqual(["lib/util.ts"]);
    expect(full.importsFrom).toEqual([{ path: "shared", id: worldId("shared") }]);
    expect(full.importedBy).toEqual([{ path: "app", id: worldId("app") }]);

    const [root] = await readMapViews(world.repositoryDir, directoryRequests([""], "full"), world.options);
    expect(asDirectory(root).full).toMatchObject({ importsFrom: [], importedBy: [] });
  });

  test("a files request at full carries content hash and importers", async () => {
    const world = await createWorld();
    const [util] = await readMapViews(world.repositoryDir, fileRequests(["lib/util.ts"], "full"), world.options);
    const full = asFile(util).full!;

    expect(full.contentHash).toEqual(expect.any(String));
    expect(full.importedBy).toEqual(["app/main.ts"]);
    expect(full.imports).toEqual(["lib/deep/x.ts", "shared/s.ts"]);
  });

  test("a read at a commit answers that commit's tree", async () => {
    const world = await createWorld();
    const atFirst = { ...world.options, commit: world.firstCommit };

    const [extraNow] = await readMapViews(world.repositoryDir, fileRequests(["app/extra.ts"], "short"), world.options);
    const [extraAtFirst] = await readMapViews(world.repositoryDir, fileRequests(["app/extra.ts"], "full"), atFirst);
    const [appAtFirst] = await readMapViews(world.repositoryDir, directoryRequests(["app"], "full"), atFirst);
    const indexAtFirst = await readRepositoryIndex(world.repositoryDir, { ...atFirst, files: true });

    expect(extraNow?.kind).toBe("file");
    expect(extraAtFirst).toEqual({ kind: "unknown", path: "app/extra.ts" });
    expect(asDirectory(appAtFirst).full?.files.map((file) => file.path)).toEqual(["app/main.ts"]);
    const appFilesAtFirst = indexAtFirst.directories.find((directory) => directory.path === "app")?.files;
    expect(appFilesAtFirst?.map((file) => file.path)).toEqual(["app/main.ts"]);
  });
});

/**
 * A committed repository with tests: a colocated one in lib, a test folder lib/test with a helper, a fixture and a
 * nested folder, and a test folder below lib/deep. "lib" and "lib/deep" are directories of the map.
 */
function createTestsWorld() {
  const { repositoryDir, commit } = createCommittedRepository({
    "lib/a.ts": "export const a = 1;\n",
    "lib/a.test.ts": "// Tests a.\n\n// More.\n",
    "lib/deep/x.ts": "export const x = 1;\n",
    "lib/deep/tests/x.ts": "export const nested = 1;\n",
    "lib/test/a.test.ts": "export {};\n",
    "lib/test/fixture.json": "{}\n",
    "lib/test/support/world.ts": "// Builds the world of\n// the tests.\nexport const world = 1;\n",
    "lib/test/support/__init__.py": "",
  });
  return { repositoryDir, commit, options: { store: "repo", root: createTemporaryDirectory() } };
}

/** The directories of `createTestsWorld` with their IDs, those the map leaves out included. */
const TESTS_WORLD_IDS = folderIdsOf(["", "lib", "lib/deep", "lib/deep/tests", "lib/test", "lib/test/support"]);
const testsWorldId = (directory: string): string => TESTS_WORLD_IDS.get(directory)!;

describe("the views of tests", () => {
  test("index, directory, file and test views show the ID of a directory among all of the tree, those the map leaves out included", async () => {
    const { repositoryDir, options } = createTestsWorld();
    const requests = [
      ...directoryRequests(["lib"], "short"),
      ...directoryRequests(["lib"], "reduced"),
      ...directoryRequests(["lib"], "full"),
      ...directoryRequests(["lib/test"], "short"),
      ...fileRequests(["lib/a.ts"], "short"),
      ...fileRequests(["lib/a.ts"], "full"),
    ];

    const index = await readRepositoryIndex(repositoryDir, options);
    const views = await readMapViews(repositoryDir, requests, options);
    const [shortFile, fullFile] = await readMapViews(repositoryDir, requests.slice(-2), options);

    expect(index.directories.map(({ path, id }) => [path, id])).toEqual(["", "lib", "lib/deep"].map((path) => [path, testsWorldId(path)]));
    const ids = views.map((view) => (view.kind === "directory" || view.kind === "test-directory" ? view.id : asFile(view).directoryId));
    expect(ids).toEqual(["lib", "lib", "lib", "lib/test", "lib", "lib"].map(testsWorldId));
    expect([asFile(shortFile).directoryId, asFile(fullFile).directoryId]).toEqual([testsWorldId("lib"), testsWorldId("lib")]);
  });

  test("a colocated test and a helper in a test folder are test files with their header line, at a commit too", async () => {
    const { repositoryDir, commit, options } = createTestsWorld();
    const files = ["lib/a.test.ts", "lib/test/support/world.ts", "lib/test/a.test.ts"];
    writeRepositoryFile(repositoryDir, "lib/a.test.ts", "// Changed.\n");

    const entries = await readMapViews(repositoryDir, fileRequests(files, "full"), { ...options, commit });

    expect(entries).toEqual([
      { kind: "test-file", path: "lib/a.test.ts", directoryId: testsWorldId("lib"), summary: "Tests a." },
      { kind: "test-file", path: "lib/test/support/world.ts", directoryId: testsWorldId("lib/test/support"), summary: "Builds the world of the tests." },
      { kind: "test-file", path: "lib/test/a.test.ts", directoryId: testsWorldId("lib/test"), summary: null },
    ]);
  });

  test("a test directory gives its helpers from below it and the count of the rest", async () => {
    const { repositoryDir, options } = createTestsWorld();
    const helpers = [{ path: "lib/test/support/world.ts", summary: "Builds the world of the tests." }];

    const [short] = await readMapViews(repositoryDir, directoryRequests(["lib/test"], "short"), options);
    const [full] = await readMapViews(repositoryDir, directoryRequests(["lib/test"], "full"), options);

    expect(short).toEqual({ kind: "test-directory", path: "lib/test", id: testsWorldId("lib/test"), helpers, testFileCount: 3 });
    expect((full as TestDirectoryView).testFiles).toEqual([
      { path: "lib/test/a.test.ts", summary: null },
      { path: "lib/test/fixture.json", summary: null },
    ]);
  });

  test("a directory at full names the topmost test directories nearest to it", async () => {
    const { repositoryDir, options } = createTestsWorld();

    const entries = await readMapViews(repositoryDir, directoryRequests(["", "lib", "lib/deep"], "full"), options);

    expect(entries.map((entry) => asDirectory(entry).testDirectories)).toEqual([
      undefined,
      [{ path: "lib/test", id: testsWorldId("lib/test") }],
      [{ path: "lib/deep/tests", id: testsWorldId("lib/deep/tests") }],
    ]);
  });

  test("a path that is not tracked stays unknown", async () => {
    const { repositoryDir, options } = createTestsWorld();
    writeRepositoryFile(repositoryDir, "lib/new.test.ts", "");

    const [file] = await readMapViews(repositoryDir, fileRequests(["lib/new.test.ts"], "short"), options);
    const [directory] = await readMapViews(repositoryDir, directoryRequests(["lib/tests"], "short"), options);

    expect([file?.kind, directory?.kind]).toEqual(["unknown", "unknown"]);
  });
});

/**
 * A committed repository for interface rows:
 * - app/main.ts imports add, zed of lib/a.ts and deep of lib/deep/d.ts; app/other.ts imports add of lib/a.ts, zed of
 *   lib/deep/d.ts and lib/deep/d.ts whole
 * - lib/b.ts imports Box of lib/a.ts (same directory: a row of the file, none of the directory lib), deep of lib/deep/d.ts and inner of lib/deep/inner.ts
 *   (inside the subtree of lib only)
 */
function createInterfaceWorld(): { repositoryDir: string; options: StoreOptions } {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "lib/a.ts", "/** Adds. */\nexport function add(left: number, right: number): number {\n  return left + right;\n}\nexport const zed = 1;\nexport class Box {}\n");
  writeRepositoryFile(repositoryDir, "lib/deep/d.ts", "export const deep = 1;\nexport const zed = 2;\n");
  writeRepositoryFile(repositoryDir, "lib/deep/inner.ts", "export const inner = 1;\n");
  writeRepositoryFile(repositoryDir, "lib/b.ts", 'import { Box } from "./a";\nimport { deep } from "./deep/d";\nimport { inner } from "./deep/inner";\n');
  writeRepositoryFile(repositoryDir, "app/main.ts", 'import { add, zed } from "../lib/a";\nimport { deep } from "../lib/deep/d";\n');
  writeRepositoryFile(repositoryDir, "app/other.ts", 'import { add } from "../lib/a";\nimport { zed } from "../lib/deep/d";\nimport * as d from "../lib/deep/d";\n');
  commitAll(repositoryDir, "first");
  return { repositoryDir, options: { store: "repo", root: createTemporaryDirectory() } };
}

function rowsOf(interfaces: FileInterface[] | undefined): string[] {
  if (interfaces === undefined) throw new Error("expected interfaces");
  return interfaces.map((row) => `${row.path} ${row.name} ×${row.importedBy.length}`);
}

describe("the interfaces of the views", () => {
  test("a file's full view lists its rows most imported first, then by name", async () => {
    const world = createInterfaceWorld();
    const [a, d] = await readMapViews(world.repositoryDir, fileRequests(["lib/a.ts", "lib/deep/d.ts"], "full"), world.options);

    expect(rowsOf(asFile(a).interfaces)).toEqual(["lib/a.ts add ×2", "lib/a.ts Box ×1", "lib/a.ts zed ×1"]);
    expect(asFile(a).interfaces?.[0]).toMatchObject({ kind: "function", line: 2, description: "Adds.", importedBy: ["app/main.ts", "app/other.ts"] });
    expect(rowsOf(asFile(d).interfaces)).toEqual(["lib/deep/d.ts deep ×2", "lib/deep/d.ts zed ×1"]);
  });

  test("a directory's full view rolls up its subtree's rows imported from outside it, by count, name and path", async () => {
    const world = createInterfaceWorld();
    const [lib, deep] = await readMapViews(world.repositoryDir, directoryRequests(["lib", "lib/deep"], "full"), world.options);

    expect(rowsOf(asDirectory(lib).interfaces)).toEqual([
      "lib/a.ts add ×2",
      "lib/deep/d.ts deep ×1",
      "lib/a.ts zed ×1",
      "lib/deep/d.ts zed ×1",
    ]);
    expect(asDirectory(lib).interfaces?.[1]?.importedBy).toEqual(["app/main.ts"]);
    expect(rowsOf(asDirectory(deep).interfaces)).toEqual([
      "lib/deep/d.ts deep ×2",
      "lib/deep/inner.ts inner ×1",
      "lib/deep/d.ts zed ×1",
    ]);
  });

  test("the root's full view has no rows", async () => {
    const world = createInterfaceWorld();
    const [root] = await readMapViews(world.repositoryDir, directoryRequests([""], "full"), world.options);
    expect(asDirectory(root).interfaces).toEqual([]);
  });

  test("views at short and reduced have no interfaces key; unknown paths are answered as before", async () => {
    const world = createInterfaceWorld();
    for (const detail of ["short", "reduced"] as const) {
      const [file] = await readMapViews(world.repositoryDir, fileRequests(["lib/a.ts"], detail), world.options);
      const [directory] = await readMapViews(world.repositoryDir, directoryRequests(["lib"], detail), world.options);
      expect(file).not.toHaveProperty("interfaces");
      expect(directory).not.toHaveProperty("interfaces");
    }
    const fileViews = await readMapViews(world.repositoryDir, fileRequests(["absent.ts"], "full"), world.options);
    const directoryViews = await readMapViews(world.repositoryDir, directoryRequests(["absent"], "full"), world.options);
    expect([...fileViews, ...directoryViews]).toEqual([
      { kind: "unknown", path: "absent.ts" },
      { kind: "unknown", path: "absent" },
    ]);
  });
});
