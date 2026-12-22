import { afterEach, describe, expect, test } from "bun:test";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { readCurrentBaselines } from "../notes/read.ts";
import { appendNote } from "../notes/versions.ts";
import { writeOverview } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import type { Author, OverviewPartsWrite, StoreOptions } from "../types.ts";
import type { FileInterface } from "../notes/types.ts";
import type { DirectoryMapView, FileMapView, MapViewEntry } from "./types.ts";
import { readMapViews, readRepositoryIndex } from "./views.ts";

afterEach(cleanUpTestWorld);

const coder: Author = { role: "coder", id: "c-1" };

interface World {
  repositoryDir: string;
  options: StoreOptions;
  firstCommit: string;
}

/**
 * A committed repository with notes and overviews:
 * - "" free prose and "app" structured, both stale by a new file in app, "lib" structured and current, "lib/deep" and "shared" unexplored
 * - app/main.ts imports lib/util.ts; lib/util.ts imports lib/deep/x.ts (inside lib) and shared/s.ts
 */
async function createWorld(): Promise<World> {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "README.md", "# Readme\n");
  writeRepositoryFile(repositoryDir, "app/main.ts", 'import { util } from "../lib/util";\n');
  writeRepositoryFile(repositoryDir, "lib/util.ts", 'import { x } from "./deep/x";\nimport { s } from "../shared/s";\nexport const util = x + s;\n');
  writeRepositoryFile(repositoryDir, "lib/plain.ts", "// Plain.\nexport const plain = 1;\n");
  writeRepositoryFile(repositoryDir, "lib/util.test.ts", 'import "./util";\n');
  writeRepositoryFile(repositoryDir, "lib/deep/x.ts", "export const x = 1;\n");
  writeRepositoryFile(repositoryDir, "shared/s.ts", "export const s = 1;\n");
  const firstCommit = commitAll(repositoryDir, "first");
  const world = { repositoryDir, options: { store: "repo", root: createTemporaryDirectory() }, firstCommit };

  await noteFile(world, "lib/util.ts", "Joins x and s.", "Start of the lib.");
  await noteFile(world, "app/main.ts", "The app.");
  await writeOverview({ repositoryDir, ...world.options, author: coder, directory: "", base: null, text: "Free prose\nroot.\n\nSecond paragraph." });
  await writeStructuredOverview(world, "app", { summary: "The app.", description: "Runs the app." });
  await writeStructuredOverview(world, "lib", { summary: "The library.", description: "Shared helpers." });
  writeRepositoryFile(repositoryDir, "app/extra.ts", "export const extra = 1;\n");
  commitAll(repositoryDir, "second");
  return world;
}

async function noteFile(world: World, path: string, summary: string, entry?: string): Promise<void> {
  const store = await resolveStore(world.repositoryDir, world.options);
  const baselines = await readCurrentBaselines(world.repositoryDir, [path]);
  const content = { summary, description: `About ${path}.`, consumes: [], provides: [], invariants: [], state: [], facts: [], entry };
  await appendNote(store, { path, content, author: coder, baseline: baselines.get(path)! });
}

async function writeStructuredOverview(world: World, directory: string, parts: OverviewPartsWrite): Promise<void> {
  await writeOverview({ repositoryDir: world.repositoryDir, ...world.options, author: coder, directory, base: null, parts });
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
  test("every directory, sorted, with state and summary; free prose gives its first paragraph", async () => {
    const world = await createWorld();
    const index = await readRepositoryIndex(world.repositoryDir, world.options);

    expect(index.directories).toEqual([
      { path: "", state: "stale", summary: "Free prose root." },
      { path: "app", state: "stale", summary: "The app." },
      { path: "lib", state: "current", summary: "The library." },
      { path: "lib/deep", state: "unexplored", summary: null },
      { path: "shared", state: "unexplored", summary: null },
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
  test("a directory's summary is the structured summary, the first paragraph of free prose, or null without overview", async () => {
    const world = await createWorld();
    const summaryAt = async (directory: string, detail: "summary" | "description" | "full") => {
      const [view] = await readMapViews(world.repositoryDir, { directories: [directory], detail }, world.options);
      return asDirectory(view).summary;
    };

    for (const detail of ["summary", "description", "full"] as const) {
      expect(await summaryAt("", detail)).toBe("Free prose root.");
      expect(await summaryAt("lib", detail)).toBe("The library.");
      expect(await summaryAt("shared", detail)).toBeNull();
    }
    const index = await readRepositoryIndex(world.repositoryDir, world.options);
    expect(index.directories.find((directory) => directory.path === "")?.summary).toBe("Free prose root.");
  });

  test("each detail level holds its fields for files and directories", async () => {
    const world = await createWorld();
    const read = (detail: "summary" | "description" | "full") =>
      Promise.all([
        readMapViews(world.repositoryDir, { files: ["lib/util.ts"], detail }, world.options),
        readMapViews(world.repositoryDir, { directories: ["lib"], detail }, world.options),
      ]);

    const [[fileSummary], [directorySummary]] = await read("summary");
    expect(fileSummary).toEqual({ kind: "file", path: "lib/util.ts", status: { state: "current" }, summary: "Joins x and s.", entry: "Start of the lib." });
    expect(directorySummary).toEqual({ kind: "directory", path: "lib", state: "current", summary: "The library." });

    const [[fileDescription], [directoryDescription]] = await read("description");
    expect(fileDescription).toEqual({ ...fileSummary!, description: "About lib/util.ts." } as MapViewEntry);
    expect(directoryDescription).toEqual({ ...directorySummary!, description: "Shared helpers." } as MapViewEntry);

    const [[fileFull], [directoryFull]] = await read("full");
    expect(asFile(fileFull).description).toBe("About lib/util.ts.");
    expect(asFile(fileFull).full?.path).toBe("lib/util.ts");
    expect(asDirectory(directoryFull).description).toBe("Shared helpers.");
    expect(asDirectory(directoryFull).full?.overview?.parts.summary).toBe("The library.");
  });

  test("a file without note and a directory without overview have a null description", async () => {
    const world = await createWorld();
    const [file] = await readMapViews(world.repositoryDir, { files: ["lib/plain.ts"], detail: "description" }, world.options);
    const [directory] = await readMapViews(world.repositoryDir, { directories: ["shared"], detail: "description" }, world.options);

    expect(asFile(file).description).toBeNull();
    expect(asDirectory(directory).description).toBeNull();
  });

  test("request order and duplicates are kept; paths that are no directory or file of the map are unknown alone", async () => {
    const world = await createWorld();
    const directories = ["lib", "absent", "lib/", "lib/util.ts", "", "lib"];
    const files = ["lib/util.ts", "lib/util.test.ts", "absent.ts", "lib", "app/main.ts", "lib/util.ts"];

    for (const detail of ["summary", "full"] as const) {
      const directoryViews = await readMapViews(world.repositoryDir, { directories, detail }, world.options);
      expect(directoryViews.map((entry) => [entry.kind, entry.path])).toEqual([
        ["directory", "lib"],
        ["unknown", "absent"],
        ["unknown", "lib/"],
        ["unknown", "lib/util.ts"],
        ["directory", ""],
        ["directory", "lib"],
      ]);

      const fileViews = await readMapViews(world.repositoryDir, { files, detail }, world.options);
      expect(fileViews.map((entry) => [entry.kind, entry.path])).toEqual([
        ["file", "lib/util.ts"],
        ["unknown", "lib/util.test.ts"],
        ["unknown", "absent.ts"],
        ["unknown", "lib"],
        ["file", "app/main.ts"],
        ["file", "lib/util.ts"],
      ]);
    }
  });

  test("a directory's full view: subdirectories, files, entry points, and imports across subtrees only", async () => {
    const world = await createWorld();
    const [lib] = await readMapViews(world.repositoryDir, { directories: ["lib"], detail: "full" }, world.options);
    const full = asDirectory(lib).full!;

    expect(full.subdirectories).toEqual([{ path: "lib/deep", state: "unexplored", summary: null }]);
    expect(full.files.map((file) => file.path)).toEqual(["lib/plain.ts", "lib/util.ts"]);
    expect(full.entryPoints).toEqual(["lib/util.ts"]);
    expect(full.importsFrom).toEqual(["shared"]);
    expect(full.importedBy).toEqual(["app"]);

    const [root] = await readMapViews(world.repositoryDir, { directories: [""], detail: "full" }, world.options);
    expect(asDirectory(root).full).toMatchObject({ importsFrom: [], importedBy: [] });
  });

  test("a files request at full carries content hash and importers", async () => {
    const world = await createWorld();
    const [util] = await readMapViews(world.repositoryDir, { files: ["lib/util.ts"], detail: "full" }, world.options);
    const full = asFile(util).full!;

    expect(full.contentHash).toEqual(expect.any(String));
    expect(full.importedBy).toEqual(["app/main.ts"]);
    expect(full.imports).toEqual(["lib/deep/x.ts", "shared/s.ts"]);
  });

  test("a read at a commit answers that commit's tree", async () => {
    const world = await createWorld();
    const atFirst = { ...world.options, commit: world.firstCommit };

    const [extraNow] = await readMapViews(world.repositoryDir, { files: ["app/extra.ts"], detail: "summary" }, world.options);
    const [extraAtFirst] = await readMapViews(world.repositoryDir, { files: ["app/extra.ts"], detail: "full" }, atFirst);
    const [appAtFirst] = await readMapViews(world.repositoryDir, { directories: ["app"], detail: "full" }, atFirst);
    const indexAtFirst = await readRepositoryIndex(world.repositoryDir, { ...atFirst, files: true });

    expect(extraNow?.kind).toBe("file");
    expect(extraAtFirst).toEqual({ kind: "unknown", path: "app/extra.ts" });
    expect(asDirectory(appAtFirst).full?.files.map((file) => file.path)).toEqual(["app/main.ts"]);
    const appFilesAtFirst = indexAtFirst.directories.find((directory) => directory.path === "app")?.files;
    expect(appFilesAtFirst?.map((file) => file.path)).toEqual(["app/main.ts"]);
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

/** Each row as `path name ×count`, in the view's order. */
function rowsOf(interfaces: FileInterface[] | undefined): string[] {
  if (interfaces === undefined) throw new Error("expected interfaces");
  return interfaces.map((row) => `${row.path} ${row.name} ×${row.importedBy.length}`);
}

describe("the interfaces of the views", () => {
  test("a file's full view lists its rows most imported first, then by name", async () => {
    const world = createInterfaceWorld();
    const [a, d] = await readMapViews(world.repositoryDir, { files: ["lib/a.ts", "lib/deep/d.ts"], detail: "full" }, world.options);

    expect(rowsOf(asFile(a).interfaces)).toEqual(["lib/a.ts add ×2", "lib/a.ts Box ×1", "lib/a.ts zed ×1"]);
    expect(asFile(a).interfaces?.[0]).toMatchObject({ kind: "function", line: 2, description: "Adds.", importedBy: ["app/main.ts", "app/other.ts"] });
    expect(rowsOf(asFile(d).interfaces)).toEqual(["lib/deep/d.ts deep ×2", "lib/deep/d.ts zed ×1"]);
  });

  test("a directory's full view rolls up its subtree's rows imported from outside it, by count, name and path", async () => {
    const world = createInterfaceWorld();
    const [lib, deep] = await readMapViews(world.repositoryDir, { directories: ["lib", "lib/deep"], detail: "full" }, world.options);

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
    const [root] = await readMapViews(world.repositoryDir, { directories: [""], detail: "full" }, world.options);
    expect(asDirectory(root).interfaces).toEqual([]);
  });

  test("views at summary and description have no interfaces key; unknown paths are answered as before", async () => {
    const world = createInterfaceWorld();
    for (const detail of ["summary", "description"] as const) {
      const [file] = await readMapViews(world.repositoryDir, { files: ["lib/a.ts"], detail }, world.options);
      const [directory] = await readMapViews(world.repositoryDir, { directories: ["lib"], detail }, world.options);
      expect(file).not.toHaveProperty("interfaces");
      expect(directory).not.toHaveProperty("interfaces");
    }
    const fileViews = await readMapViews(world.repositoryDir, { files: ["absent.ts"], detail: "full" }, world.options);
    const directoryViews = await readMapViews(world.repositoryDir, { directories: ["absent"], detail: "full" }, world.options);
    expect([...fileViews, ...directoryViews]).toEqual([
      { kind: "unknown", path: "absent.ts" },
      { kind: "unknown", path: "absent" },
    ]);
  });
});
