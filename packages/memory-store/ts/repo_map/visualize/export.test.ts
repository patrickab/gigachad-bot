/**
 * Tests of the viewer's static copy: its fixed layout, graph.js as the StaticDocument with graphs, pages and search
 * indexes, refusals and a second export into the same directory.
 */
import { afterEach, expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { resolveStore } from "../index.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { exportViewer } from "./export.ts";
import { readMapGraph, readNodePage, readRepositorySearchIndex } from "./graph.ts";
import type { NodePage, StaticDocument, ViewerAssets } from "./types.ts";

afterEach(cleanUpTestWorld);

const ASSETS: ViewerAssets = {
  page: "<p>served</p>",
  staticPage: "<p>static</p>",
  clientJs: "client();",
  stylesCss: "body {}",
  vendor: { "lib.min.js": "lib();", "LICENSE.lib.txt": "licence" },
};

/** A committed repository with two files, recorded under `name` in `root`; answer its checkout. */
async function createRecordedRepository(root: string, name: string): Promise<string> {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "src/a.ts", 'import { b } from "./b";\n');
  writeRepositoryFile(repositoryDir, "src/b.ts", "export const b = 1;\n");
  commitAll(repositoryDir, "initial");
  await resolveStore(repositoryDir, { store: name, root });
  return repositoryDir;
}

/** Run graph.js as a classic script against a stand-in window; answer what it assigned. */
function runStaticScript(script: string): StaticDocument {
  const window: { REPO_MAP_STATIC?: StaticDocument } = {};
  new Function("window", script)(window);
  return window.REPO_MAP_STATIC!;
}

function readStaticDocument(outputDir: string): StaticDocument {
  return runStaticScript(readFileSync(join(outputDir, "graph.js"), "utf8"));
}

/** The page of every node of the repository's graph, each read on its own as the server reads it. */
async function pagesOf(repositoryDir: string, name: string, root: string): Promise<Record<string, NodePage>> {
  const graph = await readMapGraph(repositoryDir, { store: name, root });
  const pages = await Promise.all(graph.nodes.map(async (node) => [node.id, await readNodePage(repositoryDir, node.id, { store: name, root })]));
  return Object.fromEntries(pages);
}

/** Every file below `directory` with its content, by relative path. */
function directoryContents(directory: string): Record<string, string> {
  const entries = readdirSync(directory, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  return Object.fromEntries(entries.map((entry) => {
    const path = join(entry.parentPath, entry.name);
    return [path.slice(directory.length + 1), readFileSync(path, "utf8")];
  }));
}

test("exportViewer writes exactly the layout's files, graph.js being the single assignment of window.REPO_MAP_STATIC", async () => {
  const root = createTemporaryDirectory();
  await createRecordedRepository(root, "alpha");
  const outputDir = join(createTemporaryDirectory(), "copy", "nested");

  await exportViewer({ repository: null, outputDir, assets: ASSETS, root });

  expect(readdirSync(outputDir).sort()).toEqual(["client.js", "graph.js", "index.html", "styles.css", "vendor"]);
  expect(readdirSync(join(outputDir, "vendor")).sort()).toEqual(["LICENSE.lib.txt", "lib.min.js"]);
  expect(readFileSync(join(outputDir, "index.html"), "utf8")).toBe(ASSETS.staticPage);
  expect(readFileSync(join(outputDir, "client.js"), "utf8")).toBe(ASSETS.clientJs);
  expect(readFileSync(join(outputDir, "styles.css"), "utf8")).toBe(ASSETS.stylesCss);
  expect(readFileSync(join(outputDir, "vendor", "lib.min.js"), "utf8")).toBe("lib();");
  expect(readFileSync(join(outputDir, "vendor", "LICENSE.lib.txt"), "utf8")).toBe("licence");
  const script = readFileSync(join(outputDir, "graph.js"), "utf8");
  expect(script.trimEnd().split("\n")).toHaveLength(1);
  expect(script.startsWith("window.REPO_MAP_STATIC = ")).toBe(true);
});

test("without a repository the copy lists every known repository with a graph per available one", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const betaDir = await createRecordedRepository(root, "beta");
  const goneDir = await createRecordedRepository(root, "gone");
  rmSync(goneDir, { recursive: true, force: true });
  const outputDir = createTemporaryDirectory();

  await exportViewer({ repository: null, outputDir, assets: ASSETS, root });

  expect(readStaticDocument(outputDir)).toEqual({
    repositories: [
      { name: "alpha", checkoutDir: alphaDir, isAvailable: true },
      { name: "beta", checkoutDir: betaDir, isAvailable: true },
      { name: "gone", checkoutDir: goneDir, isAvailable: false },
    ],
    graphs: {
      alpha: await readMapGraph(alphaDir, { store: "alpha", root }),
      beta: await readMapGraph(betaDir, { store: "beta", root }),
    },
    openRepository: null,
    pages: { alpha: await pagesOf(alphaDir, "alpha", root), beta: await pagesOf(betaDir, "beta", root) },
    searchIndexes: { alpha: await readRepositorySearchIndex("alpha", root), beta: await readRepositorySearchIndex("beta", root) },
  });
  expect(Object.keys(readStaticDocument(outputDir).pages.alpha!)).toEqual(["/", "src/", "src/a.ts", "src/b.ts"]);
});

test("with a name the copy holds that entry and its graph and opens on it", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  await createRecordedRepository(root, "beta");
  const outputDir = createTemporaryDirectory();

  await exportViewer({ repository: "alpha", outputDir, assets: ASSETS, root });

  expect(readStaticDocument(outputDir)).toEqual({
    repositories: [{ name: "alpha", checkoutDir: alphaDir, isAvailable: true }],
    graphs: { alpha: await readMapGraph(alphaDir, { store: "alpha", root }) },
    openRepository: "alpha",
    pages: { alpha: await pagesOf(alphaDir, "alpha", root) },
    searchIndexes: { alpha: await readRepositorySearchIndex("alpha", root) },
  });
});

test("an unknown name and a failing read reject and leave the directory as it was", async () => {
  const root = createTemporaryDirectory();
  await createRecordedRepository(root, "alpha");
  const outputDir = createTemporaryDirectory();
  await exportViewer({ repository: null, outputDir, assets: ASSETS, root });
  const contentsBefore = directoryContents(outputDir);
  const brokenDir = await createRecordedRepository(root, "broken");
  const { directory } = await resolveStore(brokenDir, { store: "broken", root });
  writeRepositoryFile(directory, "overviews.jsonl", "not json\n");
  const changedAssets: ViewerAssets = { ...ASSETS, staticPage: "<p>changed</p>" };

  await expect(exportViewer({ repository: "missing", outputDir, assets: changedAssets, root })).rejects.toThrow();
  await expect(exportViewer({ repository: "broken", outputDir, assets: changedAssets, root })).rejects.toThrow();
  await expect(exportViewer({ repository: null, outputDir, assets: changedAssets, root })).rejects.toThrow();

  expect(directoryContents(outputDir)).toEqual(contentsBefore);
});

test("a second export replaces the layout's files and leaves another file alone", async () => {
  const root = createTemporaryDirectory();
  const repositoryDir = await createRecordedRepository(root, "alpha");
  const outputDir = createTemporaryDirectory();
  await exportViewer({ repository: "alpha", outputDir, assets: ASSETS, root });
  writeFileSync(join(outputDir, "notes.txt"), "mine");
  writeRepositoryFile(repositoryDir, "src/c.ts", "export const c = 1;\n");
  commitAll(repositoryDir, "add c");

  const changedAssets: ViewerAssets = { ...ASSETS, staticPage: "<p>static 2</p>", clientJs: "client2();", vendor: { "lib.min.js": "lib2();" } };
  await exportViewer({ repository: "alpha", outputDir, assets: changedAssets, root });

  expect(readFileSync(join(outputDir, "index.html"), "utf8")).toBe("<p>static 2</p>");
  expect(readFileSync(join(outputDir, "client.js"), "utf8")).toBe("client2();");
  expect(readFileSync(join(outputDir, "vendor", "lib.min.js"), "utf8")).toBe("lib2();");
  const exportedGraph = readStaticDocument(outputDir).graphs.alpha!;
  expect(exportedGraph.nodes.map((node) => node.id)).toContain("src/c.ts");
  expect(readFileSync(join(outputDir, "notes.txt"), "utf8")).toBe("mine");
  expect(existsSync(join(outputDir, "vendor", "LICENSE.lib.txt"))).toBe(true);
});
