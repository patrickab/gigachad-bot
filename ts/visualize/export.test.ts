/** Tests of the viewer's static copy: its fixed layout, graph.js as the document, and a second export into the same directory. */
import { afterEach, expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { exportViewer } from "./export.ts";
import { readMapGraph } from "./graph.ts";
import type { MapGraph, ViewerAssets } from "./types.ts";

afterEach(cleanUpTestWorld);

const ASSETS: ViewerAssets = {
  page: "<p>served</p>",
  staticPage: "<p>static</p>",
  clientJs: "client();",
  stylesCss: "body {}",
  vendor: { "lib.min.js": "lib();", "LICENSE.lib.txt": "licence" },
};

function createWorld(): { repositoryDir: string; storeOptions: { store: string; root: string } } {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "src/a.ts", 'import { b } from "./b";\n');
  writeRepositoryFile(repositoryDir, "src/b.ts", "export const b = 1;\n");
  commitAll(repositoryDir, "initial");
  return { repositoryDir, storeOptions: { store: "repo", root: createTemporaryDirectory() } };
}

/** Run graph.js as a classic script against a stand-in window; answer what it assigned. */
function runGraphScript(script: string): MapGraph {
  const window: { REPO_MAP_GRAPH?: MapGraph } = {};
  new Function("window", script)(window);
  return window.REPO_MAP_GRAPH!;
}

test("exportViewer writes exactly the contract's files into a directory it creates", async () => {
  const { repositoryDir, storeOptions } = createWorld();
  const outputDir = join(createTemporaryDirectory(), "copy", "nested");

  await exportViewer({ repositoryDir, outputDir, assets: ASSETS, storeOptions });

  expect(readdirSync(outputDir).sort()).toEqual(["client.js", "graph.js", "index.html", "styles.css", "vendor"]);
  expect(readdirSync(join(outputDir, "vendor")).sort()).toEqual(["LICENSE.lib.txt", "lib.min.js"]);
  expect(readFileSync(join(outputDir, "index.html"), "utf8")).toBe(ASSETS.staticPage);
  expect(readFileSync(join(outputDir, "client.js"), "utf8")).toBe(ASSETS.clientJs);
  expect(readFileSync(join(outputDir, "styles.css"), "utf8")).toBe(ASSETS.stylesCss);
  expect(readFileSync(join(outputDir, "vendor", "lib.min.js"), "utf8")).toBe("lib();");
  expect(readFileSync(join(outputDir, "vendor", "LICENSE.lib.txt"), "utf8")).toBe("licence");
});

test("graph.js is the single assignment of window.REPO_MAP_GRAPH to the repository's document", async () => {
  const { repositoryDir, storeOptions } = createWorld();
  const outputDir = createTemporaryDirectory();

  await exportViewer({ repositoryDir, outputDir, assets: ASSETS, storeOptions });

  const script = readFileSync(join(outputDir, "graph.js"), "utf8");
  expect(script.trimEnd().split("\n")).toHaveLength(1);
  expect(script.startsWith("window.REPO_MAP_GRAPH = ")).toBe(true);
  expect(runGraphScript(script)).toEqual(await readMapGraph(repositoryDir, storeOptions));
});

test("a second export replaces the copy's files and leaves another file alone", async () => {
  const { repositoryDir, storeOptions } = createWorld();
  const outputDir = createTemporaryDirectory();
  await exportViewer({ repositoryDir, outputDir, assets: ASSETS, storeOptions });
  writeFileSync(join(outputDir, "notes.txt"), "mine");
  writeRepositoryFile(repositoryDir, "src/c.ts", "export const c = 1;\n");
  commitAll(repositoryDir, "add c");

  const changedAssets: ViewerAssets = { ...ASSETS, staticPage: "<p>static 2</p>", clientJs: "client2();", vendor: { "lib.min.js": "lib2();" } };
  await exportViewer({ repositoryDir, outputDir, assets: changedAssets, storeOptions });

  expect(readFileSync(join(outputDir, "index.html"), "utf8")).toBe("<p>static 2</p>");
  expect(readFileSync(join(outputDir, "client.js"), "utf8")).toBe("client2();");
  expect(readFileSync(join(outputDir, "vendor", "lib.min.js"), "utf8")).toBe("lib2();");
  const exportedGraph = runGraphScript(readFileSync(join(outputDir, "graph.js"), "utf8"));
  expect(exportedGraph.nodes.map((node) => node.id)).toContain("src/c.ts");
  expect(readFileSync(join(outputDir, "notes.txt"), "utf8")).toBe("mine");
  expect(existsSync(join(outputDir, "vendor", "LICENSE.lib.txt"))).toBe(true);
});
