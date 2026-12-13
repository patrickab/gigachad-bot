import { afterEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { cleanUpTestWorld, createTemporaryDirectory } from "../module-map/test-support.ts";
import { syncRenderedFiles } from "./sync.ts";

afterEach(cleanUpTestWorld);

const pages = new Map([
  ["module-map.md", "root\n"],
  ["map/ts.md", "ts\n"],
  ["map/ts/cli.ts.md", "cli\n"],
  ["map/ts/render/sync.ts.md", "sync\n"],
]);

function writeOutFile(outDir: string, path: string, text: string): void {
  mkdirSync(dirname(join(outDir, path)), { recursive: true });
  writeFileSync(join(outDir, path), text);
}

test("a first sync writes every page, creating its directories, and answers sorted POSIX paths", async () => {
  const outDir = join(createTemporaryDirectory(), ".docs");
  const result = await syncRenderedFiles(outDir, pages);
  const expectedPaths = ["map/ts.md", "map/ts/cli.ts.md", "map/ts/render/sync.ts.md", "module-map.md"];
  expect(result).toEqual({ files: expectedPaths, written: expectedPaths, removed: [] });
  for (const [path, text] of pages) expect(readFileSync(join(outDir, path), "utf8")).toBe(text);
});

test("a second sync of the same pages writes and removes nothing and rewrites no file", async () => {
  const outDir = createTemporaryDirectory();
  await syncRenderedFiles(outDir, pages);
  const modifiedBefore = [...pages.keys()].map((path) => statSync(join(outDir, path)).mtimeMs);
  await Bun.sleep(20);
  const result = await syncRenderedFiles(outDir, pages);
  const modifiedAfter = [...pages.keys()].map((path) => statSync(join(outDir, path)).mtimeMs);
  expect(result.written).toEqual([]);
  expect(result.removed).toEqual([]);
  expect(modifiedAfter).toEqual(modifiedBefore);
});

test("of several pages only the changed one is written", async () => {
  const outDir = createTemporaryDirectory();
  await syncRenderedFiles(outDir, pages);
  const changedPages = new Map(pages).set("map/ts/cli.ts.md", "cli changed\n");
  const result = await syncRenderedFiles(outDir, changedPages);
  expect(result.written).toEqual(["map/ts/cli.ts.md"]);
  expect(readFileSync(join(outDir, "map/ts/cli.ts.md"), "utf8")).toBe("cli changed\n");
});

test("a page no longer given and a foreign file under map/ are removed with the directories they leave empty", async () => {
  const outDir = createTemporaryDirectory();
  await syncRenderedFiles(outDir, pages);
  writeOutFile(outDir, "map/gone/deep/notes.txt", "foreign\n");
  const remainingPages = new Map(pages);
  remainingPages.delete("map/ts/render/sync.ts.md");
  const result = await syncRenderedFiles(outDir, remainingPages);
  expect(result.removed).toEqual(["map/gone/deep/notes.txt", "map/ts/render/sync.ts.md"]);
  expect(result.files).toEqual(["map/ts.md", "map/ts/cli.ts.md", "module-map.md"]);
  expect(existsSync(join(outDir, "map/ts/render"))).toBe(false);
  expect(existsSync(join(outDir, "map/gone"))).toBe(false);
  expect(existsSync(join(outDir, "map/ts/cli.ts.md"))).toBe(true);
});

test("files of the output directory outside module-map.md and map/ stay", async () => {
  const outDir = createTemporaryDirectory();
  writeOutFile(outDir, "architecture.md", "own doc\n");
  writeOutFile(outDir, "other/page.md", "own page\n");
  const result = await syncRenderedFiles(outDir, new Map([["module-map.md", "root\n"]]));
  expect(result.removed).toEqual([]);
  expect(readFileSync(join(outDir, "architecture.md"), "utf8")).toBe("own doc\n");
  expect(readFileSync(join(outDir, "other/page.md"), "utf8")).toBe("own page\n");
});

test("a page outside module-map.md and map/ is refused and nothing is written", async () => {
  const outDir = createTemporaryDirectory();
  const promise = syncRenderedFiles(outDir, new Map([["module-map.md", "root"], ["other.md", "x"]]));
  await expect(promise).rejects.toThrow("other.md");
  expect(existsSync(join(outDir, "module-map.md"))).toBe(false);
  expect(existsSync(join(outDir, "other.md"))).toBe(false);
});
