/** Tests of the page sync (ts/render/sync.ts) against contract markdown-sync, incl. repo-map's sync cases with its ownership. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { MemoryStoreError } from "../util.ts";
import { syncPages } from "./sync.ts";

const REPO_MAP_OWNED = ["module-map.md", "map/"];

const pages = new Map([
  ["module-map.md", "root\n"],
  ["map/ts.md", "ts\n"],
  ["map/ts/cli.ts.md", "cli\n"],
  ["map/ts/render/sync.ts.md", "sync\n"],
]);

let testDir: string;
beforeEach(async () => {
  testDir = await mkdtemp(join(tmpdir(), "sync-test-"));
});
afterEach(() => rm(testDir, { recursive: true, force: true }));

function writeOutFile(dir: string, path: string, text: string): void {
  mkdirSync(dirname(join(dir, path)), { recursive: true });
  writeFileSync(join(dir, path), text);
}

test("a first sync creates missing folders, dir included, writes every page and answers sorted POSIX paths", async () => {
  const dir = join(testDir, "missing", ".docs");
  const result = await syncPages(dir, pages, { owned: REPO_MAP_OWNED });
  const expectedPaths = ["map/ts.md", "map/ts/cli.ts.md", "map/ts/render/sync.ts.md", "module-map.md"];
  expect(result).toEqual({ files: expectedPaths, written: expectedPaths, removed: [] });
  for (const [path, text] of pages) expect(readFileSync(join(dir, path), "utf8")).toBe(text);
});

test("a second sync of the same pages writes and removes nothing and keeps every mtime", async () => {
  await syncPages(testDir, pages, { owned: REPO_MAP_OWNED });
  const modifiedBefore = [...pages.keys()].map((path) => statSync(join(testDir, path)).mtimeMs);
  await Bun.sleep(20);
  const result = await syncPages(testDir, pages, { owned: REPO_MAP_OWNED });
  const modifiedAfter = [...pages.keys()].map((path) => statSync(join(testDir, path)).mtimeMs);
  expect(result.written).toEqual([]);
  expect(result.removed).toEqual([]);
  expect(modifiedAfter).toEqual(modifiedBefore);
});

test("of several pages only the changed one is written", async () => {
  await syncPages(testDir, pages, { owned: REPO_MAP_OWNED });
  const changedPages = new Map(pages).set("map/ts/cli.ts.md", "cli changed\n");
  const result = await syncPages(testDir, changedPages, { owned: REPO_MAP_OWNED });
  expect(result.written).toEqual(["map/ts/cli.ts.md"]);
  expect(readFileSync(join(testDir, "map/ts/cli.ts.md"), "utf8")).toBe("cli changed\n");
});

test("owned files that are no page are removed with the folders they leave empty", async () => {
  await syncPages(testDir, pages, { owned: REPO_MAP_OWNED });
  writeOutFile(testDir, "map/gone/deep/notes.txt", "foreign\n");
  const remainingPages = new Map(pages);
  remainingPages.delete("map/ts/render/sync.ts.md");
  const result = await syncPages(testDir, remainingPages, { owned: REPO_MAP_OWNED });
  expect(result.removed).toEqual(["map/gone/deep/notes.txt", "map/ts/render/sync.ts.md"]);
  expect(result.files).toEqual(["map/ts.md", "map/ts/cli.ts.md", "module-map.md"]);
  expect(existsSync(join(testDir, "map/ts/render"))).toBe(false);
  expect(existsSync(join(testDir, "map/gone"))).toBe(false);
  expect(existsSync(join(testDir, "map/ts/cli.ts.md"))).toBe(true);
});

test("without pages the owned exact file and the owned folder are removed, dir stays", async () => {
  await syncPages(testDir, pages, { owned: REPO_MAP_OWNED });
  const result = await syncPages(testDir, new Map(), { owned: REPO_MAP_OWNED });
  expect(result.removed).toEqual(["map/ts.md", "map/ts/cli.ts.md", "map/ts/render/sync.ts.md", "module-map.md"]);
  expect(existsSync(join(testDir, "map"))).toBe(false);
  expect(readdirSync(testDir)).toEqual([]);
});

test("with owned given, files outside it are neither removed nor written", async () => {
  writeOutFile(testDir, "architecture.md", "own doc\n");
  writeOutFile(testDir, "other/page.md", "own page\n");
  const result = await syncPages(testDir, new Map([["module-map.md", "root\n"]]), { owned: REPO_MAP_OWNED });
  expect(result.removed).toEqual([]);
  expect(readFileSync(join(testDir, "architecture.md"), "utf8")).toBe("own doc\n");
  expect(readFileSync(join(testDir, "other/page.md"), "utf8")).toBe("own page\n");
});

test("without owned everything under dir is owned, dir stays", async () => {
  writeOutFile(testDir, "stale.md", "old\n");
  writeOutFile(testDir, "old/deep/page.md", "old\n");
  const result = await syncPages(testDir, new Map([["topics/work.md", "work\n"]]));
  expect(result).toEqual({ files: ["topics/work.md"], written: ["topics/work.md"], removed: ["old/deep/page.md", "stale.md"] });
  expect(readdirSync(testDir)).toEqual(["topics"]);
  await syncPages(testDir, new Map());
  expect(readdirSync(testDir)).toEqual([]);
});

const invalidPagePaths: [string, string][] = [
  ["an empty page path", ""],
  ["an absolute page path", "/etc/page.md"],
  ["a page path with a '..' segment", "map/../page.md"],
  ["a page path with an empty segment", "map//page.md"],
  ["a page path outside owned", "other.md"],
];

test.each(invalidPagePaths)("%s is refused as invalid and nothing is written", async (_case, invalidPath) => {
  const promise = syncPages(testDir, new Map([["module-map.md", "root\n"], [invalidPath, "x\n"]]), { owned: REPO_MAP_OWNED });
  const error = await promise.then(() => null, (thrown: unknown) => thrown);
  expect(error).toBeInstanceOf(MemoryStoreError);
  expect((error as MemoryStoreError).code).toBe("invalid");
  expect((error as MemoryStoreError).message).toContain(JSON.stringify(invalidPath));
  expect(readdirSync(testDir)).toEqual([]);
});

test("every invalid page path is listed in one refusal", async () => {
  const promise = syncPages(testDir, new Map([["a/../b.md", "x"], ["other.md", "y"]]), { owned: REPO_MAP_OWNED });
  await expect(promise).rejects.toThrow('"a/../b.md", "other.md"');
});
