import { afterEach, expect, test } from "bun:test";
import { rmSync } from "node:fs";
import { join } from "node:path";
import { readNote } from "../notes/read.ts";
import { writeNote } from "../notes/write.ts";
import { RepoMapError, type Author } from "../types.ts";
import { readModuleMap } from "./index.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "./test-support.ts";

afterEach(cleanUpTestWorld);

const WRITER: Author = { role: "coder", id: "writer" };

test("the module map shows header lines of files, leaves out tests, and follows the files on disk", async () => {
  const root = createRepository();
  writeRepositoryFile(root, "README.md", "# The project\n");
  writeRepositoryFile(root, "src/README.md", "# Sources of the program\n");
  writeRepositoryFile(root, "src/main.ts", "/** ★ Program entry. */\nmain();\n");
  writeRepositoryFile(root, "src/main.test.ts", "/** Tests. */\n");
  writeRepositoryFile(root, "src/util.ts", "export const x = 1;\n");
  writeRepositoryFile(root, "lib/a.ts", "// Lib a.\n");
  commitAll(root, "first");
  const storeRoot = createTemporaryDirectory();

  const expectedLines = [
    "- README.md — ?",
    "- lib/",
    "  - a.ts — Lib a.",
    "- src/",
    "  - README.md — ?",
    "  - main.ts — ★ Program entry.",
    "  - util.ts — ?",
  ];
  expect(await readModuleMap(root, { root: storeRoot })).toBe(`${expectedLines.join("\n")}\n`);

  writeRepositoryFile(root, "src/util.ts", "// Small helpers.\n");
  rmSync(join(root, "lib/a.ts"));
  const text = await readModuleMap(root, { root: storeRoot });
  expect(text).toContain("  - util.ts — Small helpers.\n");
  expect(text).toContain("  - a.ts — ?\n");
});

function createNestedRepository(): string {
  const root = createRepository();
  writeRepositoryFile(root, "README.md", "# The project\n");
  writeRepositoryFile(root, "lib/a.ts", "// Lib a.\n");
  writeRepositoryFile(root, "src/main.ts", "/** Program entry. */\n");
  writeRepositoryFile(root, "src/main.test.ts", "/** Tests. */\n");
  writeRepositoryFile(root, "src/core/model.ts", "// The model.\n");
  writeRepositoryFile(root, "src/core/deep/inner.ts", "// Inner.\n");
  writeRepositoryFile(root, "src/core/tests/helper.ts", "// Test helper.\n");
  writeRepositoryFile(root, "src/ui/view.ts", "// The view.\n");
  commitAll(root, "first");
  return root;
}

test("a narrow module map shows listed directories, their ancestors' folder lines, own files and child folders", async () => {
  const root = createNestedRepository();
  const storeRoot = createTemporaryDirectory();
  const cases: { directories: string[]; expectedLines: string[] }[] = [
    {
      directories: ["src/core"],
      expectedLines: ["- src/", "  - core/", "    - deep/", "    - model.ts — The model."],
    },
    {
      directories: ["src/core", "src/ui"],
      expectedLines: ["- src/", "  - core/", "    - deep/", "    - model.ts — The model.", "  - ui/", "    - view.ts — The view."],
    },
    {
      directories: [""],
      expectedLines: ["- README.md — ?", "- lib/", "- src/"],
    },
    {
      directories: ["src"],
      expectedLines: ["- src/", "  - core/", "  - main.ts — Program entry.", "  - ui/"],
    },
  ];
  for (const { directories, expectedLines } of cases) {
    expect(await readModuleMap(root, { directories, root: storeRoot })).toBe(`${expectedLines.join("\n")}\n`);
  }
});

test("a narrow module map refuses a directory that is not a folder of the tree", async () => {
  const root = createNestedRepository();
  const storeRoot = createTemporaryDirectory();
  for (const directory of ["nope", "src/main.ts", "src/core/tests"]) {
    const read = readModuleMap(root, { directories: [directory], root: storeRoot });
    await expect(read).rejects.toBeInstanceOf(RepoMapError);
    await expect(read).rejects.toMatchObject({ code: "no_such_directory", message: expect.stringContaining(directory) });
  }
});

test("without directories the module map is the whole map", async () => {
  const root = createNestedRepository();
  const storeRoot = createTemporaryDirectory();
  expect(await readModuleMap(root, { root: storeRoot })).toBe(await readModuleMap(root, { root: storeRoot, directories: undefined }));
});

async function writeSummary(repositoryDir: string, storeRoot: string, path: string, summary: string): Promise<void> {
  const { contentHash } = await readNote(repositoryDir, path, { root: storeRoot });
  await writeNote({ repositoryDir, root: storeRoot, path, contentHash: contentHash!, author: WRITER, summary, description: "", consumes: [], provides: [] });
}

test("file lines carry the note's summary and the state marker; notes of untracked files appear nowhere", async () => {
  const root = createRepository();
  writeRepositoryFile(root, "src/current.ts", "// Header of current.\n");
  writeRepositoryFile(root, "src/stale.ts", "// Header of stale.\n");
  writeRepositoryFile(root, "src/check.ts", 'import "./dependency";\n');
  writeRepositoryFile(root, "src/dependency.ts", "// Dependency.\n");
  writeRepositoryFile(root, "src/plain.ts", "export const x = 1;\n");
  writeRepositoryFile(root, "src/gone.ts", "// Gone.\n");
  commitAll(root, "first");
  const storeRoot = createTemporaryDirectory();
  for (const name of ["current", "stale", "check", "gone"]) await writeSummary(root, storeRoot, `src/${name}.ts`, `Note of ${name}.`);

  writeRepositoryFile(root, "src/stale.ts", "// Header of stale, changed.\n");
  writeRepositoryFile(root, "src/dependency.ts", "// Dependency, changed.\n");
  git(root, "rm", "-q", "src/gone.ts");

  const expectedLines = [
    "- src/",
    "  - check.ts — ~ Note of check.",
    "  - current.ts — Note of current.",
    "  - dependency.ts — Dependency, changed.",
    "  - plain.ts — ?",
    "  - stale.ts — ! Note of stale.",
  ];
  const wholeMap = await readModuleMap(root, { root: storeRoot });
  expect(wholeMap).toBe(`${expectedLines.join("\n")}\n`);
  expect(wholeMap).not.toContain("gone");
});

test("a narrow map carries the same lines as the whole map for the files it shows", async () => {
  const root = createNestedRepository();
  const storeRoot = createTemporaryDirectory();
  await writeSummary(root, storeRoot, "src/core/model.ts", "Note of the model.");
  await writeSummary(root, storeRoot, "src/ui/view.ts", "Note of the view.");
  writeRepositoryFile(root, "src/ui/view.ts", "// The view, changed.\n");

  const wholeMapLines = (await readModuleMap(root, { root: storeRoot })).split("\n");
  const narrowMap = await readModuleMap(root, { root: storeRoot, directories: ["src/core", "src/ui"] });
  const narrowFileLines = narrowMap.split("\n").filter((line) => line.includes(" — "));
  expect(narrowFileLines).toEqual(["    - model.ts — Note of the model.", "    - view.ts — ! Note of the view."]);
  for (const line of narrowFileLines) expect(wholeMapLines).toContain(line);
});

