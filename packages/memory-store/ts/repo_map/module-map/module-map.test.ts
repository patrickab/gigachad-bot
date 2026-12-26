import { afterEach, expect, test } from "bun:test";
import { rmSync } from "node:fs";
import { join } from "node:path";
import { readNote } from "../notes/read.ts";
import { writeNote } from "../notes/write.ts";
import type { Author } from "../types.ts";
import { renderRepositoryIndex } from "../views/render.ts";
import { readRepositoryIndex } from "../views/views.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "./test-support.ts";

afterEach(cleanUpTestWorld);

const WRITER: Author = { role: "coder", id: "writer" };

/** The rendered index with every directory's files. */
async function renderedMap(repositoryDir: string, storeRoot: string): Promise<string> {
  return renderRepositoryIndex(await readRepositoryIndex(repositoryDir, { root: storeRoot, files: true }));
}

test("the map shows header lines of files, leaves out tests, and follows the files on disk", async () => {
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
    "- (repository root) — ?",
    "  - README.md — ?",
    "  - lib/ — ?",
    "    - a.ts — Lib a.",
    "  - src/ — ?",
    "    - README.md — ?",
    "    - main.ts — ★ Program entry.",
    "    - util.ts — ?",
  ];
  expect(await renderedMap(root, storeRoot)).toBe(`${expectedLines.join("\n")}\n`);

  writeRepositoryFile(root, "src/util.ts", "// Small helpers.\n");
  rmSync(join(root, "lib/a.ts"));
  const text = await renderedMap(root, storeRoot);
  expect(text).toContain("  - util.ts — Small helpers.\n");
  expect(text).toContain("  - a.ts — ?\n");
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
    "- (repository root) — ?",
    "  - src/ — ?",
    "    - check.ts — ~ Note of check.",
    "    - current.ts — Note of current.",
    "    - dependency.ts — Dependency, changed.",
    "    - plain.ts — ?",
    "    - stale.ts — ! Note of stale.",
  ];
  const wholeMap = await renderedMap(root, storeRoot);
  expect(wholeMap).toBe(`${expectedLines.join("\n")}\n`);
  expect(wholeMap).not.toContain("gone");
});
