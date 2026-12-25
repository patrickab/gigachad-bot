/**
 * Tests of ./pack.ts: the part cutting, the entry candidates and a group pack on a temp git repository with a fake `repomix` on PATH.
 *
 * - repo-map's store root points at a temp directory (MEMORY_STORE_ROOT); no real repomix runs
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readNote } from "../index.ts";
import { PART_MAX_BYTES, PART_MAX_LINES, splitIntoParts, writeGroupPack } from "./pack.ts";

function lineCount(part: string): number {
  return part.split("\n").length - (part.endsWith("\n") ? 1 : 0);
}

describe("splitIntoParts", () => {
  const shortLine = "x".repeat(20) + "\n";
  const overlongLine = "y".repeat(PART_MAX_BYTES + 10) + "\n";
  const cases: Record<string, string> = {
    "empty text": "",
    "one short line without newline": "hello",
    "many short lines": shortLine.repeat(PART_MAX_LINES * 2 + 7),
    "long lines that hit the byte limit": ("z".repeat(999) + "\n").repeat(150),
    "an over-long line between short lines": shortLine.repeat(5) + overlongLine + shortLine.repeat(5) + "tail",
    "multi-byte characters": ("é€😀".repeat(300) + "\n").repeat(100),
  };

  for (const [name, text] of Object.entries(cases)) {
    test(name, () => {
      const parts = splitIntoParts(text);
      expect(parts.join("")).toBe(text);
      for (const part of parts) {
        const isOverlongLine = lineCount(part) === 1 && Buffer.byteLength(part) > PART_MAX_BYTES;
        if (!isOverlongLine) expect(Buffer.byteLength(part)).toBeLessThanOrEqual(PART_MAX_BYTES);
        expect(lineCount(part)).toBeLessThanOrEqual(PART_MAX_LINES);
      }
      for (const part of parts.slice(0, -1)) expect(part.endsWith("\n")).toBe(true);
    });
  }

  test("keeps an over-long single line whole as a part of its own", () => {
    const overlongLine = "y".repeat(PART_MAX_BYTES * 2) + "\n";
    const parts = splitIntoParts("a\n" + overlongLine + "b\n");
    expect(parts).toEqual(["a\n", overlongLine, "b\n"]);
  });
});

describe("writeGroupPack", () => {
  const savedEnvironment = { PATH: process.env.PATH, MEMORY_STORE_ROOT: process.env.MEMORY_STORE_ROOT };
  let world: string;
  let repositoryDir: string;

  beforeEach(() => {
    world = mkdtempSync(join(tmpdir(), "pack-test-"));
    repositoryDir = join(world, "repository");
    const binDirectory = join(world, "bin");
    const storeRoot = join(world, "store");
    mkdirSync(repositoryDir);
    mkdirSync(binDirectory);
    mkdirSync(storeRoot);
    writeFakeRepomix(binDirectory);
    process.env.PATH = `${binDirectory}:${savedEnvironment.PATH}`;
    process.env.MEMORY_STORE_ROOT = storeRoot;
  });

  afterEach(() => {
    process.env.PATH = savedEnvironment.PATH;
    if (savedEnvironment.MEMORY_STORE_ROOT === undefined) delete process.env.MEMORY_STORE_ROOT;
    else process.env.MEMORY_STORE_ROOT = savedEnvironment.MEMORY_STORE_ROOT;
    rmSync(world, { recursive: true, force: true });
  });

  test("writes the content hashes of every path, then the pack, and leaves the repository untouched", async () => {
    const files: Record<string, string> = {
      "src/a.ts": "export const a = 1;\n",
      "src/b.ts": "export const b = 2;\n".repeat(3_000),
      "README.md": "# readme\n",
    };
    createGitRepository(repositoryDir, files);
    const paths = ["src/b.ts", "README.md", "src/a.ts"];
    const packDirectory = join(world, "work", "group-1");

    const pack = await writeGroupPack(repositoryDir, paths, packDirectory);

    expect(pack.directory).toBe(packDirectory);
    expect(pack.partPaths.length).toBeGreaterThan(1);
    expect(readdirSync(packDirectory).sort()).toEqual(pack.partPaths.map((path) => path.slice(packDirectory.length + 1)));
    const delivered = pack.partPaths.map((path) => readFileSync(path, "utf8")).join("");
    const deliveredLines = delivered.split("\n");
    for (const [pathIndex, path] of paths.entries()) {
      const { contentHash } = await readNote(repositoryDir, path);
      expect(deliveredLines[pathIndex + 1]).toBe(`${path}\t${contentHash}`);
    }
    const packText = deliveredLines.slice(paths.length + 2).join("\n");
    expect(packText).toBe(fakePackOf(paths, files));
    expect(git(repositoryDir, "status", "--porcelain", "--ignored")).toBe("");
  });

  test("answers as entry candidates the packed files no file of the repository imports, in the given order", async () => {
    createGitRepository(repositoryDir, {
      "src/imported-outside-pack.ts": "export const value = 1;\n",
      "src/importer-outside-pack.ts": 'import { value } from "./imported-outside-pack.ts";\nexport const doubled = value * 2;\n',
      "src/standalone.ts": "export const standalone = true;\n",
      "src/main.ts": 'import { helper } from "./helper.ts";\nhelper();\n',
      "src/helper.ts": "export function helper(): void {}\n",
    });
    const paths = ["src/standalone.ts", "src/helper.ts", "src/imported-outside-pack.ts", "src/main.ts"];

    const pack = await writeGroupPack(repositoryDir, paths, join(world, "work", "group-1"));

    expect(pack.entryCandidates).toEqual(["src/standalone.ts", "src/main.ts"]);
  });

  test("fails naming the path when the group holds one outside the map", async () => {
    createGitRepository(repositoryDir, { "a.ts": "export {};\n" });
    writeFileSync(join(repositoryDir, "untracked.ts"), "export {};\n");

    const packing = writeGroupPack(repositoryDir, ["a.ts", "untracked.ts"], join(world, "work", "group-1"));

    await expect(packing).rejects.toThrow("untracked.ts");
  });

  test("fails with Repomix's stderr when it exits non-zero", async () => {
    createGitRepository(repositoryDir, { "a.ts": "export {};\n" });
    process.env.FAKE_REPOMIX_FAIL = "1";
    try {
      await expect(writeGroupPack(repositoryDir, ["a.ts"], join(world, "work", "group-1"))).rejects.toThrow("fake repomix failure");
    } finally {
      delete process.env.FAKE_REPOMIX_FAIL;
    }
  });
});

/** The text the fake repomix writes for `paths`: each file's content inside a `<file>` element. */
function fakePackOf(paths: readonly string[], files: Record<string, string>): string {
  return paths.map((path) => `<file path="${path}">\n${files[path]}</file>\n`).join("");
}

function writeFakeRepomix(binDirectory: string): void {
  const script = `#!/usr/bin/env bash
set -euo pipefail
if [[ -n "\${FAKE_REPOMIX_FAIL:-}" ]]; then echo "fake repomix failure" >&2; exit 3; fi
output=""
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--output" ]]; then output="$2"; shift; fi
  shift
done
: > "$output"
while IFS= read -r path; do
  [[ -z "$path" ]] && continue
  { printf '<file path="%s">\\n' "$path"; cat "$path"; printf '</file>\\n'; } >> "$output"
done
`;
  const scriptPath = join(binDirectory, "repomix");
  writeFileSync(scriptPath, script);
  chmodSync(scriptPath, 0o755);
}

function createGitRepository(directory: string, files: Record<string, string>): void {
  for (const [path, content] of Object.entries(files)) {
    mkdirSync(join(directory, path, ".."), { recursive: true });
    writeFileSync(join(directory, path), content);
  }
  git(directory, "init", "--quiet");
  git(directory, "add", ".");
  git(directory, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--quiet", "-m", "init");
}

function git(directory: string, ...args: string[]): string {
  const result = Bun.spawnSync(["git", ...args], { cwd: directory });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")} failed: ${result.stderr.toString()}`);
  return result.stdout.toString();
}
