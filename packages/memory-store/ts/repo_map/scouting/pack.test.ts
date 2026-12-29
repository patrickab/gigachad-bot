/** Tests of ./pack.ts on temporary repositories with a Repomix played within the test's process. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readNote } from "../index.ts";
import {
  cleanUpTestWorld,
  createCommittedRepository,
  createTemporaryDirectory,
  git,
  playCommand,
  setTestEnvironment,
} from "../module-map/test-support.ts";
import { playRepomix } from "../populate/test-support.ts";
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
  let repomixPath: string;
  let packDirectory: string;

  beforeEach(() => {
    const binDirectory = createTemporaryDirectory();
    repomixPath = join(binDirectory, "repomix");
    packDirectory = join(createTemporaryDirectory(), "work", "group-1");
    playRepomix(repomixPath);
    setTestEnvironment("PATH", `${binDirectory}:${process.env.PATH}`);
    setTestEnvironment("MEMORY_STORE_ROOT", createTemporaryDirectory());
  });

  afterEach(cleanUpTestWorld);

  test("writes the content hashes of every path, then the pack, and leaves the repository untouched", async () => {
    const files: Record<string, string> = {
      "src/a.ts": "export const a = 1;\n",
      "src/b.ts": "export const b = 2;\n".repeat(3_000),
      "README.md": "# readme\n",
    };
    const { repositoryDir } = createCommittedRepository(files);
    const paths = ["src/b.ts", "README.md", "src/a.ts"];

    const pack = await writeGroupPack(repositoryDir, paths, packDirectory);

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
    const { repositoryDir } = createCommittedRepository({
      "src/imported-outside-pack.ts": "export const value = 1;\n",
      "src/importer-outside-pack.ts": 'import { value } from "./imported-outside-pack.ts";\nexport const doubled = value * 2;\n',
      "src/standalone.ts": "export const standalone = true;\n",
      "src/main.ts": 'import { helper } from "./helper.ts";\nhelper();\n',
      "src/helper.ts": "export function helper(): void {}\n",
    });
    const paths = ["src/standalone.ts", "src/helper.ts", "src/imported-outside-pack.ts", "src/main.ts"];

    const pack = await writeGroupPack(repositoryDir, paths, packDirectory);

    expect(pack.entryCandidates).toEqual(["src/standalone.ts", "src/main.ts"]);
  });

  test("fails naming the path when the group holds one outside the map", async () => {
    const { repositoryDir } = createCommittedRepository({ "a.ts": "export {};\n" });
    writeFileSync(join(repositoryDir, "untracked.ts"), "export {};\n");

    const packing = writeGroupPack(repositoryDir, ["a.ts", "untracked.ts"], packDirectory);

    await expect(packing).rejects.toThrow("untracked.ts");
  });

  test("fails with Repomix's stderr when it exits non-zero", async () => {
    const { repositoryDir } = createCommittedRepository({ "a.ts": "export {};\n" });
    playCommand(repomixPath, () => ({ stdout: "", stderr: "fake repomix failure", exitCode: 3 }));

    await expect(writeGroupPack(repositoryDir, ["a.ts"], packDirectory)).rejects.toThrow("fake repomix failure");
  });
});

function fakePackOf(paths: readonly string[], files: Record<string, string>): string {
  return paths.map((path) => `<file path="${path}">\n${files[path]}</file>\n`).join("");
}
