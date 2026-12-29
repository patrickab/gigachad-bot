/** Tests of ./measure.ts with a Repomix played within the test's process. */
import { afterEach, expect, test } from "bun:test";
import { readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  cleanUpTestWorld,
  createRepository,
  createTemporaryDirectory,
  playCommand,
  setTestEnvironment,
} from "../module-map/test-support.ts";
import { measureTokens, parseTokenCountTree } from "./measure.ts";

const ESC = "\x1b";

/** A real Repomix 1.19.0 tree, wrapped in spinner lines, ANSI escapes and the next section. */
const REPOMIX_STDOUT = [
  `\r${ESC}[K${ESC}[?25l⠋ Generating output...`,
  `${ESC}[?25h`,
  "",
  "🔢 Token Count Tree:",
  "────────────────────",
  `├── ${ESC}[1mDECISIONS.md${ESC}[22m (15,576 tokens)`,
  "├── package.json (111 tokens)",
  "└── ts/ (48,907 tokens)",
  "    ├── index.ts (79 tokens)",
  "    ├── cli/ (3,774 tokens)",
  "    │   └── main.ts (1,618 tokens)",
  "    └── util.ts (2,010 tokens)",
  "",
  "🔎 Security Check:",
  "──────────────────",
  "├── not/a-file.ts (1 tokens)",
  "",
].join("\n");

function playFixedRepomix(stdout: string, stderr = "", exitCode = 0): void {
  const binDirectory = createTemporaryDirectory();
  playCommand(join(binDirectory, "repomix"), ({ args }) => {
    // write the --output file like Repomix does
    writeFileSync(args[args.indexOf("--output") + 1]!, "packed\n");
    return { stdout, stderr, exitCode };
  });
  setTestEnvironment("PATH", `${binDirectory}:${process.env.PATH}`);
}

afterEach(cleanUpTestWorld);

test("parseTokenCountTree gives the tree's files with full paths and counts, ignoring the output around it", () => {
  expect(parseTokenCountTree(REPOMIX_STDOUT)).toEqual([
    { path: "DECISIONS.md", tokens: 15_576 },
    { path: "package.json", tokens: 111 },
    { path: "ts/index.ts", tokens: 79 },
    { path: "ts/cli/main.ts", tokens: 1_618 },
    { path: "ts/util.ts", tokens: 2_010 },
  ]);
});

test("parseTokenCountTree gives no files when Repomix packed none of the paths", () => {
  expect(parseTokenCountTree("🔢 Token Count Tree:\n────\nNo files found.\n\n🔎 Security Check:\n")).toEqual([]);
});

test("measureTokens reports the measured candidates sorted and a candidate missing from the tree as skipped", async () => {
  playFixedRepomix(REPOMIX_STDOUT);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory();
  const candidates = ["ts/util.ts", "ts/index.ts", "ts/cli/main.ts", "logo.png", "package.json", "DECISIONS.md"];

  const measurement = await measureTokens(repositoryDir, candidates, workDirectory);

  expect(measurement).toEqual({
    files: [
      { path: "DECISIONS.md", tokens: 15_576 },
      { path: "package.json", tokens: 111 },
      { path: "ts/cli/main.ts", tokens: 1_618 },
      { path: "ts/index.ts", tokens: 79 },
      { path: "ts/util.ts", tokens: 2_010 },
    ],
    skipped: ["logo.png"],
    tooLarge: [],
  });
});

test("measureTokens keeps a file no scout could read whole out of the files to group", async () => {
  playFixedRepomix(REPOMIX_STDOUT.replace("111 tokens", "100,001 tokens"));
  const workDirectory = createTemporaryDirectory();
  const candidates = ["DECISIONS.md", "package.json", "ts/index.ts", "ts/cli/main.ts", "ts/util.ts"];

  const measurement = await measureTokens(createRepository(), candidates, workDirectory);

  expect(measurement.tooLarge).toEqual([{ path: "package.json", tokens: 100_001 }]);
  expect(measurement.files.map((file) => file.path)).not.toContain("package.json");
});

test("measureTokens writes Repomix's output file into the work directory, not the repository", async () => {
  playFixedRepomix(REPOMIX_STDOUT);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory();

  await measureTokens(repositoryDir, ["DECISIONS.md", "package.json", "ts/index.ts", "ts/cli/main.ts", "ts/util.ts"], workDirectory);

  expect(readdirSync(repositoryDir).filter((name) => name !== ".git")).toEqual([]);
  expect(readdirSync(workDirectory)).toHaveLength(1);
});

test("measureTokens fails with Repomix's stderr on a non-zero exit", async () => {
  playFixedRepomix("", "boom: cannot read config", 1);
  const repositoryDir = createRepository();
  const workDirectory = createTemporaryDirectory();

  const measuring = measureTokens(repositoryDir, ["package.json"], workDirectory);

  await expect(measuring).rejects.toThrow("boom: cannot read config");
});
