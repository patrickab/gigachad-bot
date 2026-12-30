/**
 * The record of landed commits over a factory home in a temp dir: recorded once, complete across processes, found by
 * commit and repository.
 */
import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { restoreEnv } from "./base-test-kit.ts";
import { readLandedCommit, recordLandedCommits, type LandedCommit } from "./landed-commits.ts";

const savedEnv = { ...process.env };
let agentDir: string;

beforeEach(() => {
  agentDir = mkdtempSync(join(tmpdir(), "factory-landed-commits-"));
  process.env.PI_CODING_AGENT_DIR = agentDir;
});

afterAll(() => restoreEnv(savedEnv));

const landed = (commit: string, repo = "/repo"): Omit<LandedCommit, "at"> => ({
  commit,
  repo,
  target: "main",
  kind: "task",
  plan: null,
  waves: [],
  goals: [],
  orchestrator: null,
  coders: [{ task: "task-1", session: "session-1" }],
  originals: [],
});

const storedCommits = (): string[] =>
  readFileSync(join(agentDir, "factory", "landed-commits.jsonl"), "utf8")
    .trim()
    .split("\n")
    .map((line) => (JSON.parse(line) as LandedCommit).commit)
    .sort();

describe("the record of landed commits", () => {
  afterAll(() => rmSync(agentDir, { recursive: true, force: true }));

  test("keeps a commit recorded twice once", async () => {
    await recordLandedCommits([landed("aaa1"), landed("aaa1")]);
    await recordLandedCommits([landed("aaa1")]);
    expect(storedCommits()).toEqual(["aaa1"]);
  });

  test("keeps all records of two processes that write at the same time", async () => {
    const module = JSON.stringify(join(import.meta.dirname, "landed-commits.ts"));
    const writer = (prefix: string) => {
      const commits = Array.from({ length: 20 }, (_, index) => landed(`${prefix}${index}`));
      const script = `const { recordLandedCommits } = await import(${module});
        for (const commit of ${JSON.stringify([...commits, landed("shared")])}) await recordLandedCommits([commit]);`;
      return Bun.spawn([process.execPath, "-e", script], { env: { ...process.env }, stderr: "inherit" }).exited;
    };
    expect(await Promise.all([writer("a"), writer("b")])).toEqual([0, 0]);
    expect(storedCommits()).toHaveLength(41);
  });

  test.each([
    ["its full hash", "/repo", "abc111", "abc111"],
    ["a unique prefix", "/repo", "abc2", "abc222"],
    ["a prefix that fits two", "/repo", "abc", null],
    ["a prefix that fits none", "/repo", "fff", null],
    ["another repository", "/other", "abc111", null],
  ])("finds by %s", async (_, repo, asked, expected) => {
    await recordLandedCommits([landed("abc111"), landed("abc222")]);
    expect((await readLandedCommit(repo, asked))?.commit ?? null).toBe(expected);
  });
});
