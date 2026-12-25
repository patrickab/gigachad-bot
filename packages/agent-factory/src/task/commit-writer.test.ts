import { beforeEach, expect, test } from "bun:test";
import { join } from "node:path";
import { caseDir, git, makeRepo, useCoreFixture } from "./core-test-kit.ts";
import { withRoleSlot } from "../agents/role-child.ts";
import { resolveSettings } from "../base/settings.ts";
import { writeCommitMessage, type CommitWriterRun } from "./commit-writer.ts";

useCoreFixture();

const HOST_TEST_TIMEOUT_MS = 60_000;
const TASK = { kind: "task", id: "t1" } as const;

let repo: string;
beforeEach(() => {
  repo = makeRepo(true, "repo");
});

async function runCommitter(): Promise<CommitWriterRun | null> {
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: TASK, child: false, cancelled: () => false };
  const diff = { paths: ["a.txt"], patch: "diff --git a/a.txt b/a.txt\n+a\n" };
  return withRoleSlot(request, (slot) => writeCommitMessage({ slot, dir: join(caseDir, "committer"), caller: TASK, waveWay: null, diff, fallbackTitle: "Fix the cart", settings: resolveSettings([]), log: () => {}, cancelled: () => false }));
}

test(
  "an answer in the commit-message format comes back as its title and body, with the run's usage and agent",
  async () => {
    process.env.FAKE_COMMIT_ANSWER = "fix(cart): round the total\n\n- the total is rounded to cents";
    const settings = resolveSettings([]);
    const scoutTier = settings.roles.scout;
    expect(await runCommitter()).toEqual({
      message: { title: "fix(cart): round the total", body: "- the total is rounded to cents" },
      agent: { tier: scoutTier, model: settings.models[scoutTier], thinking: null },
      usage: { input: 100, output: 10, cacheRead: 5, cacheWrite: 1, cost: 0.05 },
    });
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "an answer with an invalid title and a valid changelog section yields the fallback title and that section",
  async () => {
    process.env.FAKE_COMMIT_ANSWER = `fix(cart): ${"x".repeat(80)}\n\n- the total is rounded\n\n## Changelog\n- Totals are exact`;
    expect((await runCommitter())?.message).toEqual({ title: "Fix the cart", body: "", changelog: "- Totals are exact" });
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "a failed run gives no message",
  async () => {
    process.env.FAKE_PI_EXIT = "1";
    expect((await runCommitter())?.message).toBeNull();
  },
  HOST_TEST_TIMEOUT_MS,
);
