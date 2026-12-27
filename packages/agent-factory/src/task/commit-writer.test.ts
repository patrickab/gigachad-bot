/** The committer (`commit-writer.ts`) as a thread of the fake Pi engine: the answer it plays is scripted in the diff. */
import { beforeEach, expect, test } from "bun:test";
import { join } from "node:path";
import { git, playQuota } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, useCoreFixture } from "./core-test-kit.ts";
import { fakePiPrompt, failingTurn, reply, FAKE_PI_MESSAGE_USAGE } from "../../../harness-bridge/test/support/fakePi.ts";
import { withRoleSlot } from "../agents/role-child.ts";
import { resolveSettings } from "../base/settings.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { writeCommitMessage, type CommitWriterRun } from "./commit-writer.ts";

const agents = useInProcessAgents();
useCoreFixture();

const THREAD_TEST_TIMEOUT_MS = 60_000;
const TASK = { kind: "task", id: "t1" } as const;
/** The model the fake Pi engine offers, on every tier. */
const settings = () => {
  const { roles } = resolveSettings([]);
  return resolveSettings([{ models: { [roles.scout]: "fake/echo" } }]);
};

let repo: string;
beforeEach(() => {
  agents.isolated();
  repo = makeRepo(true, "repo");
});

/** The thread's structured answer that holds `message`. */
const answer = (message: string) => reply(JSON.stringify({ message }));

/** A committer run whose thread plays `turn`. */
async function runCommitter(turn: string): Promise<CommitWriterRun | null> {
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: TASK, child: false, cancelled: () => false };
  const diff = { paths: ["a.txt"], patch: `diff --git a/a.txt b/a.txt\n+${fakePiPrompt(turn)}\n` };
  return withRoleSlot(request, (slot) => writeCommitMessage({ slot, dir: join(caseDir, "committer"), caller: TASK, diff, fallbackTitle: "Fix the cart", settings: settings(), log: () => {}, cancelled: () => false }));
}

test(
  "an answer in the commit-message format comes back as its title and body, with the run's usage and agent",
  async () => {
    const run = await runCommitter(answer("fix(cart): round the total\n\n- the total is rounded to cents"));
    const scoutTier = settings().roles.scout;
    const { input, output, cacheRead, cacheWrite } = FAKE_PI_MESSAGE_USAGE;
    expect(run).toMatchObject({
      message: { title: "fix(cart): round the total", body: "- the total is rounded to cents" },
      agent: { tier: scoutTier, model: "fake/echo", thinking: null },
      usage: { input, output, cacheRead, cacheWrite },
    });
  },
  THREAD_TEST_TIMEOUT_MS,
);

test(
  "an answer with an invalid title and a valid changelog section yields the fallback title and that section",
  async () => {
    const message = `fix(cart): ${"x".repeat(80)}\n\n- the total is rounded\n\n## Changelog\n- Totals are exact`;
    expect((await runCommitter(answer(message)))?.message).toEqual({ title: "Fix the cart", body: "", changelog: "- Totals are exact" });
  },
  THREAD_TEST_TIMEOUT_MS,
);

test(
  "a failed run gives no message",
  async () => {
    expect((await runCommitter(failingTurn("boom")))?.message).toBeNull();
  },
  THREAD_TEST_TIMEOUT_MS,
);

test(
  "a used-up limit gives no message at once instead of waiting for its reset",
  async () => {
    const resetsAt = new Date(Date.now() + 3 * 3_600_000).toISOString();
    const quota = playQuota({ reports: [{ provider: "fake", limits: [{ window: "5h", usedPercent: 100, resetsAt }] }] });
    try {
      expect((await runCommitter(failingTurn("429 rate_limit_error: This request would exceed your account's rate limit")))?.message).toBeNull();
      expect(quota.mock.calls.some(([input]) => String(input).endsWith("/usage"))).toBe(true);
    } finally {
      quota.mockRestore();
    }
  },
  THREAD_TEST_TIMEOUT_MS,
);
