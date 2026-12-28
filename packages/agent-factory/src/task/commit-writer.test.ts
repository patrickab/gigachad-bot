/** The committer (`commit-writer.ts`) as a thread of the fake Pi engine: the calls it plays are scripted in the diff. */
import { beforeEach, expect, test } from "bun:test";
import { join } from "node:path";
import { git, playQuota } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, useCoreFixture } from "./core-test-kit.ts";
import { callServerTool, fakePiPrompt, failingTurn, reply, FAKE_PI_MESSAGE_USAGE } from "../../../harness-bridge/test/support/fakePi.ts";
import { withRoleSlot } from "../agents/role-child.ts";
import { TOOL_SERVER_NAME } from "../agents/tool-server.ts";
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

/** The thread's call that hands over `message`. */
const handOver = (message: { title: string; body: string; changelog?: string }) => callServerTool(TOOL_SERVER_NAME, "commit_message", message);

/** A committer run whose thread plays `turn`. */
async function runCommitter(turn: string): Promise<CommitWriterRun | null> {
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: TASK, child: false, cancelled: () => false };
  const diff = { paths: ["a.txt"], patch: `diff --git a/a.txt b/a.txt\n+${fakePiPrompt(turn)}\n` };
  return withRoleSlot(request, (slot) => writeCommitMessage({ slot, dir: join(caseDir, "committer"), caller: TASK, diff, fallbackTitle: "Fix the cart", settings: settings(), log: () => {}, cancelled: () => false }));
}

test(
  "the accepted call is the message with its changelog entry, returned with the run's usage and agent",
  async () => {
    const message = { title: "fix(cart): round the total", body: "- the total is rounded to cents", changelog: "- Totals are exact" };
    const run = await runCommitter(handOver(message));
    const scoutTier = settings().roles.scout;
    expect(run).toMatchObject({ agent: { tier: scoutTier, model: "fake/echo", thinking: null } });
    expect(run?.message).toEqual(message);
    expect(run?.usage.input).toBeGreaterThanOrEqual(FAKE_PI_MESSAGE_USAGE.input);
  },
  THREAD_TEST_TIMEOUT_MS,
);

test.each([
  ["a refused call", handOver({ title: `fix(cart): ${"x".repeat(80)}`, body: "", changelog: "- Totals are exact" })],
  ["no call", reply("done")],
])(
  "%s gives the caller's fallback title",
  async (_case, turn) => {
    expect((await runCommitter(turn))?.message).toEqual({ title: "Fix the cart", body: "" });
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
