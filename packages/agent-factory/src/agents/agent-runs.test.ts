import { expect, test } from "bun:test";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { readAgentRecords, recordSessionThread, sessionFile, sessionThreads } from "./agent-runs.ts";
import { caseDir, git, makeRepo, registeredRepo, restingTask, useCoreFixture } from "../task/core-test-kit.ts";
import { runRoleChild, withRoleSlot } from "./role-child.ts";

useCoreFixture();

const HOST_TEST_TIMEOUT_MS = 60_000;

test("threads recorded at the same time are all listed", async () => {
  const dir = join(caseDir, "reviews");
  const sessions = ["first", "second", "third"].map((id) => ({ dir, id }));

  await Promise.all(sessions.map((session) => recordSessionThread(session, `thread-of-${session.id}` as SessionId)));

  for (const session of sessions) expect(await sessionThreads(session)).toEqual([`thread-of-${session.id}` as SessionId]);
});

test(
  "a role child's launch leaves the record of the session file its run wrote",
  async () => {
    const repo = makeRepo(true, "repo");
    const caller = { kind: "wave" as const, id: "w1" };
    const session = { dir: join(caseDir, "reviews"), id: "wave-session" };
    const slotRequest = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: caller, child: false, cancelled: () => false };
    await withRoleSlot(slotRequest, (slot) =>
      runRoleChild("reviewer", {
        slot,
        dir: session.dir,
        sessionId: session.id,
        agentRole: "reviewer",
        handle: "reviewer:w1",
        caller,
        waveWay: null,
        agent: { tier: "small", model: "test/reviewer", thinking: null },
        rolePrompt: undefined,
        prompt: "review it",
        log: () => {},
        cancelled: () => false,
      }),
    );

    const records = await readAgentRecords(caller);
    expect(records).toMatchObject([{ handle: "reviewer:w1", role: "reviewer", caller, session }]);
    expect(await sessionFile(records[0].session)).not.toBeNull();
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "a task's launch leaves the record of its own session file",
  async () => {
    const task = await restingTask(await registeredRepo());
    const caller = { kind: "task" as const, id: task.id };
    const session = { dir: task.sessionDir, id: task.sessionId };

    const records = await readAgentRecords(caller);
    expect(records.length).toBeGreaterThan(0);
    for (const record of records) expect(record).toMatchObject({ handle: `coder:${task.id}`, role: "coder", caller, session });
    expect(await sessionFile(session)).not.toBeNull();
  },
  HOST_TEST_TIMEOUT_MS,
);
