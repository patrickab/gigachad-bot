import { expect, test } from "bun:test";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { readAgentRecords, recordSessionThread, sessionFile, sessionThreads } from "./agent-runs.ts";
import { git, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, runnerEnded, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo, startTask } from "../actions/actions-test-kit.ts";
import { useFakePiModels, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { runRoleChild, withRoleSlot } from "./role-child.ts";

const agents = useInProcessAgents();
useCoreFixture();

const THREAD_TEST_TIMEOUT_MS = 60_000;

test("threads recorded at the same time are all listed", async () => {
  const dir = join(caseDir, "reviews");
  const sessions = ["first", "second", "third"].map((id) => ({ dir, id }));

  await Promise.all(sessions.map((session) => recordSessionThread(session, `thread-of-${session.id}` as SessionId)));

  for (const session of sessions) expect(await sessionThreads(session)).toEqual([`thread-of-${session.id}` as SessionId]);
});

test(
  "a role child's launch leaves the record of the session whose thread it ran",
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
        agent: { tier: "small", model: "test/reviewer", thinking: null },
        rolePrompt: undefined,
        prompt: "review it",
        log: () => {},
        cancelled: () => false,
      }),
    );

    const records = await readAgentRecords(caller);
    expect(records).toMatchObject([{ handle: "reviewer:w1", role: "reviewer", caller, session }]);
    expect(await sessionThreads(records[0].session)).toHaveLength(1);
  },
  THREAD_TEST_TIMEOUT_MS,
);

test(
  "a task's launch leaves the record of its own session file",
  async () => {
    agents.isolated();
    const repo = await registeredRepo();
    useFakePiModels(repo);
    const task = await startTask(repo);
    await until(() => runnerEnded(task), THREAD_TEST_TIMEOUT_MS);
    const caller = { kind: "task" as const, id: task.id };
    const session = { dir: task.sessionDir, id: task.sessionId };

    const records = await readAgentRecords(caller);
    expect(records.length).toBeGreaterThan(0);
    for (const record of records) expect(record).toMatchObject({ handle: `coder:${task.id}`, role: "coder", caller, session });
    expect(await sessionFile(session)).not.toBeNull();
  },
  THREAD_TEST_TIMEOUT_MS,
);
