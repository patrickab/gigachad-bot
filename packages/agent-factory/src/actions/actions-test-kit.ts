/**
 * What the tests of the actions share beside `core-test-kit.ts`: a stub of the task runners, for tests of what an action
 * records, answers or sends rather than of the run itself.
 * - `stubTaskRunners` replaces `startRunner` (`base/lock.ts`) for the whole process: a file using it registers
 *   `afterEach(() => mock.restore())`, else the stub reaches the test files after it
 */
import { spyOn, type Mock } from "bun:test";
import { appendFileSync } from "node:fs";
import { sessionFile } from "../agents/agent-runs.ts";
import * as lock from "../base/lock.ts";
import { fakeRecord, stateEntry, TASK_ENTRY, writeSession } from "../task/core-test-kit.ts";

/** Stands in for every task runner the test starts: it leaves the task `blocked` at once, without a process. */
export function stubTaskRunners(): Mock<typeof lock.startRunner> {
  return spyOn(lock, "startRunner").mockImplementation(async (runner) => {
    const [, id, sessionDir, sessionId] = runner.argv as [string, string, string, string];
    const session = await sessionFile({ dir: sessionDir, id: sessionId });
    if (session === null) writeSession({ ...fakeRecord(id, "/r"), sessionDir, sessionId }, [TASK_ENTRY, stateEntry("blocked")]);
    else appendFileSync(session, `${JSON.stringify(stateEntry("blocked"))}\n`);
    await lock.unlockFile(runner.lock);
  });
}

/** Each command sent through a new runner: the task's id and the command. */
export const sentCommands = (startRunner: Mock<typeof lock.startRunner>) => startRunner.mock.calls.map(([runner]) => [runner.argv[1], runner.argv.at(-1)]);
