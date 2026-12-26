/**
 * Messages for a coder whose runner is of a release that fetches none (`older-coders.ts`). A live runner is a stand-in
 * process that holds the task's lock and names its release in its command line, as a real one does; the start of one is
 * stubbed and read by its root and its argument.
 */
import { afterEach, expect, mock, spyOn } from "bun:test";
import { existsSync, mkdirSync, readFileSync, statSync, symlinkSync } from "node:fs";
import { join } from "node:path";
import type { NewPoolMessage, PostAddress } from "harness-bridge/message-pools";
import { pendingMessages, postMessage } from "../agents/message-client.ts";
import { parsePost, type PostRef } from "../agents/messages.ts";
import { caseTests, until } from "../base/base-test-kit.ts";
import { releasesDir } from "../base/home.ts";
import * as lock from "../base/lock.ts";
import { TASK_RUNNER_ENTRY } from "../base/release-roots.ts";
import { callAction } from "../core.ts";
import { makeRepo, runnerEnded, useCoreFixture, writeRestingTask } from "../task/core-test-kit.ts";
import { taskInboxPath } from "../task/launch.ts";
import { writeInboxOffset } from "../task/session-inbox.ts";
import { lockTask, taskLockPath, type TaskRecord } from "../task/tasks.ts";
import { deliverToCoderPost } from "./coder-delivery.ts";
import { coderSeat, type CoderSeat } from "./coder-seat.ts";
import { handOverToOlderCoder } from "./older-coders.ts";
import { useInProcessPools } from "./in-process-agents-test-kit.ts";

useInProcessPools();
useCoreFixture();
const test = caseTests();

const OLDER_RELEASE = "a".repeat(40);
const ends: (() => Promise<void>)[] = [];
afterEach(async () => {
  for (const end of ends.splice(0)) await end();
  mock.restore();
});

/** Makes a release without the coder pools the current one; answers its factory root. */
function makeOlderReleaseCurrent(): string {
  const root = join(releasesDir(), OLDER_RELEASE);
  mkdirSync(root, { recursive: true });
  symlinkSync(OLDER_RELEASE, join(releasesDir(), "current"));
  return root;
}

/** A live runner of `record` started from `root`. */
async function liveRunnerFrom(root: string, record: TaskRecord): Promise<void> {
  // It ends with its input, so also when this process dies.
  const runner = Bun.spawn(["sh", "-c", "read _", "sh", join(root, TASK_RUNNER_ENTRY), record.sessionId], { stdin: "pipe" });
  ends.push(async () => {
    runner.kill();
    await runner.exited;
  });
  await lockTask(record.id);
  await lock.handLockFile(taskLockPath(record.id), runner.pid);
  await until(async () => !(await runnerEnded(record)));
}

const seatOf = async (record: TaskRecord): Promise<CoderSeat> => (await coderSeat(record))!;
const waitingTexts = async (post: PostAddress) => (await pendingMessages(post)).map(({ message }) => message.text);
/** As the tool server does; a handover goes on after it. */
const deliver = (post: PostAddress) => deliverToCoderPost(post, parsePost(post) as Extract<PostRef, { role: "coder" }>, console.error);

async function tellCoder(record: TaskRecord, text: string): Promise<void> {
  const { pool, partner, post } = await seatOf(record);
  await postMessage({ kind: "message", pool, from: partner, to: post, text } satisfies NewPoolMessage);
}

test("a resting task of an older release gets the message as its runner's argument, with the sender line, and it leaves the pool", async () => {
  const root = makeOlderReleaseCurrent();
  const record = await writeRestingTask(makeRepo());
  const startRunner = spyOn(lock, "startRunner").mockImplementation(async (runner) => lock.unlockFile(runner.lock));
  await callAction("tasks.message", { id: record.id, text: "go on" });

  const [entry, ...args] = startRunner.mock.calls[0][0].argv;
  expect([entry, args.at(-1)]).toEqual([join(root, TASK_RUNNER_ENTRY), "From the supervisor:\ngo on"]);
  expect(startRunner).toHaveBeenCalledTimes(1);
  expect(await waitingTexts((await seatOf(record)).post)).toEqual([]);
});

test("a live runner of an older release gets each message once although two callers deliver, and only the sender waits for it to read", async () => {
  const record = await writeRestingTask(makeRepo(), "running");
  await liveRunnerFrom(join(releasesDir(), OLDER_RELEASE), record);
  await tellCoder(record, "first");
  await tellCoder(record, "second");
  const { post } = await seatOf(record);
  const inbox = taskInboxPath(record.id);
  await deliver(post);
  const sent = callAction("tasks.message", { id: record.id, text: "third" });
  await until(() => existsSync(inbox));
  // From now on the runner reads every line that arrives.
  const reading = setInterval(() => {
    void writeInboxOffset(inbox, statSync(inbox).size);
  }, 10);
  ends.push(async () => clearInterval(reading));

  await sent;
  const lines = readFileSync(inbox, "utf8").trim().split("\n").map((line) => (JSON.parse(line) as { text: string }).text);
  expect(lines).toEqual(["From the supervisor:\nfirst", "From the supervisor:\nsecond", "From the supervisor:\nthird"]);
  expect(await waitingTexts(post)).toEqual([]);
});

test("a message to a merging task of an older release stays in the pool", async () => {
  makeOlderReleaseCurrent();
  const startRunner = spyOn(lock, "startRunner");
  const merging = await writeRestingTask(makeRepo(true, "merging"), "merging");
  await tellCoder(merging, "waits");
  await expect(callAction("tasks.message", { id: merging.id, text: "refused" })).rejects.toMatchObject({ code: "refused" });
  const { post } = await seatOf(merging);
  await handOverToOlderCoder(merging, post, async ([oldest]) => oldest, undefined);

  expect(startRunner).not.toHaveBeenCalled();
  expect(await waitingTexts(post)).toEqual(["waits"]);
});
