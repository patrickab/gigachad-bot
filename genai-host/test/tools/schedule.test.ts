// The `schedule_task`, `list_scheduled_tasks` and `delete_scheduled_task` tools (src/tools/schedule.ts).
import { afterEach, expect, test } from "bun:test";
import { BackendError } from "../../src/tools/backend";
import { type ScheduledTask, scheduleTools } from "../../src/tools/schedule";
import { type BackendRoutes, fakeBackendRequest, fakeToolDeps, startToolServer, TEST_SESSION, type TestToolServer } from "../support/toolServer";

const TASKS = `/threads/${TEST_SESSION}/scheduled-tasks`;
const TASK: ScheduledTask = {
  id: "task-1",
  title: "Morning report",
  prompt: "Report the\nfailed runs.",
  scheduleText: "Every day at 08:00",
  schedule: { cron: "0 8 * * *", runAt: null, timezone: "Europe/Berlin" },
  cwd: "/repo",
  threadId: null,
  nextRunAt: "2030-01-02T07:00:00Z",
  lastRun: { status: "failed", startedAt: "2030-01-01T07:00:00Z", error: "no slot" },
};

let server: TestToolServer | undefined;
afterEach(() => server?.close());

async function start(routes: BackendRoutes): Promise<TestToolServer> {
  server = await startToolServer({ tools: scheduleTools(fakeToolDeps({ requestBackend: fakeBackendRequest(routes) })) });
  return server;
}

test("a new task gets this machine's timezone, and its answer names the next run in the task's", async () => {
  const requests: unknown[] = [];
  const { callTool } = await start({ [`POST ${TASKS}`]: (body) => (requests.push(body), TASK) });
  const { text } = await callTool("schedule_task", { title: "Morning report", prompt: "Report.", cron: "0 8 * * *" });
  expect(requests).toMatchObject([
    { title: "Morning report", prompt: "Report.", schedule: { cron: "0 8 * * *", timezone: Intl.DateTimeFormat().resolvedOptions().timeZone } },
  ]);
  expect(text).toContain("next run 2030-01-02 08:00 Europe/Berlin");
});

test("a change passes on only what it names", async () => {
  const requests: unknown[] = [];
  const { callTool } = await start({ [`POST ${TASKS}/task-1`]: (body) => (requests.push(JSON.parse(JSON.stringify(body))), TASK) });
  await callTool("schedule_task", { id: "task-1", enabled: false });
  await callTool("schedule_task", { id: "task-1", cron: "0 9 * * *" });
  await callTool("schedule_task", { id: "task-1", cron: "0 9 * * 1", biweekly: true });
  expect(requests).toEqual([{ enabled: false }, { schedule: { cron: "0 9 * * *" } }, { schedule: { cron: "0 9 * * 1", biweekly: true } }]);
  for (const biweekly of [true, false]) {
    expect(await callTool("schedule_task", { id: "task-1", biweekly })).toMatchObject({ isError: true, text: expect.stringContaining("cron") });
  }
});

test("an unreadable time never reaches the backend, and a refusal of the backend is the tool's error", async () => {
  const { callTool } = await start({
    [`POST ${TASKS}`]: () => {
      throw new BackendError(422, "The time is in the past");
    },
  });
  expect(await callTool("schedule_task", { title: "a", prompt: "b", run_at: "tomorrow" })).toMatchObject({ isError: true, text: expect.stringContaining("ISO") });
  expect(await callTool("schedule_task", { title: "a", prompt: "b", run_at: "2001-01-01T08:00" })).toEqual({ isError: true, text: "The time is in the past" });
});

test("a paused single run counts as over only once its time has passed", async () => {
  const single = (runAt: string): ScheduledTask => ({ ...TASK, schedule: { ...TASK.schedule, cron: null, runAt }, nextRunAt: null });
  const { callTool } = await start({ [`GET ${TASKS}`]: () => [single("2999-01-01T07:00:00Z"), single("2001-01-01T07:00:00Z")] });
  const [ahead, past] = (await callTool("list_scheduled_tasks", {})).text.split("\n- ");
  expect(ahead).toContain(", paused,");
  expect(past).toContain(", no further run,");
});

test("the list shows each task on two lines with its last failure", async () => {
  const { callTool } = await start({ [`GET ${TASKS}`]: () => [TASK] });
  expect((await callTool("list_scheduled_tasks")).text).toBe(
    '- "Morning report" (id task-1), Every day at 08:00 (0 8 * * *), next run 2030-01-02 08:00 Europe/Berlin, new sessions in /repo, ' +
      "last run failed 2030-01-01 08:00 Europe/Berlin: no slot\n  Prompt: Report the failed runs.",
  );
});

test("a deletion names the task in its route", async () => {
  const deleted: string[] = [];
  const { callTool } = await start({ [`POST ${TASKS}/task-1/delete`]: () => void deleted.push("task-1") });
  expect(await callTool("delete_scheduled_task", { id: "task-1" })).toEqual({ isError: false, text: "Deleted." });
  expect(deleted).toEqual(["task-1"]);
});
