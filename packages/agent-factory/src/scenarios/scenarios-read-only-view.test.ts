/**
 * Factory actions called from a session with a read-only view of the repository, end to end (`scenario-kit.ts`): the
 * command line in a real `bwrap` view, the real `systemd-run`, git, runners and `pi`; the model scripted.
 * - Each call's effect is read outside the view, from the recorded state and the repository
 * - Skipped without bubblewrap or a user manager
 */
import { afterAll, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { closeSync, mkdtempSync, openSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { inReadOnlyView, isReadOnlyViewTestable, until, withoutFakeSystemd } from "../base/base-test-kit.ts";
import { userRuntimeDirectory } from "../base/control-group.ts";
import { CLI_ENTRY } from "../base/release-call.ts";
import { ownFactoryRoot } from "../base/release-roots.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { isPlanLanded } from "../plan/plan-store.ts";
import { runnerEnded } from "../task/core-test-kit.ts";
import { listTasks } from "../task/tasks.ts";
import { listWaves } from "../wave/wave-store.ts";
import { askSupervisor, scenario, verdict, write, type Case, type Script } from "./scenario-kit.ts";

const GOAL = "feat: add planned";
const CLOSING = JSON.stringify({ summary: "one task", plan_complete: false, decisions: [{ key: "one-task", decision: "one task", reason: "one file" }] });
/** How long a cancel may take to be recorded; much less than the scenario has, so that a lost one fails as such. */
const RECORDED_MS = 60_000;
/** What a later turn of an orchestrator ends with. */
const RELAYED = JSON.stringify({ done: "nothing to pass on" });

/** The first round of the task `ASK` writes a file and waits for an answer; a task `HOLD` waits for one at once. */
let hasAsked = false;
const isViewTestable = await isReadOnlyViewTestable();
const script: Script = ({ role, prompt }) => {
  if (role === "reviewer") return verdict();
  if (role === "orchestrator") {
    if (prompt.includes("Write its changelog entry")) return "- The file is there";
    if (!prompt.includes("its brief is in ")) return RELAYED;
    return [{ name: "factory", args: { action: "waves.add", tasks: [{ key: "x", title: GOAL, request: "WRITE planned.txt" }] } }];
  }
  if (prompt.includes("HOLD")) return [askSupervisor("go on?")];
  const path = prompt.match(/WRITE (\S+)/)?.[1];
  return path === undefined ? undefined : [write(path, `${path}\n`)];
};
const afterTool: Script = ({ role, request }) => {
  if (role === "orchestrator") return CLOSING;
  if (role !== "coder" || hasAsked || !request.includes("ASK")) return undefined;
  hasAsked = true;
  return [askSupervisor("which name?")];
};

function runInView(c: Case, command: string[], stdin = "") {
  const env = { ...process.env, PATH: withoutFakeSystemd(process.env.PATH!), [AGENT_VALUE.sessionId]: c.origin };
  return Bun.spawn(inReadOnlyView(c.repo, command), { env, stdin: new Blob([stdin]), stdout: "pipe", stderr: "pipe" });
}

/** The action's result, called through the command line in the view; throws what the call printed when it failed. */
async function actInView(c: Case, action: string, params: Record<string, unknown>): Promise<any> {
  const call = runInView(c, ["bun", join(ownFactoryRoot, CLI_ENTRY), action, "-", "--call"], JSON.stringify(params));
  const [stdout, stderr] = await Promise.all([new Response(call.stdout).text(), new Response(call.stderr).text(), call.exited]);
  const answer = stdout === "" ? { error: stderr } : JSON.parse(stdout);
  if (answer.error !== undefined) throw new Error(`${action} in the view: ${JSON.stringify(answer.error)}`);
  return answer.result;
}

/** An approved plan with one specification whose start nobody asked for yet: its records alone. */
async function addApprovedPlan(c: Case, planName: string): Promise<void> {
  const { logs } = await openBrainstorm(c.repo);
  await logs.specification.add({ plan_name: planName, title: GOAL, requirements: ["the file planned.txt"] }, "user");
  await logs.plan.add({ plan_name: planName, approved: "yes" }, "user");
}

/** What still runs with the case's folder in its environment: processes by command line, and services of the user manager. */
function leftovers(dir: string): string[] {
  const readProcess = (pid: string, file: string): string => {
    try {
      return readFileSync(`/proc/${pid}/${file}`, "utf8");
    } catch {
      return ""; // ended, or another user's
    }
  };
  const pids = readdirSync("/proc").filter((name) => /^\d+$/.test(name) && name !== String(process.pid));
  const processes = pids.filter((pid) => readProcess(pid, "environ").includes(dir)).map((pid) => readProcess(pid, "cmdline").replaceAll("\0", " "));
  const env = { ...process.env, XDG_RUNTIME_DIR: userRuntimeDirectory() };
  const units = Bun.spawnSync(["systemctl", "--user", "show", "run-*", "--property=Id,Environment,Description"], { env }).stdout.toString();
  return [...processes, ...units.split("\n\n").filter((unit) => unit.includes(dir))].filter(Boolean);
}

let caseDir: string | undefined;
afterAll(() => {
  if (caseDir !== undefined) expect(leftovers(caseDir)).toEqual([]);
});

scenario(
  "V1 actions called in a read-only view of the repository have the effect they have outside",
  script,
  async (c) => {
    caseDir = c.dir;
    await c.act("repos.add");
    const stateOf = async (id: string) => (await c.act("tasks.get", { id })).state;

    const plainWrite = runInView(c, ["touch", join(c.repo, "plain-write")]);
    expect(await plainWrite.exited).not.toBe(0);
    expect(await new Response(plainWrite.stderr).text()).toContain("Read-only file system");

    const { id } = await c.act("tasks.start", { title: "feat: add asked", request: "ASK WRITE asked.txt" });
    await c.until(async () => (await stateOf(id)) === "waiting_answer");
    const diff = await actInView(c, "tasks.diff", { id });
    expect(diff.files).toEqual([{ path: "asked.txt", added: 1, removed: 0 }]);

    await actInView(c, "tasks.cancel", { id });
    expect(await stateOf(id)).toBe("cancelled");
    const task = (await listTasks()).find((record) => record.id === id)!;
    await c.until(() => runnerEnded(task));

    // The question still stands, so the retry brings its answer.
    await actInView(c, "tasks.retry", { id, message: "as it is" });
    await c.until(async () => (await stateOf(id)) === "done", RECORDED_MS);
    expect(c.git("show", "main:asked.txt")).toBe("asked.txt");

    const { wave } = await c.act("waves.start", { tag: "v1", title: "feat: wave", request: "review", tasks: [{ key: "held", title: "feat: hold", request: "HOLD" }] });
    const waveNow = async () => (await c.act("waves.get", { id: wave.id })).wave;
    const taskNow = async (key: string) => (await waveNow()).tasks.find((task: { key: string }) => task.key === key);
    await c.until(async () => (await taskNow("held")).state === "waiting_answer");
    await actInView(c, "waves.add", { id: wave.id, tasks: [{ key: "added", title: "feat: add added", request: "WRITE added.txt" }] });
    await c.until(async () => (await taskNow("added"))?.state === "done");

    await actInView(c, "waves.cancel", { id: wave.id });
    await c.until(async () => (await waveNow()).stage === "cancelled" && (await taskNow("held")).state === "cancelled", RECORDED_MS);

    await addApprovedPlan(c, "viewed");
    await actInView(c, "plans.start", { plan: "viewed" });
    expect((await listWaves({ repo: c.repo })).map(({ declaration }) => declaration.title)).toContain(GOAL);
    await c.until(async () => {
      await c.act("plans.start");
      return isPlanLanded("repo/viewed");
    });
    expect(c.git("show", "main:planned.txt")).toBe("planned.txt");
  },
  { afterTool, isSkipped: !isViewTestable },
);

/** The factory's command lines that run with `marker` in their environment. */
function callsMarked(marker: string): number[] {
  const isMarkedCall = (pid: string): boolean => {
    try {
      const commandLine = readFileSync(`/proc/${pid}/cmdline`, "utf8").split("\0");
      return commandLine[1]?.endsWith(CLI_ENTRY) === true && readFileSync(`/proc/${pid}/environ`, "utf8").split("\0").includes(marker);
    } catch {
      return false; // ended, or another user's
    }
  };
  return readdirSync("/proc").filter((name) => /^\d+$/.test(name) && isMarkedCall(name)).map(Number);
}

test.skipIf(!isViewTestable)("a call made in a read-only view ends with its caller, also a killed one", async () => {
  const name = "VIEW_CALLER_TEST";
  const value = crypto.randomUUID();
  // The call waits for its parameters on a FIFO this test holds open; `exec` makes the printed pid the caller's.
  const command = ["sh", "-c", 'echo $$; exec "$@"', "sh", "bun", join(ownFactoryRoot, CLI_ENTRY), "tasks.get", "-", "--call"];
  const env = { ...process.env, PATH: withoutFakeSystemd(process.env.PATH!), [name]: value };
  const fifoDir = mkdtempSync(join(tmpdir(), "view-caller-"));
  execFileSync("mkfifo", [join(fifoDir, "params")]);
  const params = openSync(join(fifoDir, "params"), "r+");
  const shell = Bun.spawn(inReadOnlyView(tmpdir(), command), { env, stdin: params, stdout: "pipe" });
  try {
    const callerPid = Number(new TextDecoder().decode((await shell.stdout.getReader().read()).value));
    const outsideCalls = () => callsMarked(`${name}=${value}`).filter((pid) => pid !== callerPid);
    await until(() => outsideCalls().length === 1);

    process.kill(callerPid, "SIGKILL");
    await until(() => outsideCalls().length === 0, 10_000);
  } finally {
    closeSync(params);
    rmSync(fifoDir, { recursive: true });
  }
}, 60_000);
