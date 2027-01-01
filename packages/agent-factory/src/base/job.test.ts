import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { jobsOf, readJob, startJob, stopJob, type JobKind } from "./job.ts";
import { lockRunner, procStart } from "./lock.ts";
import type { RunnerEnv } from "./spawn.ts";
import { restoreEnv, until } from "./base-test-kit.ts";

type TestRecord = { origin: string | null; ended: boolean };

let home: string;
let kind: JobKind<TestRecord>;

const recordPath = (id: string) => join(home, `${id}.json`);
const goPath = (id: string) => join(home, `${id}.go`);
const lockPath = (id: string) => join(home, `${id}.lock`);

/** A runner that holds its job until `<id>.go` appears, then records the end through `runJob`. */
const RUNNER_SCRIPT = `
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { runJob } from ${JSON.stringify(join(import.meta.dirname, "job.ts"))};
const [id, home] = process.argv.slice(2);
const recordPath = join(home, id + ".json");
const kind = { name: "test job", files: (job) => ({ lock: join(home, job + ".lock"), log: join(home, job + ".log") }) };
await runJob(kind, id, async () => {
  while (!existsSync(join(home, id + ".go"))) await Bun.sleep(20);
  writeFileSync(recordPath, JSON.stringify({ ...JSON.parse(readFileSync(recordPath, "utf8")), ended: true }));
});
`;

beforeAll(() => {
  home = mkdtempSync(join(tmpdir(), "factory-job-"));
  const runner = join(home, "runner.ts");
  writeFileSync(runner, RUNNER_SCRIPT);
  kind = {
    name: "test job",
    runner,
    files: (id) => ({ lock: lockPath(id), log: join(home, `${id}.log`) }),
    ids: async () => readdirSync(home).filter((name) => name.endsWith(".json")).map((name) => name.slice(0, -".json".length)),
    read: async (id) => JSON.parse(readFileSync(recordPath(id), "utf8")) as TestRecord,
    ended: (record) => record.ended,
    origin: (record) => record.origin,
  };
});

afterAll(() => rmSync(home, { recursive: true, force: true }));

/** Starts job `id` of session `origin` and waits until its runner holds the lock. */
async function start(id: string, origin: string | null, cwd = home, vars: RunnerEnv = {}): Promise<number> {
  const declare = async () => writeFileSync(recordPath(id), JSON.stringify({ origin, ended: false }));
  const discard = async () => rmSync(recordPath(id), { force: true });
  await startJob(kind, id, { env: process.env, vars, cwd, args: [home], declare, discard });
  for (;;) {
    const pid = await lockRunner(lockPath(id), id);
    if (pid !== null) return pid;
    await Bun.sleep(20);
  }
}

const isAlive = async (pid: number) => (await procStart(pid)) !== null;
const environmentNames = (pid: number) => readFileSync(`/proc/${pid}/environ`, "utf8").split("\0").map((entry) => entry.split("=")[0]);

describe("detached jobs", () => {
  test("running while its runner holds the lock, ended once the record holds the end", async () => {
    const pid = await start("ends", "session-a");
    expect((await readJob(kind, "ends")).state).toBe("running");
    writeFileSync(goPath("ends"), "");
    await until(async () => !(await isAlive(pid)));
    expect((await readJob(kind, "ends")).state).toBe("ended");
    expect(existsSync(lockPath("ends"))).toBe(false);
  });

  test("a runner killed with its lock left behind reads interrupted", async () => {
    const pid = await start("dies", "session-a");
    process.kill(pid, "SIGKILL");
    await until(async () => !(await isAlive(pid)));
    expect(existsSync(lockPath("dies"))).toBe(true);
    expect((await readJob(kind, "dies")).state).toBe("interrupted");
  });

  test("jobsOf lists only the given session's jobs", async () => {
    await start("mine", "session-b");
    await start("theirs", "session-c");
    expect((await jobsOf(kind, "session-b")).map((job) => job.id)).toEqual(["mine"]);
    await Promise.all([stopJob(kind, "mine"), stopJob(kind, "theirs")]);
  });

  test("stopJob ends a running runner and leaves no process behind", async () => {
    const pid = await start("stopped", null);
    await stopJob(kind, "stopped");
    expect(await isAlive(pid)).toBe(false);
    expect(await lockRunner(lockPath("stopped"), "stopped")).toBeNull();
    expect((await readJob(kind, "stopped")).state).toBe("interrupted");
  });

  test.each([
    ["names its variables", "FACTORY_SCRATCH_STORE,FACTORY_SCRATCH_PORT", []],
    ["names none", "", ["FACTORY_SCRATCH_STORE"]],
  ])("a runner started by a sandbox that %s is no sandbox itself and inherits none of the named", async (_, sandboxNames, inherited) => {
    process.env.FACTORY_SANDBOX_ENV = sandboxNames;
    process.env.FACTORY_SCRATCH_STORE = "/scratch";
    try {
      const pid = await start("requested", null);
      const names = environmentNames(pid);
      expect(names).toContain("PATH");
      expect(names.filter((name) => ["FACTORY_SCRATCH_STORE", "FACTORY_SANDBOX_ENV"].includes(name))).toEqual(inherited);
      await stopJob(kind, "requested");
    } finally {
      delete process.env.FACTORY_SANDBOX_ENV;
      delete process.env.FACTORY_SCRATCH_STORE;
    }
  });

  test("a runner started inside a booked command inherits nothing of the booking", async () => {
    const savedEnv = { ...process.env };
    process.env.FACTORY_SLOT_HELD = "1";
    process.env.FACTORY_TEST_JOBS = "4";
    try {
      const pid = await start("booked", null);
      const names = environmentNames(pid);
      await stopJob(kind, "booked");
      expect(names).toContain("PATH");
      expect(names.filter((name) => ["FACTORY_SLOT_HELD", "FACTORY_TEST_JOBS"].includes(name))).toEqual([]);
    } finally {
      restoreEnv(savedEnv);
    }
  });

  test("a runner inherits no secret and no unlisted variable of its caller, but what it is given in `vars`", async () => {
    const savedEnv = { ...process.env };
    const withheld = { OPENAI_API_KEY: "made-up", GIGACHAD_DATABASE_URL: "postgresql://user:made-up@localhost/none", UNLISTED_VARIABLE: "made-up" };
    const handedOn = { GIT_CONFIG_COUNT: "1", GIT_CONFIG_KEY_0: "maintenance.auto", GIT_CONFIG_VALUE_0: "false", FACTORY_SCRATCH_STORE: "/scratch" };
    Object.assign(process.env, withheld, handedOn);
    try {
      const pid = await start("clean", null, home, { GIVEN_TOKEN: "made-up" });
      const names = environmentNames(pid);
      await stopJob(kind, "clean");
      expect(names).toEqual(expect.arrayContaining(["PATH", ...Object.keys(handedOn), "GIVEN_TOKEN"]));
      expect(names.filter((name) => name in withheld)).toEqual([]);
    } finally {
      restoreEnv(savedEnv);
    }
  });

  test("a runner that does not start leaves no lock and its declaration discarded", async () => {
    await expect(start("unstarted", null, join(home, "no-such-dir"))).rejects.toThrow();
    expect(existsSync(lockPath("unstarted"))).toBe(false);
    expect(existsSync(recordPath("unstarted"))).toBe(false);
  });
});
