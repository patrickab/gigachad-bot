import { afterAll, afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CommandRunner, commandEnv, runCommand, runnerEnv } from "./run.ts";
import { until, restoreEnv } from "./base-test-kit.ts";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-run-test-")));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));
const runner = new CommandRunner();

const savedEnv = { ...process.env };
afterEach(() => restoreEnv(savedEnv));

test("a command (a gate, a hook) never inherits the runner's task-session and lock variables", async () => {
  process.env.FACTORY_TASK_SESSION = "1";
  process.env.FACTORY_TASK_LOCK = "/tmp/x.lock";
  const result = await runCommand(["sh", "-c", 'echo "${FACTORY_TASK_SESSION-unset} ${FACTORY_TASK_LOCK-unset} $GIT_EDITOR $EXTRA"'], { cwd: "/", env: { EXTRA: "e" }, maxStdoutChars: 1000 });
  expect(result.stdout.trim()).toBe("unset unset true e");
  expect(commandEnv({ FACTORY_TASK_SESSION: "1", PATH: "/bin" })).toEqual({ PATH: "/bin", GIT_EDITOR: "true", GIT_SEQUENCE_EDITOR: "true", GIT_REPLACE_REF_BASE: "refs/factory/landed/" });
});

test("a command started inside a booked command sees the booking, so it does not wait for its parent's cores", async () => {
  Object.assign(process.env, { FACTORY_SLOT_HELD: "1", FACTORY_TEST_JOBS: "4" });
  const result = await runCommand(["sh", "-c", 'echo "$FACTORY_SLOT_HELD $FACTORY_TEST_JOBS"'], { cwd: "/", maxStdoutChars: 1000 });
  expect(result.stdout.trim()).toBe("1 4");
});

test("a variable that is not handed on reaches a command but no runner", () => {
  const env = { PATH: "/bin", OPENAI_API_KEY: "made-up" };
  expect(runnerEnv(env)).toEqual({ PATH: "/bin" });
  expect(commandEnv(env)).toMatchObject(env);
});

test("a runner started by a launched session keeps the user's agent dir once the launch folder is removed", () => {
  const userAgentDir = join(scratch, "user-agent");
  const launchDir = join(scratch, "launch");
  const sessionAgentDir = join(launchDir, "agent");
  mkdirSync(join(userAgentDir, "factory"), { recursive: true });
  mkdirSync(sessionAgentDir, { recursive: true });
  symlinkSync(join(userAgentDir, "factory"), join(sessionAgentDir, "factory"));
  const env = runnerEnv({ PI_CODING_AGENT_DIR: sessionAgentDir });
  rmSync(launchDir, { recursive: true });
  expect(env.PI_CODING_AGENT_DIR).toBe(userAgentDir);
});

test.each([
  ["a plain factory folder", true],
  ["no factory folder yet", false],
])("a runner keeps an agent dir of its own with %s", (_, hasFactory) => {
  const agentDir = mkdtempSync(join(scratch, "own-agent-"));
  if (hasFactory) mkdirSync(join(agentDir, "factory"));
  expect(runnerEnv({ PI_CODING_AGENT_DIR: agentDir }).PI_CODING_AGENT_DIR).toBe(agentDir);
});

test.each([
  ["its input", "größe\nlast line", "größe\nlast line"],
  ["an empty input", "", ""],
  ["no input", undefined, ""],
])("a command run with %s reads just that on its standard input", async (_, input, read) => {
  const result = await runCommand(["cat"], { cwd: "/", input, maxStdoutChars: 1000 });
  expect(result).toMatchObject({ exitCode: 0, stdout: read });
});

test("a command that ends without reading its input keeps its own exit code", async () => {
  const moreThanAPipeHolds = "x".repeat(1_000_000);
  expect(await runCommand(["sh", "-c", "exit 3"], { cwd: "/", input: moreThanAPipeHolds })).toMatchObject({ exitCode: 3, killed: false });
});

describe("CommandRunner", () => {
  test("cancel kills the whole process group, a member that ignores SIGTERM too, and never reports exit 0", async () => {
    const own = new CommandRunner();
    const pidFile = join(scratch, "stubborn.pid");
    const running = own.run(["sh", "-c", `sh -c 'trap "" TERM; echo $$ > ${pidFile}; exec sleep 60' & wait`], { cwd: scratch });
    await until(() => existsSync(pidFile) && readFileSync(pidFile, "utf8").trim() !== "");
    const grandchild = Number(readFileSync(pidFile, "utf8"));
    own.cancel();
    const result = await running;
    expect(result).toMatchObject({ exitCode: null, killed: true });
    await until(() => {
      try {
        process.kill(grandchild, 0);
        return false;
      } catch {
        return true;
      }
    });
    expect(await own.run(["true"], { cwd: scratch })).toMatchObject({ exitCode: null, killed: true });
    own.reset();
    expect(await own.run(["true"], { cwd: scratch })).toMatchObject({ exitCode: 0, killed: false });
  });

  test("a command that leaves a daemon holding its pipes ends when the command exits", async () => {
    const result = await runner.run(["sh", "-c", "setsid sleep 30 & echo $!"], { cwd: scratch, maxStdoutChars: 100 });
    process.kill(Number(result.stdout), "SIGKILL");
    expect(result).toMatchObject({ exitCode: 0, killed: false });
  });

  test("a timeout kills the command and marks it", async () => {
    const result = await runner.run(["sleep", "60"], { cwd: scratch, timeoutMs: 100 });
    expect(result).toMatchObject({ exitCode: null, killed: true, timedOut: true });
  });
});
