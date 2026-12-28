import { afterEach, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { chmod, readFile, readdir } from "node:fs/promises";
import { join } from "node:path";
import type { SessionId } from "harness-bridge";
import { createProcessTools, runningTerminal } from "../../src/tools/process";
import { startToolServer, TEST_ROLE, TEST_SESSION } from "../support/toolServer";
import { callTerminal, cleanUpTerminals, logContaining, onCleanUp, POLL_INTERVAL_MS, startTerminal, waitFor, type TerminalHarness } from "./terminalHarness";

afterEach(cleanUpTerminals);

function injectionOf(harness: TerminalHarness, name: string) {
  return harness.deps.injections.find(({ context }) => context.source.kind === "process" && context.source.name === `agent-${name}`);
}

/** Puts a `tmux` first on PATH that runs `beforeRunnerEnds` and kills the runner once its `pipe-pane` returned; answers the directory. */
async function endRunnersAfterPipePane(directory: string, beforeRunnerEnds: string): Promise<string> {
  const wrapperDirectory = join(directory, "tmux-wrapper");
  const wrapper = join(wrapperDirectory, "tmux");
  const script = `#!/bin/sh\n'${Bun.which("tmux")}' "$@" || exit\nif [ "$1" = pipe-pane ]; then ${beforeRunnerEnds}; kill -9 $PPID; fi\n`;
  await Bun.write(wrapper, script);
  await chmod(wrapper, 0o755);
  const originalPath = process.env.PATH;
  process.env.PATH = `${wrapperDirectory}:${originalPath}`;
  onCleanUp(async () => {
    process.env.PATH = originalPath;
  });
  return wrapperDirectory;
}

/** Command lines of the live processes whose environment holds `text`. */
async function processesWithEnvironment(text: string): Promise<string[]> {
  const processIds = (await readdir("/proc")).filter((entry) => /^\d+$/.test(entry));
  const commandLines = await Promise.all(
    processIds.map(async (processId) => {
      const environment = await readFile(`/proc/${processId}/environ`, "utf8").catch(() => "");
      return environment.includes(text) ? readFile(`/proc/${processId}/cmdline`, "utf8").catch(() => "") : "";
    }),
  );
  return commandLines.filter((commandLine) => commandLine !== "");
}

describe("terminal", () => {
  test("start, logs, send, keys, list and stop run a process in the session's workspace", async () => {
    const harness = await startTerminal();
    const started = await callTerminal(harness, { op: "start", name: "repl", command: 'pwd; while read line; do echo "got $line"; done' });
    expect(started.isError).toBe(false);

    expect(await logContaining(harness, "repl", harness.workspace)).toContain(harness.workspace);
    expect((await callTerminal(harness, { op: "send", name: "repl", text: "hello" })).text).toBe("sent");
    await logContaining(harness, "repl", "got hello");
    expect((await callTerminal(harness, { op: "logs", name: "repl", grep: "^GOT", lines: 5 })).text).toBe("got hello");
    expect((await callTerminal(harness, { op: "list" })).text).toMatch(/^agent-repl\trunning\t/);

    const interrupted = await callTerminal(harness, { op: "start", name: "sleeper", command: "echo sleeping; sleep 100" });
    expect(interrupted.isError).toBe(false);
    await logContaining(harness, "sleeper", "sleeping");
    expect((await callTerminal(harness, { op: "keys", name: "sleeper", text: "C-c" })).text).toBe("sent");
    const injection = await waitFor("the interrupted process's exit report", () => injectionOf(harness, "sleeper"));
    expect(injection.context.summary).toContain("exited 130");

    const stopped = await callTerminal(harness, { op: "stop", name: "repl" });
    expect(stopped.text).toContain("agent-repl");
    expect(stopped.text).toContain("got hello");
    expect((await callTerminal(harness, { op: "list" })).text).not.toMatch(/agent-repl\trunning/);
    expect((await callTerminal(harness, { op: "logs", name: "repl", grep: "got" })).text).toBe("got hello");
    await harness.processTools.poll();
    expect(injectionOf(harness, "repl")).toBeUndefined();
  });

  test("a reading session starts and types into no process, but can read, list and stop those it has", async () => {
    let isReading = false;
    const harness = await startTerminal({ isReadOnlySession: async () => isReading });
    await callTerminal(harness, { op: "start", name: "repl", command: 'echo ready; while read line; do echo "got $line"; done' });
    await logContaining(harness, "repl", "ready");

    isReading = true;
    const refusedCalls: Record<string, string>[] = [
      { op: "start", name: "job", command: "touch started" },
      { op: "send", name: "repl", text: "typed" },
      { op: "keys", name: "repl", text: "C-c" },
    ];
    for (const refusedCall of refusedCalls) {
      const refused = await callTerminal(harness, refusedCall);
      expect(refused.isError).toBe(true);
      expect(refused.text).toContain("request_worktree");
    }

    // Still running: `keys` did not interrupt it; the only one: `start` left no run
    expect((await callTerminal(harness, { op: "list" })).text).toMatch(/^agent-repl\trunning\t[^\n]*$/);
    const readLog = await callTerminal(harness, { op: "logs", name: "repl" });
    expect(readLog.text).toContain("ready");
    expect(readLog.text).not.toContain("typed");
    expect((await callTerminal(harness, { op: "stop", name: "repl" })).isError).toBe(false);
    expect((await callTerminal(harness, { op: "list" })).text).not.toContain("running");
    expect(await readdir(harness.workspace)).not.toContain("started");
  });

  test("an exit is reported to the owning session once and a failed one notifies the user, also across a restart", async () => {
    const harness = await startTerminal();
    await callTerminal(harness, { op: "start", name: "job", command: "echo first output; exit 3" });

    const injection = await waitFor("the exit report", () => harness.deps.injections[0]);
    expect(injection.session).toBe(TEST_SESSION);
    expect(injection.context.summary).toBe("agent-job exited 3");
    expect(harness.deps.errorNotices).toEqual([{ session: TEST_SESSION, text: "job exited 3" }]);

    harness.processTools.close();
    const restarted = createProcessTools(harness.deps, {
      stateDirectory: harness.stateDirectory,
      tmuxSocketPath: join(harness.stateDirectory, "unused-tmux.sock"),
      pollIntervalMs: POLL_INTERVAL_MS,
      isolateFromService: false,
    });
    onCleanUp(async () => restarted.close());
    await restarted.poll();
    expect(harness.deps.injections).toHaveLength(1);
    expect(harness.deps.publishedUiParts).toHaveLength(1);
    expect(harness.deps.errorNotices).toHaveLength(1);
  });

  test("a session's running processes are named by tmux socket and session, until the last one ends", async () => {
    const harness = await startTerminal();
    const { tmuxSocketPath } = harness;
    expect(await runningTerminal(TEST_SESSION, tmuxSocketPath)).toBeNull();

    await callTerminal(harness, { op: "start", name: "nap", command: "sleep 600" });
    const terminal = (await runningTerminal(TEST_SESSION, tmuxSocketPath))!;
    expect(terminal.socketPath).toBe(tmuxSocketPath);
    const listing = spawnSync("tmux", ["-S", terminal.socketPath, "list-windows", "-t", `=${terminal.session}`, "-F", "#{window_name}"]);
    expect(listing.stdout.toString()).toBe("agent-nap\n");
    expect(await runningTerminal("another-session" as SessionId, tmuxSocketPath)).toBeNull();

    await callTerminal(harness, { op: "stop", name: "nap" });
    await waitFor("the end of the window", async () => (await runningTerminal(TEST_SESSION, tmuxSocketPath)) === null || undefined);
  });

  test("the whole output of a run is in its log", async () => {
    const harness = await startTerminal();
    const lastNumber = 30_000;
    await callTerminal(harness, { op: "start", name: "count", command: `seq 1 ${lastNumber}` });
    await waitFor("the exit report", () => harness.deps.injections[0]);

    const sessionFolder = (await readdir(harness.stateDirectory))[0]!;
    const log = await readFile(join(harness.stateDirectory, sessionFolder, "count.log"), "utf8");
    const numbers = Array.from({ length: lastNumber }, (_, index) => `${index + 1}\r\n`).join("");
    expect(log === `${numbers}\r\n[process exited 0]\r\n`).toBe(true);
  });

  test.each([
    { output: "no output", printOutput: ":" },
    { output: "more output under way than the FIFO holds", printOutput: "head -c 1000000 /dev/zero | tr '\\0' x > /dev/tty" },
  ])("a runner that ends before it opens the FIFO leaves no shell behind, with $output", async ({ printOutput }) => {
    const harness = await startTerminal();
    const wrapperDirectory = await endRunnersAfterPipePane(harness.workspace, printOutput);
    await callTerminal(harness, { op: "start", name: "job", command: "true" });

    await waitFor("the end of every process of the window", async () => (await processesWithEnvironment(wrapperDirectory)).length === 0 || undefined);
  });

  test("a line matching notify wakes the session while the process runs, and stopping it reports nothing", async () => {
    const harness = await startTerminal();
    await callTerminal(harness, { op: "start", name: "server", command: "echo Listening on 1234; sleep 100", notify: "listening" });
    const wake = await waitFor("the notify wake", () => harness.deps.wakes[0]);
    expect(wake.line).toContain("agent-server");
    expect(wake.line).toContain("still running");
    expect(wake.line).not.toContain("1234");
    await callTerminal(harness, { op: "stop", name: "server" });
    await harness.processTools.poll();
    expect(harness.deps.wakes).toHaveLength(1);
    expect(harness.deps.injections).toEqual([]);
    expect(harness.deps.publishedUiParts).toEqual([]);
  });

  test("a line matching notify printed while no genai-host ran wakes the session after the next start, an earlier one not again", async () => {
    const harness = await startTerminal();
    const command = "echo ready one; until [ -e release ]; do sleep 0.05; done; echo ready two; sleep 100";
    await callTerminal(harness, { op: "start", name: "server", command, notify: "ready" });
    await waitFor("the first wake", () => harness.deps.wakes[0]);
    await harness.processTools.poll();
    harness.processTools.close();
    await Bun.write(join(harness.workspace, "release"), "");
    await logContaining(harness, "server", "ready two");

    const { stateDirectory, tmuxSocketPath } = harness;
    const restarted = createProcessTools(harness.deps, { stateDirectory, tmuxSocketPath, pollIntervalMs: POLL_INTERVAL_MS, isolateFromService: false });
    onCleanUp(async () => restarted.close());
    await restarted.poll();
    await restarted.poll();
    expect(harness.deps.wakes).toHaveLength(2);
    expect(harness.deps.wakes[1]!.line).toContain("printed 1 line(s)");
  });

  test("ending a deleted session ends its processes, removes its folder and reports nothing, and leaves another session's alone", async () => {
    const harness = await startTerminal({}, [], { hangupGraceMs: 500 });
    const otherServer = await startToolServer({ tools: harness.processTools.tools, session: "other-session" as SessionId });
    onCleanUp(() => otherServer.close());
    await otherServer.callTool("terminal", { op: "start", name: "other", command: "exec sleep 61" });
    const [otherFolder] = await readdir(harness.stateDirectory);
    // One ends on the hangup, one ignores it, one ignores it in a kernel session of its own; short, should the end fail
    const command = "sleep 62 & nohup sleep 63 & nohup setsid sleep 64 & echo ready; wait";
    await callTerminal(harness, { op: "start", name: "server", command, notify: "never printed" });
    await logContaining(harness, "server", "ready");
    const sleepers = async () => {
      const commandLines = await processesWithEnvironment(`PWD=${harness.workspace}`);
      return commandLines.filter((commandLine) => commandLine.startsWith("sleep\0")).map((commandLine) => commandLine.split("\0")[1]).sort();
    };
    await waitFor("every sleeper", async () => (await sleepers()).length === 4 || undefined);
    await waitFor("both status lines", () => harness.deps.statuses.length === 2 || undefined);

    await harness.processTools.endSession(TEST_SESSION);
    await harness.processTools.poll();

    expect(await sleepers()).toEqual(["61"]);
    expect(await readdir(harness.stateDirectory)).toEqual([otherFolder!]);
    expect((await otherServer.callTool("terminal", { op: "list" })).text).toMatch(/^agent-other\trunning\t/);
    expect(harness.deps.statuses).toHaveLength(2);
    const { wakes, injections, publishedUiParts, errorNotices } = harness.deps;
    expect([wakes, injections, publishedUiParts, errorNotices]).toEqual([[], [], [], []]);
  });

  test("a start under way when its session is deleted leaves no process and no folder", async () => {
    let releaseSecret: (value: string) => void = () => {};
    const secretValue = new Promise<string>((resolveValue) => (releaseSecret = resolveValue));
    let isSecretAsked = false;
    const resolve = () => {
      isSecretAsked = true;
      return secretValue;
    };
    const harness = await startTerminal({ secrets: { resolve } });
    const starting = callTerminal(harness, { op: "start", name: "late", command: "sleep 65", secrets: { TOKEN: "DEPLOY_TOKEN" } });
    await waitFor("the secret's lookup", () => isSecretAsked || undefined);

    await harness.processTools.endSession(TEST_SESSION);
    releaseSecret("value");
    await starting;

    expect(await processesWithEnvironment(`PWD=${harness.workspace}`)).toEqual([]);
    expect(await readdir(harness.stateDirectory)).toEqual([]);
    expect(harness.deps.statuses).toEqual([]);
  });

  test("a process gets the child allowlist, not genai-host's tokens and keys", async () => {
    process.env.GIGACHAD_TOOLS_TOKEN = "tools-token-must-not-leak";
    onCleanUp(async () => {
      delete process.env.GIGACHAD_TOOLS_TOKEN;
    });
    const harness = await startTerminal();
    await callTerminal(harness, { op: "start", name: "env", command: 'echo "home=$HOME"; env; echo end of environment; sleep 100' });
    await logContaining(harness, "env", "end of environment");
    const output = (await callTerminal(harness, { op: "logs", name: "env", lines: 1000 })).text;
    expect(output).toContain(`home=${process.env.HOME}`);
    expect(output).toContain(`MEMORY_STORE_SESSION=${TEST_SESSION}`);
    expect(output).not.toContain("GIGACHAD_TOOLS_TOKEN");
  });

  test("a session without a workspace must give cwd", async () => {
    const harness = await startTerminal({ sessionWorkspace: async () => undefined });
    const refused = await callTerminal(harness, { op: "start", name: "job", command: "true" });
    expect(refused.isError).toBe(true);
    expect(refused.text).toContain("cwd");
    const started = await callTerminal(harness, { op: "start", name: "job", command: "pwd", cwd: harness.workspace });
    expect(started.isError).toBe(false);
    await logContaining(harness, "job", harness.workspace);
  });

  test("an allow-listed secret is injected by name and masked in the log on disk, logs, wake lines and exit report", async () => {
    const secretValue = "s3cr3t-value-42";
    const resolveCalls: { session: SessionId; role: string; secret: string }[] = [];
    const harness = await startTerminal({
      secrets: {
        resolve: async (session, role, secret) => {
          resolveCalls.push({ session, role, secret });
          return secretValue;
        },
      },
    });
    const started = await callTerminal(harness, {
      op: "start",
      name: "deploy",
      command: 'echo "token is $API_TOKEN"; exit 0',
      notify: secretValue,
      secrets: { API_TOKEN: "DEPLOY_TOKEN" },
    });
    expect(started.isError).toBe(false);
    expect(resolveCalls).toEqual([{ session: TEST_SESSION, role: TEST_ROLE, secret: "DEPLOY_TOKEN" }]);

    const injection = await waitFor("the exit report", () => harness.deps.injections[0]);
    const logsResult = (await callTerminal(harness, { op: "logs", name: "deploy" })).text;
    const sessionFolder = (await readdir(harness.stateDirectory))[0]!;
    const logOnDisk = await readFile(join(harness.stateDirectory, sessionFolder, "deploy.log"), "utf8");
    const everyWakeLine = harness.deps.wakes.map(({ line }) => line).join("\n");
    const exitReport = JSON.stringify([injection, harness.deps.publishedUiParts]);

    expect(injection.context.summary).toBe("agent-deploy exited 0");
    expect(harness.deps.errorNotices).toEqual([]);
    for (const sent of [logOnDisk, logsResult, exitReport]) {
      expect(sent).toContain("token is [secret API_TOKEN]");
    }
    for (const sent of [logOnDisk, logsResult, everyWakeLine, exitReport]) {
      expect(sent).not.toContain(secretValue);
    }
  });
});
