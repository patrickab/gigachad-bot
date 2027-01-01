/**
 * Commands of the pipeline (hooks, gates, git, the reviewer child), each in its own process group.
 * - Memory per command is bounded: the end of the output, and stdout only as far as the caller asks for it
 * - `pi.exec` is not used: it reports a killed command as exit 0 and kills only the direct child
 * - A command never inherits the runners' private env (`commandEnv`): a gate that runs the factory's own tests must
 *   not see itself as a task session, a lock holder or a wave's task
 * - A sandbox (`SANDBOX_ENV`, an app's preview) calls the real factory with variables of its own: the call reads them,
 *   nothing it starts inherits them (`inheritableEnv`), and it starts no work it was not asked for
 * - Git in a command takes a landed branch for merged, whose commits its target's own history does not show (`LANDED_HISTORY_ENV`)
 * - The mark of a booked command (`SLOT_HELD_ENV`, `TEST_JOBS_ENV`) reaches the commands it starts, which would wait for
 *   the cores it holds, and no runner (`runnerEnv`), which outlives it
 * - A runner gets only the variables `harness-bridge/handed-on-environment` lists (`runnerEnv`), so no secret of whoever
 *   called the factory reaches what it starts
 */
import { type ChildProcessByStdio, spawn } from "node:child_process";
import type { Readable, Writable } from "node:stream";
import { handedOnEnvironment } from "harness-bridge/handed-on-environment";
import type { Timeout } from "../answers.ts";
import { AGENT_VALUE } from "./agent-values.ts";
import { withUserAgentDir } from "./home.ts";

const KILL_GRACE_MS = 5000;
/** How long the pipes of a command that has exited may still deliver output. */
const EXIT_DRAIN_MS = 1000;
/** Enough for any tail the pipeline shows, small enough to hold for every command. */
const OUTPUT_KEEP_CHARS = 64_000;
/** A git command that would open an editor (`rebase --continue`, `commit` without `-m`) takes the message as it is: no command has a TTY. */
const NO_EDITOR_ENV = { GIT_EDITOR: "true", GIT_SEQUENCE_EDITOR: "true" };
/**
 * Git reads its replace refs here (contract landed-history): a landed commit has the landed branch's last commit as one
 * more parent, so ancestry, merge bases and ranges answer as after a merge commit. Git without it sees the clean history.
 */
export const LANDED_HISTORY_ENV = { GIT_REPLACE_REF_BASE: "refs/factory/landed/" };
/** The merge to tell an agent or person to run: their shell has no `LANDED_HISTORY_ENV`, without which it reports conflicts the factory's merge has not. */
export const LANDED_HISTORY_MERGE = `GIT_REPLACE_REF_BASE=${LANDED_HISTORY_ENV.GIT_REPLACE_REF_BASE} git merge`;
/** The runners' own variables (`runner.ts`, `wave-runner.ts`), never passed on to a command or another runner. */
const RUNNER_ONLY_ENV: readonly string[] = [AGENT_VALUE.taskSession, AGENT_VALUE.taskLock, AGENT_VALUE.taskWave];

/** Set in a booked command (`pool/core-budget.ts`): the cores it may use, and that what it runs books none of its own. */
export const TEST_JOBS_ENV = "FACTORY_TEST_JOBS";
export const SLOT_HELD_ENV = "FACTORY_SLOT_HELD";

/** Set by a sandbox that calls the factory: the comma-separated names of the variables that are its own, maybe none. */
export const SANDBOX_ENV = "FACTORY_SANDBOX_ENV";

/** Whether a sandbox calls: the call answers from what is recorded and leaves catching up to the next normal call. */
export function isSandboxCall(): boolean {
  return process.env[SANDBOX_ENV] !== undefined;
}

/** `env` as a command or runner may inherit it: without `RUNNER_ONLY_ENV` and without a calling sandbox's variables. */
export function inheritableEnv(env: Record<string, string | undefined>): Record<string, string | undefined> {
  const sandboxNames = (process.env[SANDBOX_ENV] ?? "").split(",");
  const inheritable = { ...env };
  for (const key of [...RUNNER_ONLY_ENV, SANDBOX_ENV, ...sandboxNames]) delete inheritable[key];
  return inheritable;
}

/**
 * The environment of a detached runner: what `handedOnEnvironment` lets through of the `inheritableEnv` of `env`, without
 * the booking it is started in, and with the user's agent dir (`withUserAgentDir`), as it outlives the session that starts it.
 */
export function runnerEnv(env: Record<string, string | undefined>): Record<string, string | undefined> {
  const { [SLOT_HELD_ENV]: _held, [TEST_JOBS_ENV]: _jobs, ...unbooked } = inheritableEnv(env);
  return withUserAgentDir(handedOnEnvironment(unbooked));
}

/** The environment of a command: the `inheritableEnv` of `base`, plus `NO_EDITOR_ENV`, `LANDED_HISTORY_ENV` and `extra`. */
export function commandEnv(base: Record<string, string | undefined>, extra: Record<string, string> = {}): Record<string, string | undefined> {
  return inheritableEnv({ ...base, ...NO_EDITOR_ENV, ...LANDED_HISTORY_ENV, ...extra });
}

export interface CommandOptions {
  cwd: string;
  /** Added to the process environment. */
  env?: Record<string, string>;
  timeoutMs?: number;
  /** What the command reads on its standard input; without it that is empty. */
  input?: string;
  /** How much of stdout to keep from its start. Without it only `output` holds the end. */
  maxStdoutChars?: number;
  /** What to spawn in place of the command, which it must exec (`machine-usage.ts`); called once, right before the spawn. */
  spawnAs?: (argv: string[]) => string[];
  /** Called with each piece of stdout and stderr as it arrives. */
  onOutput?: (chunk: string) => void;
}

export interface CommandResult {
  /** Null when a signal ended the command or it could not start. */
  exitCode: number | null;
  killed: boolean;
  timedOut: boolean;
  durationMs: number;
  /** Stdout up to `maxStdoutChars`, empty when none was asked for. */
  stdout: string;
  /** True when stdout was longer than what `stdout` holds. */
  stdoutTruncated: boolean;
  /** The end of stdout and stderr in arrival order. */
  output: string;
}

export type Exec = (argv: string[], options: CommandOptions) => Promise<CommandResult>;

let recordTimeout: (timeout: Timeout) => void = () => undefined;

/** Where this process records the timeouts that end a step: a task's session (its Pi), a wave's log (its runner). */
export function recordTimeoutsIn(record: (timeout: Timeout) => void): void {
  recordTimeout = record;
}

export function timeoutText({ what, ms }: Timeout): string {
  return `${what} timed out after ${ms >= 60_000 ? `${Math.round(ms / 60_000)} min` : `${ms / 1000} s`}`;
}

/** Records that `what` ran into its limit `ms`; answers it as text for the step's error. */
export function timedOut(what: string, ms: number): string {
  recordTimeout({ what, ms });
  return timeoutText({ what, ms });
}

/** Starts `argv` in its own process group. `kills`, when given, holds the kill of the command while it runs. */
function spawnCommand(argv: string[], options: CommandOptions, kills?: Set<() => void>): Promise<CommandResult> {
  return new Promise((resolve) => {
    const started = Date.now();
    const keep = options.maxStdoutChars ?? 0;
    let stdout = "";
    let stdoutTruncated = false;
    let output = "";
    let killed = false;
    let timedOut = false;
    let finished = false;
    const [file, ...args] = options.spawnAs?.(argv) ?? argv;
    const child = spawn(file, args, {
      cwd: options.cwd,
      env: commandEnv(process.env, options.env),
      detached: true,
      stdio: [options.input === undefined ? "ignore" : "pipe", "pipe", "pipe"],
    }) as ChildProcessByStdio<Writable | null, Readable, Readable>;
    // A command may end without reading its input: that is no failure of its own.
    child.stdin?.on("error", () => undefined);
    child.stdin?.end(options.input);
    // Decoded by the stream, so a multi-byte character split over two chunks stays whole.
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    const signalGroup = (signal: NodeJS.Signals) => {
      if (child.pid === undefined) return;
      try {
        process.kill(-child.pid, signal);
      } catch {
        // the group is already gone
      }
    };
    let forceKill: ReturnType<typeof setTimeout> | undefined;
    let drain: ReturnType<typeof setTimeout> | undefined;
    const kill = () => {
      if (killed) return;
      killed = true;
      signalGroup("SIGTERM");
      forceKill = setTimeout(() => signalGroup("SIGKILL"), KILL_GRACE_MS);
    };
    const timeout =
      options.timeoutMs === undefined
        ? undefined
        : setTimeout(() => {
            timedOut = true;
            kill();
          }, options.timeoutMs);
    const finish = (exitCode: number | null) => {
      if (finished) return;
      finished = true;
      clearTimeout(timeout);
      clearTimeout(forceKill);
      clearTimeout(drain);
      kills?.delete(kill);
      // Members of a killed group that ignored SIGTERM do not outlive the command.
      if (killed) signalGroup("SIGKILL");
      child.stdout.destroy();
      child.stderr.destroy();
      resolve({ exitCode, killed, timedOut, durationMs: Date.now() - started, stdout, stdoutTruncated, output });
    };
    kills?.add(kill);
    child.stdout.on("data", (chunk: string) => {
      options.onOutput?.(chunk);
      const room = keep - stdout.length;
      if (room > 0) stdout += chunk.slice(0, room);
      if (chunk.length > room) stdoutTruncated = true;
      output = (output + chunk).slice(-OUTPUT_KEEP_CHARS);
    });
    child.stderr.on("data", (chunk: string) => {
      options.onOutput?.(chunk);
      output = (output + chunk).slice(-OUTPUT_KEEP_CHARS);
    });
    child.on("error", (error) => {
      output += `${argv[0]}: ${error.message}\n`;
      finish(null);
    });
    // `close` waits for every holder of the pipes. A command that left a daemon behind them has ended at `exit`:
    // what is still in the pipes gets a short drain, then the command counts as ended.
    child.on("exit", (code) => {
      drain = setTimeout(() => finish(code), EXIT_DRAIN_MS);
    });
    child.on("close", (code) => finish(code));
  });
}

/** Runs one command in its own process group, nothing can cancel it. For callers that need no `CommandRunner`. */
export const runCommand: Exec = (argv, options) => spawnCommand(argv, options);

export class CommandRunner {
  private readonly kills = new Set<() => void>();
  private cancelRequested = false;

  get cancelled(): boolean {
    return this.cancelRequested;
  }

  /** Kills every running command group. Until `reset()`, later `run` commands do not start and report as killed. */
  cancel(): void {
    this.cancelRequested = true;
    for (const kill of this.kills) kill();
  }

  reset(): void {
    this.cancelRequested = false;
  }

  run: Exec = (argv, options) => {
    if (this.cancelRequested) {
      return Promise.resolve({ exitCode: null, killed: true, timedOut: false, durationMs: 0, stdout: "", stdoutTruncated: false, output: "" });
    }
    return spawnCommand(argv, options, this.kills);
  };

  /**
   * Runs a command that `cancel()` neither prevents nor kills: cleanup that has to happen after a cancel
   * (`git rebase --abort`, bringing an index back in line), and short steps that must not be cut in half.
   */
  cleanup: Exec = runCommand;
}
