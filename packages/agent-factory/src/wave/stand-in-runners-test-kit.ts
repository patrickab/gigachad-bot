/**
 * Stand-ins of the detached wave and task runners, for tests of what a start records or which release it runs from, not
 * of what the runner does: a shell loop instead of a process that loads the whole factory. A `systemd-run` first on PATH
 * runs the loop for the runner entries and every other command as it is, so the factory's real code still starts, locks,
 * finds and stops them, with the arguments a real runner has.
 * - Why `systemd-run` and not `bun`: a process has no command line for a moment while it execs, and `lockRunner` then
 *   takes it for ended. `spawnDetached` waits that exec out for `systemd-run` alone (`scopeFails`); it uses a scope only
 *   with `XDG_RUNTIME_DIR` set, which the kit does when it is not
 * - The wave runner takes the poke marker, as its first look at the wave does, and starts nothing: a test starts the
 *   wave's tasks itself (`startWaveTasks`)
 * - The task runner writes the session's task entry (from the start's payload) and `running`, as a coder's start does
 * - Each lives until it is stopped or the test's home is gone
 * - A runner keeps the PATH it was started with, so a later call changes only what is started after it
 *
 * Use it when a test needs a runner only to be there; `workspace/runner-test-kit.ts` when it needs the runner's work done.
 */
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { factoryHome, wavesDir } from "../base/settings.ts";

type StandInRunner = "wave" | "task";

/** The shell pattern of each runner's entry. */
const RUNNER_ENTRIES: Record<StandInRunner, string> = { wave: "*/src/wave/wave-runner.ts", task: "*/src/task/runner.ts" };

const waveRunnerCase = () => `  ${RUNNER_ENTRIES.wave})
    rm -f "${wavesDir()}/$2.poke" ;;`;

// The runner's arguments: entry, task id, session dir, session id, inbox, role, message.
const TASK_RUNNER_CASE = `  ${RUNNER_ENTRIES.task})
    session="$3/2026-01-01T00-00-00-000Z_$4.jsonl"
    now=$(date -u +%Y-%m-%dT%H:%M:%S.000Z)
    [ -e "$session" ] || printf '{"type":"session","version":3,"id":"%s","cwd":"%s"}\\n' "$4" "$PWD" >> "$session"
    payload=\${7#"/factory start {"}
    [ "$payload" = "$7" ] || printf '{"type":"custom","customType":"factory-task","timestamp":"%s","data":{"mainBranch":"main",%s}\\n' "$now" "$payload" >> "$session"
    printf '{"type":"custom","customType":"factory-state","timestamp":"%s","data":{"state":"running","round":1,"reason":"start"}}\\n' "$now" >> "$session" ;;`;

/** From now on the `runners` this process starts are stand-ins, the others the real ones (`[]`: all real). */
export function installStandInRunners(runners: StandInRunner[] = ["wave", "task"]): void {
  mkdirSync(factoryHome(), { recursive: true });
  const bin = mkdtempSync(join(factoryHome(), "stand-ins-"));
  const entries = runners.map((runner) => RUNNER_ENTRIES[runner]);
  const standIn = join(bin, "stand-in-runner");
  // Called as `systemd-run <options> -- bun <entry> <arguments>`; the stand-in gets the entry and its arguments.
  const systemdRun = `#!/bin/sh
while [ "$1" != "--" ]; do shift; done
shift
case "$2" in
${entries.map((entry) => `  ${entry}) shift; exec "${standIn}" "$@" ;;`).join("\n")}
esac
exec "$@"
`;
  const standInRunner = `#!/bin/sh
case "$1" in
${waveRunnerCase()}
${TASK_RUNNER_CASE}
esac
while [ -e "${bin}" ]; do sleep 1; done
`;
  writeFileSync(join(bin, "systemd-run"), systemdRun, { mode: 0o755 });
  writeFileSync(standIn, standInRunner, { mode: 0o755 });
  process.env.XDG_RUNTIME_DIR ??= bin;
  process.env.PATH = `${bin}:${process.env.PATH}`;
}

