/**
 * Loaded before every test file (`bunfig.toml`): a `systemd-run` first on PATH that runs its command as it is, so no
 * test starts a real systemd scope while every runner it spawns still goes through the scope wrapping.
 * - An agent dir of its own (`PI_CODING_AGENT_DIR`) as the default of every file: a test, hook or leftover of a timed
 *   out one that restores the environment it started with never lists, nor stops, the real factory's tasks and waves;
 *   a memory-store root of its own (`MEMORY_STORE_ROOT`) likewise
 * - A default test timeout of 30 s (a test's own timeout wins): beside other test runs on a loaded machine, a test that
 *   takes 2 s alone passes 5 s, and a timed-out body runs on into the next test of its file
 * - A watcher outside the run's process group (`REAPER`) ends what the run started and left, also when the run was killed
 *   before its cleanup: runners and pi hosts are detached and would go on for good. It knows them by `FACTORY_TEST_RUN`
 * - No factory role variables: a test starts as no factory role, so a run from an agent's session inherits none (its
 *   own tests set the ones they need)
 */
import { spawn } from "node:child_process";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setDefaultTimeout } from "bun:test";

// Names by which the factory hands a process its role (a pi-slot's pi: its assignment file).
const ROLE_ENV = [/^FACTORY_(ORCHESTRATOR|ARCHITECT|REVIEW|SCOUT|TASK)_/, /^FACTORY_CODER_EXTENSIONS$/, /^FACTORY_PI_SLOT_ASSIGNMENT$/];
for (const name of Object.keys(process.env)) {
  if (ROLE_ENV.some((role) => role.test(name))) delete process.env[name];
}

setDefaultTimeout(30_000);

const bin = mkdtempSync(join(tmpdir(), "factory-test-bin-"));
const fake = join(bin, "systemd-run");
writeFileSync(fake, '#!/bin/sh\nwhile [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done\n[ "$#" -gt 0 ] && shift\nexec "$@"\n');
chmodSync(fake, 0o755);
process.env.PATH = `${bin}:${process.env.PATH ?? ""}`;
process.env.PI_CODING_AGENT_DIR = join(bin, "agent");
process.env.MEMORY_STORE_ROOT = join(bin, "memory_store");

const REAPER = `while kill -0 "$1" 2>/dev/null; do sleep 2; done
for signal in TERM KILL; do
  for process in /proc/[0-9]*; do
    if grep -qszxF "FACTORY_TEST_RUN=$2" "$process/environ"; then kill -"$signal" "\${process#/proc/}"; fi
  done
  sleep 2
done 2>/dev/null`;
process.env.FACTORY_TEST_RUN = bin;
spawn("sh", ["-c", REAPER, "sh", String(process.pid), bin], { detached: true, stdio: "ignore", cwd: "/", env: { PATH: process.env.PATH } }).unref();
process.on("exit", () => rmSync(bin, { recursive: true, force: true }));
