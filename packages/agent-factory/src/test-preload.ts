/**
 * Loaded before every test file (`bunfig.toml`): a `systemd-run` first on PATH that runs its command as it is, so no
 * test starts a real systemd scope while every runner it spawns still goes through the scope wrapping.
 * - An agent dir of its own (`PI_CODING_AGENT_DIR`) as the default of every file: a test, hook or leftover of a timed
 *   out one that restores the environment it started with never lists, nor stops, the real factory's tasks and waves;
 *   a memory-store root of its own (`MEMORY_STORE_ROOT`) likewise
 * - No machine file (`GIGACHAD_MACHINE_FILE` names one that does not exist): the developer's own never sizes a test. One
 *   that needs a size writes its own (`setMachine` of `task/core-test-kit.ts`)
 * - A default test timeout of 30 s (a test's own timeout wins): beside other test runs on a loaded machine, a test that
 *   takes 2 s alone passes 5 s, and a timed-out body runs on into the next test of its file
 * - A folder of the run's own as `TMPDIR`, removed with all that runners and pi hosts left running, also when the run
 *   was killed (`machine-settings/test-run-folder`)
 * - No genai-host (`GENAI_HOST_TOKEN_FILE` names a file that does not exist): a played rate limit never reads the
 *   developer's real quota
 * - No machine sampler (`FACTORY_MACHINE_SAMPLER`): every runner a test starts would start one beside it
 * - No automatic git maintenance (`GIT_CONFIG_COUNT`): each commit, merge and rebase would start a process for it
 * - Pi's library and a few others load at the first call of one of their functions (`pi/test-preload.ts`), here and in every bun process a
 *   test starts (`BUN_OPTIONS`). Those also share the user's cache of transpiled files: a test's own `HOME` starts empty
 * - The user's cache of the plugin files Pi compiled (`PI_COMPILE_CACHE`): with an empty one the first Pi of every test
 *   file compiles them all again
 * - A short wait for an engine service that may be starting (`FACTORY_ENGINE_WAIT_MS`): tests start theirs before they connect
 * - No factory role variables: a test starts as no factory role, so a run from an agent's session inherits none (its
 *   own tests set the ones they need)
 * - Git reads the plain history (no `GIT_REPLACE_REF_BASE`): a promotion runs the scenarios as a command of the factory,
 *   whose git also sees the original commits of a landed branch (`LANDED_HISTORY_ENV`), and a test checks what others see
 * - Every test runs as if inside a booked command (`FACTORY_SLOT_HELD` set, `FACTORY_TEST_JOBS` not), whether or not the
 *   run itself is one: the commands it starts book, measure and wait for nothing. A test that needs a real booking deletes
 *   `FACTORY_SLOT_HELD` in its environment. A runner a test starts inherits no booking: it books in the factory home of
 *   its test, so it waits only for what the same test holds
 */
import { chmodSync, mkdirSync, symlinkSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { setDefaultTimeout } from "bun:test";
import { runFolder } from "machine-settings/test-run-folder";
import "./pi/test-preload.ts";

// Names by which the factory hands a process its role (a pi-slot's pi: its assignment file).
const ROLE_ENV = [/^FACTORY_(ORCHESTRATOR|ARCHITECT|REVIEW|SCOUT|TASK)_/, /^FACTORY_CODER_EXTENSIONS$/, /^FACTORY_PI_SLOT_ASSIGNMENT$/];
for (const name of Object.keys(process.env)) {
  if (ROLE_ENV.some((role) => role.test(name))) delete process.env[name];
}

setDefaultTimeout(30_000);

/** Where the user's own Pi keeps its compiled plugin files, each named after its path and checked against its source. */
const PI_COMPILE_CACHE = "/tmp/jiti";

// Pi compiles the plugin's 230 files at its first start, about 5 s of CPU, and keeps them in `jiti` of the temp dir.
mkdirSync(PI_COMPILE_CACHE, { recursive: true });
symlinkSync(PI_COMPILE_CACHE, join(runFolder, "jiti"));

const bin = join(runFolder, "bin");
mkdirSync(bin);
const fakeSystemdRun = join(bin, "systemd-run");
writeFileSync(fakeSystemdRun, '#!/bin/sh\nwhile [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done\n[ "$#" -gt 0 ] && shift\nexec "$@"\n');
chmodSync(fakeSystemdRun, 0o755);

// `=` keeps it one argument: bun takes `--preload <path> test` for the package script `test` and starts itself for ever.
process.env.BUN_OPTIONS = `--preload=${join(import.meta.dirname, "pi", "test-preload.ts")}`;
process.env.BUN_RUNTIME_TRANSPILER_CACHE_PATH ??= join(homedir(), ".bun", "install", "cache", "@t@");
process.env.GENAI_HOST_TOKEN_FILE = join(runFolder, "genai-host.token");
process.env.FACTORY_MACHINE_SAMPLER = "off";
process.env.FACTORY_ENGINE_WAIT_MS = "300";
process.env.FACTORY_SLOT_HELD = "1";
delete process.env.FACTORY_TEST_JOBS;
delete process.env.GIT_REPLACE_REF_BASE;
Object.assign(process.env, { GIT_CONFIG_COUNT: "1", GIT_CONFIG_KEY_0: "maintenance.auto", GIT_CONFIG_VALUE_0: "false" });
process.env.PATH = `${bin}:${process.env.PATH ?? ""}`;
process.env.PI_CODING_AGENT_DIR = join(runFolder, "agent");
process.env.MEMORY_STORE_ROOT = join(runFolder, "memory_store");
process.env.GIGACHAD_MACHINE_FILE = join(runFolder, "machine.yaml");
