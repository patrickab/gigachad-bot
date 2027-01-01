/**
 * Preload of `bun test`: the run gets its own `TMPDIR`, short enough for unix sockets, which is removed with the processes
 * the tests left. A process a test starts must get `process.env` passed on, or it is not found and ended.
 */
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll } from "bun:test";

// chmod: dependency checkouts have no write bits.
const REMOVE = 'chmod -R u+rwX "$1"; rm -rf "$1"';

// A subshell whose parent ends at once: a `bun test --parallel` worker kills its descendants when it is done.
// The processes go before the folder: a late write would bring it back.
const REAPER = `(tail --pid="$1" -f /dev/null
for signal in TERM KILL KILL KILL KILL; do
  leftovers=$(grep -lszF "FACTORY_TEST_RUN_FOLDER=$2" /proc/[0-9]*/environ)
  [ -n "$leftovers" ] || break
  for environ in $leftovers; do
    process=\${environ%/environ}
    kill -"$signal" "\${process#/proc/}"
  done
  sleep 2
done
set -- "$2"
${REMOVE}) &`;

// Keeps the deepest socket path of a test within the 108 bytes of a unix socket address.
const MAX_TEMP_DIR_BYTES = 35;

function makeRunFolder(): string {
  const tempDir = realpathSync(tmpdir());
  const isShortEnough = Buffer.byteLength(tempDir) <= MAX_TEMP_DIR_BYTES;
  return mkdtempSync(join(isShortEnough ? tempDir : "/tmp", "bt-"));
}

// A `--parallel --no-isolate` worker runs `afterAll` after each file and loads the next one before any hook of it,
// so there the folder has to stay for the reaper.
function isSharedWorker(): boolean {
  const args = readFileSync("/proc/self/cmdline", "utf8").split("\0");
  return args.includes("--test-worker") && !args.includes("--isolate");
}

type SpawnOptions = { cmd?: string[]; env?: Record<string, string | undefined> };

// Bun's default environment is the one the process started with, without FACTORY_TEST_RUN_FOLDER.
function withCurrentEnv<Spawn>(bunSpawn: Spawn): Spawn {
  const spawnWithEnv = (command: string[] | SpawnOptions, options?: SpawnOptions) => {
    const given = Array.isArray(command) ? { ...options, cmd: command } : command;
    return (bunSpawn as (options: SpawnOptions) => unknown)({ ...given, env: given.env ?? process.env });
  };
  return spawnWithEnv as Spawn;
}

export const runFolder = makeRunFolder();
spawn("sh", ["-c", REAPER, "sh", String(process.pid), runFolder], { detached: true, stdio: "ignore", cwd: "/", env: { PATH: process.env.PATH } }).unref();

// By the prefix a runner of the agent factory inherits it (`harness-bridge/handed-on-environment`).
process.env.FACTORY_TEST_RUN_FOLDER = runFolder;
process.env.TMPDIR = runFolder;
Bun.spawn = withCurrentEnv(Bun.spawn);
Bun.spawnSync = withCurrentEnv(Bun.spawnSync);

if (!isSharedWorker()) {
  afterAll(() => {
    spawnSync("sh", ["-c", REMOVE, "sh", runFolder]);
  });
}
