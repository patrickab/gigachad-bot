/**
 * Preload of every `bun test` run (the `bunfig.toml` of each folder with bun tests, and the root's): the run gets a folder
 * of its own as `TMPDIR`, so whatever a test creates in the temp dir goes with it.
 * - Bun runs no exit handler. The folder is removed after the tests (with `--isolate`: after each file), and a watcher
 *   outside the run's process group (`REAPER`) ends what the run started and left, then removes the folder again, also
 *   when the run was killed. A kill of the run's whole control group takes the watcher along
 * - A `--parallel --no-isolate` worker runs `afterAll` after each file, and loads the next file before any hook of it:
 *   there the folder stays for the watcher (`isSharedWorker`)
 * - The watcher knows the run's processes by `TEST_RUN_FOLDER`, so no process of a test may start without it
 *   (`withCurrentEnv`)
 * - It lives in a workspace member: a factory release holds those and the root's files, never `scripts/`
 */
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll } from "bun:test";

/** `chmod`: dependency checkouts have no write bits. */
const REMOVE = 'chmod -R u+rwX "$1"; rm -rf "$1"';

/**
 * Waits for the test process `$1` to end, ends what carries its run folder `$2` (also a run nested in it), removes the
 * folder. In a subshell whose parent ends at once: a `bun test --parallel` worker kills its descendants when it is done.
 * The processes go first: a late write would bring the folder back.
 */
const REAPER = `(tail --pid="$1" -f /dev/null
for signal in TERM KILL KILL KILL KILL; do
  leftovers=$(grep -lszF "TEST_RUN_FOLDER=$2" /proc/[0-9]*/environ)
  [ -n "$leftovers" ] || break
  for environ in $leftovers; do
    process=\${environ%/environ}
    kill -"$signal" "\${process#/proc/}"
  done
  sleep 2
done
set -- "$2"
${REMOVE}) &`;

/**
 * A temp dir this short keeps every unix socket of a test within its limit of 108 bytes, the closing NUL included. The
 * factory's deepest one: `<temp dir>/bt-XXXXXX/factory-scenario-XXXXXX/agent/factory/tool-server/server.sock`. It takes
 * the temp dir of a `factory/gates.sh` run, which so removes the folder too.
 */
const MAX_TEMP_DIR_BYTES = 35;

/** Makes the run's own folder, in `/tmp` when the temp dir's path is too long for the sockets below it. */
function makeRunFolder(): string {
  const tempDir = realpathSync(tmpdir());
  const isShortEnough = Buffer.byteLength(tempDir) <= MAX_TEMP_DIR_BYTES;
  return mkdtempSync(join(isShortEnough ? tempDir : "/tmp", "bt-"));
}

/** Whether this process is a `bun test --parallel` worker whose test files share it; only its command line tells. */
function isSharedWorker(): boolean {
  const args = readFileSync("/proc/self/cmdline", "utf8").split("\0");
  return args.includes("--test-worker") && !args.includes("--isolate");
}

type SpawnOptions = { cmd?: string[]; env?: Record<string, string | undefined> };

/** `Bun.spawn` or `Bun.spawnSync` with the current `process.env` as its default: Bun's own is the one the process started with. */
function withCurrentEnv<Spawn>(bunSpawn: Spawn): Spawn {
  const spawnWithEnv = (command: string[] | SpawnOptions, options?: SpawnOptions) => {
    const given = Array.isArray(command) ? { ...options, cmd: command } : command;
    return (bunSpawn as (options: SpawnOptions) => unknown)({ ...given, env: given.env ?? process.env });
  };
  return spawnWithEnv as Spawn;
}

export const runFolder = makeRunFolder();
spawn("sh", ["-c", REAPER, "sh", String(process.pid), runFolder], { detached: true, stdio: "ignore", cwd: "/", env: { PATH: process.env.PATH } }).unref();

process.env.TEST_RUN_FOLDER = runFolder;
process.env.TMPDIR = runFolder;
Bun.spawn = withCurrentEnv(Bun.spawn);
Bun.spawnSync = withCurrentEnv(Bun.spawnSync);

if (!isSharedWorker()) {
  afterAll(() => {
    spawnSync("sh", ["-c", REMOVE, "sh", runFolder]);
  });
}
