/**
 * Factory routes: the agent-factory package's core, called through HTTP. pi-host adds no factory logic of its own.
 *
 * - Consumes: the package's `factory` CLI (on PATH, or env `AGENT_FACTORY_CLI`), asked for the core's path with
 *   `factory --core-path` until that `core.ts` (the package's only client module, plain JSON in and out) imports, so a
 *   pi-host started without the package finds it once installed
 * - Imports the core once per process, never anew: Bun caches every module the core imports, so a re-import would run a
 *   new core on old modules. Once any file of the package changes, both routes answer 503 `factory_restart_required`
 *   for the rest of the process (contract pi-host-factory-reload)
 * - Provides: `handleFactory`, the rows `POST /factory/call`, `GET /factory/actions` and `POST /factory/restart` of the
 *   pi-host HTTP contract
 * - Restart (contract pi-host-factory-restart): once requested, new factory requests answer 503
 *   `factory_restart_required`; the restart the server hands in runs once no `POST /factory/call` is in flight, on a
 *   later tick so the last answer goes out first. This module never imports the supervisor
 *
 * A runner an action starts inherits pi-host's environment, as a task started from a terminal inherits the shell's
 * (user decision: a factory task has everything Pi has).
 */
import { readdir, stat } from "node:fs/promises";
import { dirname, isAbsolute, join, relative } from "node:path";

/** Where the factory comes from. It is a package of its own, not part of this repo. */
export const FACTORY_PLUGIN_SOURCE = "https://github.com/patrickab/agent-factory";

/** A `factory --core-path` that hangs must not hold a request forever. */
const CORE_PATH_TIMEOUT_MS = 10_000;

/** HTTP status of each `FactoryError` code. */
const STATUS_OF_CODE: Record<string, number> = { invalid: 400, not_found: 404, busy: 409, refused: 409, failed: 500 };

/** The method each factory route takes. */
const ROUTE_METHODS: Record<string, string> = { "/factory/call": "POST", "/factory/actions": "GET", "/factory/restart": "POST" };

/** The part of `core.ts` pi-host uses. `env` is the environment of a runner the action starts. */
type FactoryCore = {
  ACTIONS: Record<string, unknown>;
  callAction: (name: string, params: unknown, options?: { env?: Record<string, string> }) => Promise<unknown>;
  FactoryError: new (...args: never[]) => Error & { code: string; detail?: Record<string, unknown> };
};

/** JSON error response `{error, message, detail?}`. */
function fail(status: number, error: string, message: string, detail?: Record<string, unknown>): Response {
  return Response.json(detail === undefined ? { error, message } : { error, message, detail }, { status });
}

/** The core's path the CLI named, kept per CLI command: the CLI runs once, not per request. */
let cachedCorePath: { cli: string; path: string } | undefined;

/** The core's path from `<cli> --core-path`; throws with the reason when the CLI is missing, fails or names none. */
async function factoryCorePath(cli: string): Promise<string> {
  if (cachedCorePath?.cli === cli) return cachedCorePath.path;
  const child = Bun.spawn([cli, "--core-path"], { stdin: "ignore", stdout: "pipe", stderr: "pipe" });
  // A timer, not spawn's `timeout`: a wrapper script without `exec` leaves a grandchild holding stdout open after the
  // kill, and reading stdout would wait for it.
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timedOut = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      child.kill();
      reject(new Error(`\`${cli} --core-path\` timed out after ${CORE_PATH_TIMEOUT_MS / 1000} s`));
    }, CORE_PATH_TIMEOUT_MS);
  });
  let stdout: string, stderr: string, exitCode: number;
  try {
    [stdout, stderr, exitCode] = await Promise.race([
      Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]),
      timedOut,
    ]);
  } finally {
    clearTimeout(timer);
  }
  if (exitCode !== 0) throw new Error(`\`${cli} --core-path\` exited with ${exitCode}${stderr.trim() ? `: ${stderr.trim()}` : ""}`);
  const path = stdout.trim();
  if (!isAbsolute(path)) throw new Error(`\`${cli} --core-path\` printed no absolute path: ${JSON.stringify(path.slice(0, 200))}`);
  cachedCorePath = { cli, path };
  return path;
}

/** The core pi-host imported, its package root and the package's fingerprint taken right before the import. */
type LoadedCore = { core: FactoryCore; packageRoot: string; baseline: string };

/** The one import of this process, kept once it succeeded; a failed one is dropped so the next request tries again. */
let coreLoad: Promise<LoadedCore> | undefined;

/** Set once the package changed since the import: sticks for the rest of the process. */
let isRestartRequired = false;

/** Set by `POST /factory/restart`: sticks for the rest of the process. */
let isRestartRequested = false;
let isRestartScheduled = false;
let callsInFlight = 0;

/** Run `restart` once, as soon as a restart is requested and no call is in flight. */
function restartWhenDrained(restart: () => void): void {
  if (!isRestartRequested || callsInFlight > 0 || isRestartScheduled) return;
  isRestartScheduled = true;
  setTimeout(restart, 0);
}

/** `POST /factory/restart`: 202 `{pendingCalls}`; idempotent while a restart is pending. */
function handleRestart(restart: () => void): Response {
  isRestartRequested = true;
  const answer = Response.json({ pendingCalls: callsInFlight }, { status: 202 });
  restartWhenDrained(restart);
  return answer;
}

function restartRequiredAnswer(reason: string): Response {
  return fail(
    503,
    "factory_restart_required",
    `${reason} Restart pi-host to load it: gigachad-bot-pi-host.service in production, run-pi-host.sh in development.`,
  );
}

function isMissingFile(error: unknown): boolean {
  return (error as NodeJS.ErrnoException | undefined)?.code === "ENOENT";
}

/** The nearest ancestor directory of `corePath` holding a `package.json`. */
async function findPackageRoot(corePath: string): Promise<string> {
  for (let directory = dirname(corePath); ; directory = dirname(directory)) {
    if (await Bun.file(join(directory, "package.json")).exists()) return directory;
    if (dirname(directory) === directory) throw new Error("no package.json in any directory above it");
  }
}

/**
 * One line `<relative path> <mtime> <size>` per file under `packageRoot`, sorted, skipping `node_modules` and
 * dot-directories (`.git`, `.runs`). A file gone mid-walk, or the whole root, is left out: it differs all the same.
 */
async function packageFingerprint(packageRoot: string): Promise<string> {
  const lines: string[] = [];
  async function walk(directory: string): Promise<void> {
    let entries;
    try {
      entries = await readdir(directory, { withFileTypes: true });
    } catch (error) {
      if (isMissingFile(error)) return;
      throw error;
    }
    for (const entry of entries) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) {
        const isSkipped = entry.name === "node_modules" || entry.name.startsWith(".");
        if (!isSkipped) await walk(path);
        continue;
      }
      try {
        const { mtimeMs, size } = await stat(path);
        lines.push(`${relative(packageRoot, path)} ${mtimeMs} ${size}`);
      } catch (error) {
        if (!isMissingFile(error)) throw error;
      }
    }
  }
  await walk(packageRoot);
  return lines.sort().join("\n");
}

/** Ask the CLI for the core's path and import it, the package fingerprinted right before. */
async function importCore(cli: string): Promise<LoadedCore> {
  const path = await factoryCorePath(cli);
  try {
    const packageRoot = await findPackageRoot(path);
    const baseline = await packageFingerprint(packageRoot);
    const core = (await import(path)) as FactoryCore;
    return { core, packageRoot, baseline };
  } catch (error) {
    cachedCorePath = undefined;
    throw new Error(`${path}: ${error instanceof Error ? error.message : String(error)}`);
  }
}

/** True once any package file differs from the baseline, checked again on every call while not yet so. */
async function hasPackageChanged({ packageRoot, baseline }: LoadedCore): Promise<boolean> {
  if (!isRestartRequired) isRestartRequired = (await packageFingerprint(packageRoot)) !== baseline;
  return isRestartRequired;
}

/**
 * The package's core, imported once per process, or a 503 answer:
 * - `factory_plugin_missing` naming its source while the CLI or the path fails; the CLI is asked again after a path
 *   that did not import
 * - `factory_restart_required` once a package file changed since the import, including during it
 */
async function loadCore(): Promise<FactoryCore | Response> {
  const cli = process.env.AGENT_FACTORY_CLI || "factory";
  let loaded: LoadedCore;
  try {
    coreLoad ??= importCore(cli);
    loaded = await coreLoad;
  } catch (error) {
    coreLoad = undefined;
    const reason = error instanceof Error ? error.message : String(error);
    return fail(503, "factory_plugin_missing", `The factory is not installed (${reason}). Install it from ${FACTORY_PLUGIN_SOURCE}`);
  }
  if (await hasPackageChanged(loaded)) {
    return restartRequiredAnswer(`The factory package changed since pi-host loaded it (${loaded.packageRoot}).`);
  }
  return loaded.core;
}

/**
 * `POST /factory/call {action, params}`: 200 `{result}`; a `FactoryError` answers `{error: code, message, detail?}`
 * with 400 invalid, 404 not_found, 409 busy|refused, 500 failed.
 */
async function handleCall(request: Request, core: FactoryCore): Promise<Response> {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return fail(400, "invalid", "The body is not JSON.");
  }
  if (typeof body !== "object" || body === null || typeof (body as { action?: unknown }).action !== "string") {
    return fail(400, "invalid", "The body needs an action name.");
  }
  const { action, params } = body as { action: string; params?: unknown };
  try {
    return Response.json({ result: (await core.callAction(action, params)) ?? null });
  } catch (error) {
    if (error instanceof core.FactoryError) return fail(STATUS_OF_CODE[error.code] ?? 500, error.code, error.message, error.detail);
    return fail(500, "failed", error instanceof Error ? error.message : String(error));
  }
}

/**
 * Route a factory request, undefined when the route is not a factory one. `restart` restarts pi-host; without it
 * `/factory/restart` is no factory route.
 */
export async function handleFactory(request: Request, url: URL, restart?: () => void): Promise<Response | undefined> {
  const method = ROUTE_METHODS[url.pathname];
  if (method === undefined) return undefined;
  if (url.pathname === "/factory/restart" && restart === undefined) return undefined;
  if (request.method !== method) return Response.json({ error: "method_not_allowed" }, { status: 405 });
  if (url.pathname === "/factory/restart" && restart !== undefined) return handleRestart(restart);
  if (isRestartRequested) return restartRequiredAnswer("A pi-host restart to load an updated factory is pending.");
  if (url.pathname === "/factory/actions") {
    const core = await loadCore();
    return core instanceof Response ? core : Response.json({ actions: core.ACTIONS });
  }
  callsInFlight += 1;
  try {
    const core = await loadCore();
    return core instanceof Response ? core : await handleCall(request, core);
  } finally {
    callsInFlight -= 1;
    if (restart !== undefined) restartWhenDrained(restart);
  }
}
