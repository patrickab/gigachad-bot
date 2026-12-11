/**
 * Factory routes: the agent-factory package's `factory` CLI, run once per request. pi-host adds no factory logic of its own.
 *
 * - Consumes (contract factory-cli-call): `factory <action> - --json` with the params on stdin, `factory actions --json`
 *   for the catalogue. The command is resolved anew for every request (env `AGENT_FACTORY_CLI`, else `factory` on
 *   PATH), so a deploy's switch of the release reaches the next request without a restart
 * - Provides (contract pi-host-factory-routes): `handleFactory`, the rows `POST /factory/call` and `GET /factory/actions`
 *   of the pi-host HTTP contract
 * - `POST /factory/call {action, params, origin?}`: the calling Pi session is never a param; the factory reads it from
 *   the CLI's `PI_SESSION_ID` only, so a string `origin` runs that one CLI process with `PI_SESSION_ID=<origin>`
 * - Keeps no factory state between requests and imports no factory module
 * - A refusal is read from the stdout document `{"error": {code, message, detail?}}`, else from the stderr line
 *   `factory: <code>: <message>` (CLIs that print it only there lose `detail`); a code is never invented
 *
 * A runner an action starts inherits pi-host's environment, as a task started from a terminal inherits the shell's
 * (user decision: a factory task has everything Pi has).
 */
import { isRecord } from "./json.ts";

/** Where the factory comes from. It is a package of its own, not part of this repo. */
export const FACTORY_PLUGIN_SOURCE = "https://github.com/patrickab/agent-factory";

/** The backend's own timeout for a factory call (`FACTORY_CALL_TIMEOUT_SECONDS`): `tasks.wait` may block that long. */
const FACTORY_CALL_TIMEOUT_MS = 900_000;

/** HTTP status of each `FactoryError` code; any other code is a 500. */
const STATUS_OF_CODE: Record<string, number> = { invalid: 400, not_found: 404, busy: 409, refused: 409, failed: 500 };

/** The method each factory route takes. */
const ROUTE_METHODS: Record<string, string> = { "/factory/call": "POST", "/factory/actions": "GET" };

/** The refusal line the CLI writes to stderr. */
const STDERR_REFUSAL_LINE = /^factory: ([a-z_]+): (.*)$/;

/** A factory refusal as the CLI reported it. */
type Refusal = { code: string; message: string; detail?: Record<string, unknown> };

/** The factory's answer: whatever JSON its CLI printed, passed through untouched. */
type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

/** What one CLI run gave: its exit (a signal leaves `exitCode` null), stdout and stderr. */
type CliRun = { exitCode: number | null; signal: NodeJS.Signals | number | null; stdout: string; stderr: string };

/** JSON error response `{error, message, detail?}`. */
function fail(status: number, error: string, message: string, detail?: Record<string, unknown>): Response {
  return Response.json(detail === undefined ? { error, message } : { error, message, detail }, { status });
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Thrown when no factory command could be started (not found, not executable). */
class FactoryMissing extends Error {}

/**
 * Run the factory command with `args`, `stdin` written to it and `origin` as its `PI_SESSION_ID` when given. Throws
 * `FactoryMissing` when it cannot be started; a timeout kills it.
 */
async function runCli(args: string[], stdin?: string, origin?: string): Promise<CliRun> {
  const cli = process.env.AGENT_FACTORY_CLI || "factory";
  let child;
  try {
    child = Bun.spawn([cli, ...args], {
      stdin: stdin === undefined ? "ignore" : new TextEncoder().encode(stdin),
      env: origin === undefined ? process.env : { ...process.env, PI_SESSION_ID: origin },
      stdout: "pipe",
      stderr: "pipe",
    });
  } catch (error) {
    throw new FactoryMissing(`${cli}: ${errorMessage(error)}`);
  }
  // A timer, not spawn's `timeout`: a wrapper script without `exec` leaves a grandchild holding stdout open after the
  // kill, and reading stdout would wait for it.
  let timer: ReturnType<typeof setTimeout> | undefined;
  let stderrSoFar = "";
  const stderrDone = (async () => {
    const decoder = new TextDecoder();
    for await (const chunk of child.stderr) stderrSoFar += decoder.decode(chunk, { stream: true });
    return stderrSoFar;
  })();
  const timedOut = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      child.kill("SIGKILL");
      const lastStderrLine = stderrSoFar.trim().split("\n").at(-1);
      reject(
        new Error(
          `\`${cli} ${args[0]}\` timed out after ${FACTORY_CALL_TIMEOUT_MS / 1000} s and was killed by SIGKILL${lastStderrLine ? `: ${lastStderrLine}` : ""}`,
        ),
      );
    }, FACTORY_CALL_TIMEOUT_MS);
  });
  try {
    const [stdout, stderr] = await Promise.race([
      Promise.all([new Response(child.stdout).text(), stderrDone, child.exited]),
      timedOut,
    ]);
    return { exitCode: child.exitCode, signal: child.signalCode, stdout, stderr };
  } finally {
    clearTimeout(timer);
  }
}

/** The one JSON document of a successful run; empty stdout or `undefined` (an action answering nothing) is null. */
function parseAnswer(stdout: string): JsonValue {
  const text = stdout.trim();
  if (text === "" || text === "undefined") return null;
  return JSON.parse(text) as JsonValue;
}

/** The refusal in stdout's `{"error": {code, message, detail?}}` document, else in the stderr line; undefined if none. */
function parseRefusal({ stdout, stderr }: CliRun): Refusal | undefined {
  let document: unknown;
  try {
    document = JSON.parse(stdout);
  } catch {
    document = undefined;
  }
  const error = isRecord(document) ? document.error : undefined;
  if (isRecord(error) && typeof error.code === "string" && typeof error.message === "string") {
    return { code: error.code, message: error.message, ...(isRecord(error.detail) ? { detail: error.detail } : {}) };
  }
  const refusalLine = stderr
    .split("\n")
    .map((line) => STDERR_REFUSAL_LINE.exec(line))
    .findLast((match) => match !== null);
  return refusalLine ? { code: refusalLine[1], message: refusalLine[2] } : undefined;
}

/** 500 `failed` for a run that gave no factory answer, naming its exit and stderr's last line. */
function noAnswer(run: CliRun, cause: string): Response {
  const exit = run.exitCode === null ? `was killed by ${run.signal}` : `exited with ${run.exitCode}`;
  const lastStderrLine = run.stderr.trim().split("\n").at(-1);
  return fail(500, "failed", `The factory command ${exit} ${cause}${lastStderrLine ? `: ${lastStderrLine}` : ""}`);
}

/**
 * Run the factory command and answer `{[key]: <its answer>}`, its refusal with its code's status, or the failure:
 * 503 `factory_plugin_missing` when it cannot be started, 500 `failed` when it gave no factory answer.
 */
async function answerFromCli(key: string, args: string[], stdin?: string, origin?: string): Promise<Response> {
  let run: CliRun;
  try {
    run = await runCli(args, stdin, origin);
  } catch (error) {
    if (error instanceof FactoryMissing) {
      return fail(503, "factory_plugin_missing", `The factory is not installed (${error.message}). Install it from ${FACTORY_PLUGIN_SOURCE}`);
    }
    return fail(500, "failed", errorMessage(error));
  }
  if (run.exitCode === null) return noAnswer(run, "before it answered");
  if (run.exitCode !== 0) {
    const refusal = parseRefusal(run);
    if (refusal === undefined) return noAnswer(run, "without a factory answer");
    return fail(STATUS_OF_CODE[refusal.code] ?? 500, refusal.code, refusal.message, refusal.detail);
  }
  try {
    return Response.json({ [key]: parseAnswer(run.stdout) });
  } catch {
    return noAnswer(run, "and printed no JSON answer");
  }
}

/** `POST /factory/call {action, params, origin?}`: 200 `{result}`, the factory's refusal, or a failure. */
async function handleCall(request: Request): Promise<Response> {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return fail(400, "invalid", "The body is not JSON.");
  }
  if (!isRecord(body) || typeof body.action !== "string") return fail(400, "invalid", "The body needs an action name.");
  const { origin } = body;
  const isOriginValid = origin === undefined || (typeof origin === "string" && origin !== "");
  if (!isOriginValid) return fail(400, "invalid", "The origin must be a non-empty session id.");
  const params = JSON.stringify(body.params ?? {});
  return answerFromCli("result", [body.action, "-", "--json"], params, origin);
}

/** Route a factory request, undefined when the route is not a factory one. */
export async function handleFactory(request: Request, url: URL): Promise<Response | undefined> {
  const method = ROUTE_METHODS[url.pathname];
  if (method === undefined) return undefined;
  if (request.method !== method) return Response.json({ error: "method_not_allowed" }, { status: 405 });
  if (url.pathname === "/factory/actions") return answerFromCli("actions", ["actions", "--json"]);
  return handleCall(request);
}
