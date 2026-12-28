/**
 * The client of the machine-wide tool server (`tool-server-runner.ts`): two MCP servers under the name `factory`, on
 * harness-bridge's tool server kit: the agents' one serves the agent tool table (`actions/agent-tools.ts`) to every engine
 * thread the factory launches, the supervisor's one serves the supervisor's table to bound supervisor threads; a grant
 * of role `supervisor` is issued by the latter, every other one by the former.
 * - `toolServerFor` starts the process when none listens (`startRunner` hands it the pid lock) and answers a `ToolServer` for one `runRole` call; the kit's `issue` is synchronous, so the grant is obtained
 *   from the process before
 * - Every other operation (bind, revoke, wake) reaches the process over its control socket: one connection per
 *   request, one JSON line each way; the grant steps of the CLI (`grants.*`) are such requests too
 * - The process also holds the machine's pool messages (`message-host.ts`); `message-client.ts` reaches them with the
 *   operation `messages`
 * - A server that ended before it answered is a `ToolServerGoneError`; only the caller knows whether to repeat
 * - State under `<factoryHome>/tool-server/`; each server's loopback port is kept (`port`, `supervisor-port`), picked
 *   free on the first start and reused by every restart, so a thread's MCP url stays valid; bound tokens survive
 *   restarts (`state.json`, `supervisor-state.json`); an issued, unbound grant lives in the process only
 * - The process is of the current release (`currentFactoryRoot`), whichever release starts it. A client of the current
 *   release that finds one of another release has it retire (`retire`, see the runner) and starts its successor; one
 *   from before `retire` is ended with SIGTERM. A client of any other release uses the process as it is
 * - Thread records `<factoryHome>/threads/<engine session id>.json`: written by the launcher before each run, read by
 *   `agent-call.ts` and the shell of a reading thread (`pi/thread-shell.ts`), dropped by `revokeThread`
 * - Supervisor bindings `<factoryHome>/supervisors/<session id>.json`: written by the process when it binds a
 *   supervisor grant, dropped with the session's tokens on `revoke` or with its last supervisor token on `revokeGrant`;
 *   a session never has both a record and a binding.
 *   A supervisor's session is gigachad's id of its thread; the engine's id, where it differs, is the binding's
 *   `engineSession`, used for engine calls only
 * - Delivery records `<factoryHome>/engine-sessions/<session id>.json`: an engine session whose own Pi process delivers
 *   its notices, written by that process while the session has open factory work. Once the process is gone the tool
 *   server delivers instead (`actions/thread-supervisors.ts`), so writing one starts the server. The tool server writes
 *   one that names no process for a session without record and binding that has a pool message waiting
 */
import { once } from "node:events";
import { readFile, rm } from "node:fs/promises";
import { createConnection } from "node:net";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type { AgentContract } from "agent-definitions/contracts";
import type { McpServer, SessionId } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import type { FindingCategories } from "memory-store/report-finding";
import { lockFile, lockHeld, lockHolderPid, procStart, startRunner } from "../base/lock.ts";
import { currentFactoryRoot, ownFactoryRoot } from "../base/release-roots.ts";
import { factoryHome } from "../base/home.ts";
import { errorText, FactoryError, writeAtomic, type FactoryErrorCode } from "../base/util.ts";
import { threadRecordIn } from "../base/thread-record.ts";
import type { AgentSession } from "./agent-contexts.ts";
import type { MessageRequest } from "./message-host.ts";

export const TOOL_SERVER_NAME = "factory";

const START_TIMEOUT_MS = 30_000;
/** How long a retiring process waits for its issued grants to be bound or revoked. */
export const GRANT_BIND_TIMEOUT_MS = 60_000;
const RETIRE_TIMEOUT_MS = GRANT_BIND_TIMEOUT_MS + START_TIMEOUT_MS;
/** Between two tries of one process to have the tool server run for its delivery record. */
const DELIVERY_START_INTERVAL_MS = 5 * 60_000;
const POLL_MS = 20;
const LOG_TAIL_LINES = 20;
/** The process's entry below its factory root. */
const RUNNER_ENTRY = "src/agents/tool-server-runner.ts";

export type Grant = { role: string; tools: readonly string[] };

export type ControlRequest =
  | ({ op: "issue" } & Grant)
  | { op: "bind"; grant: string; session: string; engineSession?: string }
  | { op: "revokeGrant"; grant: string }
  | { op: "revoke"; session: string }
  | { op: "wake"; session: string; line: string }
  | { op: "messages"; request: MessageRequest }
  | { op: "retire" };

/** `grant` and `mcpServer` answer `issue` only, `result` `messages` only; a refusal's `code` is `failed` unless given. */
export type ControlAnswer = { ok: true; url: string; grant?: string; mcpServer?: McpServer; result?: unknown } | { ok: false; error: string; code?: FactoryErrorCode };

/**
 * A thread bound as the factory's supervisor, keyed by gigachad's id of it (`session`); `engineSession`: the engine's
 * id of the thread where it differs (a moved thread), absent means `session`; `seen`: per brainstorm log, the last seq
 * its digest told it.
 */
export type SupervisorBinding = { session: string; engineSession?: string; workspace: string; boundAt: number; seen?: Record<string, number> };

/**
 * The process delivering the session's notices while it runs, a Pi or a landing runner: pid and start time
 * (`procStart`); `NO_PROCESS` when none does.
 */
export type DeliveryRecord = { session: string; pid: number; start: string };

/** Names no process that ever runs, unlike the tool server's own pid: a successor would wait for that one to end. */
const NO_PROCESS = { pid: 0, start: "" };

/**
 * The assignment file shape (`base/agent-values.ts`) plus the thread's workspace as given (a symlink is not resolved).
 * `factoryRoot`: the factory root of the release that launched the run; its tool calls run from there.
 * Absent on a thread of an older release:
 * - `findingCategories`: what the agent may report a finding as
 * - `session`: the factory session the thread belongs to, where its opened turn is found (`hand-over.ts`)
 * - `contracts`: the hand-over contracts the thread was started with, as they were then
 */
export type ThreadRecord = {
  role: string;
  systemPrompt: string;
  values: Record<string, string>;
  startedAt: number;
  workspace: string;
  factoryRoot?: string;
  findingCategories?: FindingCategories;
  session?: AgentSession;
  contracts?: AgentContract<unknown>[];
};

/** The message store in the folder of its holder. */
export const MESSAGE_STORE_FILE = "messages.sqlite";

/** The tool server's files: control socket, kit state, kept port, message store, pid lock and log. */
export function toolServerPaths() {
  const dir = join(factoryHome(), "tool-server");
  return {
    dir,
    socket: join(dir, "server.sock"),
    state: join(dir, "state.json"),
    port: join(dir, "port"),
    supervisorState: join(dir, "supervisor-state.json"),
    supervisorPort: join(dir, "supervisor-port"),
    messages: join(dir, MESSAGE_STORE_FILE),
    lock: join(dir, "server.lock"),
    log: join(dir, "server.log"),
  };
}

export function threadRecordPath(session: string): string {
  return threadRecordIn(factoryHome(), session);
}

export function supervisorBindingsDir(): string {
  return join(factoryHome(), "supervisors");
}

export function supervisorBindingPath(session: string): string {
  return join(supervisorBindingsDir(), `${session}.json`);
}

export function deliveryRecordsDir(): string {
  return join(factoryHome(), "engine-sessions");
}

export function deliveryRecordPath(session: string): string {
  return join(deliveryRecordsDir(), `${session}.json`);
}

/** The JSON file at `path`; null when it is missing. */
async function readJsonFile<Value>(path: string): Promise<Value | null> {
  const text = await readFile(path, "utf8").catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return null;
    throw error;
  });
  return text === null ? null : (JSON.parse(text) as Value);
}

/** The thread record of the engine session; null when it has none. */
export function readThreadRecord(session: string): Promise<ThreadRecord | null> {
  return readJsonFile(threadRecordPath(session));
}

/** The contract `name` as the thread of `record` was started with it; undefined when it has no such tool. */
export function threadContract(record: ThreadRecord | null, name: string): AgentContract<unknown> | undefined {
  return record?.contracts?.find((contract) => contract.name === name);
}

/** The supervisor binding of the engine session; null when it has none. */
export function readSupervisorBinding(session: string): Promise<SupervisorBinding | null> {
  return readJsonFile(supervisorBindingPath(session));
}

/** The delivery record of the engine session; null when it has none. */
export function readDeliveryRecord(session: string): Promise<DeliveryRecord | null> {
  return readJsonFile(deliveryRecordPath(session));
}

let nextDeliveryStartAt = 0;

/**
 * Records this process as the one delivering the session's notices, and starts the tool server that follows it when
 * none runs. Called at every look: a server that cannot start is tried again only after `DELIVERY_START_INTERVAL_MS`.
 */
export async function recordDelivery(session: string): Promise<void> {
  const start = await procStart(process.pid);
  if (start === null) throw new FactoryError("failed", `the start time of process ${process.pid} cannot be read from /proc`);
  const recorded = await readDeliveryRecord(session);
  const isRecorded = recorded?.pid === process.pid && recorded.start === start;
  const record: DeliveryRecord = { session, pid: process.pid, start };
  if (!isRecorded) await writeAtomic(deliveryRecordPath(session), JSON.stringify(record));
  if (Date.now() < nextDeliveryStartAt) return;
  nextDeliveryStartAt = Date.now() + DELIVERY_START_INTERVAL_MS;
  await ensureToolServer();
}

/** Has the tool server look for the session's notices, unless a binding or a record says already who does. */
export async function ensureDeliveryRecord(session: string): Promise<void> {
  const isLookedFor = (await readSupervisorBinding(session)) !== null || (await readDeliveryRecord(session)) !== null;
  if (isLookedFor) return;
  const record: DeliveryRecord = { session, ...NO_PROCESS };
  await writeAtomic(deliveryRecordPath(session), JSON.stringify(record));
}

/** Ends the delivery to the session outside its own process. */
export async function dropDeliveryRecord(session: string): Promise<void> {
  await rm(deliveryRecordPath(session), { force: true });
}

/** A `ToolServer` whose one `issue` answers `grant`, obtained from the running process (started when needed). */
export async function toolServerFor(grant: Grant): Promise<ToolServer> {
  const issued = await control({ op: "issue", ...grant });
  let isIssued = false;
  return {
    name: TOOL_SERVER_NAME,
    url: issued.url,
    issue(requested): ToolGrant {
      const isSameGrant = requested.role === grant.role && requested.tools.join("\n") === grant.tools.join("\n");
      if (!isSameGrant || isIssued) throw new FactoryError("invalid", `the tool server grant was obtained for ${grant.role} [${grant.tools.join(", ")}] and is issued once`);
      isIssued = true;
      return {
        mcpServer: issued.mcpServer!,
        bind: (session) => bindGrant(issued.grant!, session),
        revoke: () => revokeGrant(issued.grant!),
      };
    },
    revoke: revokeSession,
    wake: async (session, wake) => {
      // The control protocol, which older releases speak too, carries a line only.
      if (typeof wake !== "string") throw new FactoryError("invalid", "the tool server's client wakes with one line only");
      await control({ op: "wake", session, line: wake });
    },
    // Status lines and notices come from the tools inside the process; this handle only issues grants to `runRole`.
    status: () => {
      throw new FactoryError("invalid", "the tool server's client sets no status line: its tools do");
    },
    notice: () => {
      throw new FactoryError("invalid", "the tool server's client raises no notice: its tools do");
    },
    // The process is machine-wide and stays up.
    close: async () => {},
  };
}

/** Drops the session's tokens and its thread record. */
export async function revokeThread(session: SessionId): Promise<void> {
  await revokeSession(session);
  await rm(threadRecordPath(session), { force: true });
}

/** A new, unbound grant: its id for `bindGrant` and the thread's MCP entry; `invalid` for a tool its server lacks. */
export async function issueGrant(grant: Grant): Promise<{ grant: string; mcpServer: McpServer }> {
  const issued = await control({ op: "issue", ...grant });
  return { grant: issued.grant!, mcpServer: issued.mcpServer! };
}

/**
 * Binds the issued grant to the session, once; a supervisor grant also writes the session's binding. `engineSession`:
 * the engine's id of a supervisor thread whose `session` is gigachad's alias of it.
 */
export async function bindGrant(grant: string, session: string, engineSession?: string): Promise<void> {
  await control({ op: "bind", grant, session, ...(engineSession === undefined || engineSession === session ? {} : { engineSession }) });
}

/**
 * Drops the grant's token, bound or not; a gone one is no error. A restarted server no longer knows the id: a grant bound
 * before then goes with `revokeSession` only.
 */
export async function revokeGrant(grant: string): Promise<void> {
  await control({ op: "revokeGrant", grant });
}

/** Drops every token bound to the session, on both servers, and its supervisor binding. */
export async function revokeSession(session: string): Promise<void> {
  await control({ op: "revoke", session });
}

/** The process ended before it answered; `isSent`: it may have carried the request out. */
export class ToolServerGoneError extends FactoryError {
  constructor(
    readonly isSent: boolean,
    cause: unknown,
  ) {
    super("failed", `the tool server ended before it answered (${errorText(cause)})`);
  }
}

/**
 * Sends one request to the running process, starting it when none listens; a refused request throws the refusal's code.
 * `signal` ends the wait for the answer, not what the process does.
 */
export async function control(request: ControlRequest, signal?: AbortSignal): Promise<Extract<ControlAnswer, { ok: true }>> {
  // A grant lives in the process that issued it: replacing that one first would lose it.
  const isAboutAGrant = request.op === "bind" || request.op === "revokeGrant";
  await ensureToolServer({ isReplacing: !isAboutAGrant });
  const answer = await send(request, signal);
  if (answer.ok) return answer;
  // The texts of the messages' refusals reach people as they are.
  const problem = request.op === "messages" ? answer.error : `the tool server refused ${request.op}: ${answer.error}`;
  throw new FactoryError(answer.code ?? "failed", problem);
}

/**
 * `value` as one line of the control protocol. U+2028 and U+2029 are escaped: JSON leaves them as they are, but Bun's
 * `readline`, which reads the lines on both ends, splits at them.
 */
export function controlLine(value: ControlRequest | ControlAnswer): string {
  const json = JSON.stringify(value).replaceAll("\u2028", "\\u2028").replaceAll("\u2029", "\\u2029");
  return `${json}\n`;
}

/** One request over the control socket of the listening process. */
async function send(request: ControlRequest, signal?: AbortSignal): Promise<ControlAnswer> {
  const socket = createConnection(toolServerPaths().socket);
  let isSent = false;
  try {
    await once(socket, "connect", { signal });
    // Without it an end of the process before its answer would be waited out for good.
    const closed = once(socket, "close").then(() => Promise.reject(new Error("it closed the connection")));
    const answered = once(createInterface({ input: socket }), "line", { signal });
    socket.write(controlLine(request));
    isSent = true;
    const [line] = (await Promise.race([answered, closed])) as [string];
    return JSON.parse(line) as ControlAnswer;
  } catch (error) {
    signal?.throwIfAborted();
    throw new ToolServerGoneError(isSent, error);
  } finally {
    socket.destroy();
  }
}

async function isListening(socketPath: string): Promise<boolean> {
  const socket = createConnection(socketPath);
  try {
    await once(socket, "connect");
    return true;
  } catch {
    return false;
  } finally {
    socket.destroy();
  }
}

/** The process holding the lock and its factory root; null while none runs or the holder is a client starting one. */
async function lockedServer(): Promise<{ pid: number; factoryRoot: string } | null> {
  const pid = await lockHolderPid(toolServerPaths().lock);
  if (pid === null) return null;
  const commandLine = await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
  const entrySuffix = `/${RUNNER_ENTRY}`;
  const entry = commandLine.split("\0").find((argument) => argument.endsWith(entrySuffix));
  if (entry === undefined) return null;
  return { pid, factoryRoot: entry.slice(0, -entrySuffix.length) };
}

/** The pid of a server this process must replace: one of another release than its own, which is the current one. */
async function outdatedServer(): Promise<number | null> {
  const currentRoot = await currentFactoryRoot();
  if (ownFactoryRoot !== currentRoot) return null;
  const server = await lockedServer();
  return server === null || server.factoryRoot === currentRoot ? null : server.pid;
}

/** Has the process `pid` give up the lock and the control socket, so that a successor can start. */
async function retireServer(pid: number): Promise<void> {
  // No connection: another client has it retiring already.
  const answer = await send({ op: "retire" }).catch(() => null);
  // A release from before `retire` can only be ended.
  if (answer?.ok === false) process.kill(pid, "SIGTERM");
  const deadline = Date.now() + RETIRE_TIMEOUT_MS;
  while ((await lockedServer())?.pid === pid) {
    if (Date.now() > deadline) throw new FactoryError("failed", `the tool server ${pid} of another release did not retire within ${RETIRE_TIMEOUT_MS} ms`);
    await Bun.sleep(POLL_MS);
  }
}

/** Has a process listen; `isReplacing`: one of another release gives way when this process is of the current one. */
export async function ensureToolServer({ isReplacing } = { isReplacing: true }): Promise<void> {
  const paths = toolServerPaths();
  if (await isListening(paths.socket)) {
    const outdated = isReplacing ? await outdatedServer() : null;
    if (outdated === null) return;
    await retireServer(outdated);
  }
  // A caller that finds the lock held waits for the process its holder starts.
  const isStartedHere = await lockFile(paths.lock, "the tool server is starting").then(
    () => true,
    async (error: unknown) => {
      if (await lockHeld(paths.lock)) return false;
      throw error;
    },
  );
  if (isStartedHere) {
    const runner = join(await currentFactoryRoot(), RUNNER_ENTRY);
    // The starter's pid keeps the command line unlike a retiring starter's own, which `spawnDetached` would wait out.
    const argv = [runner, `--started-by=${process.pid}`];
    await startRunner({ lock: paths.lock, argv, env: process.env, log: paths.log, cwd: paths.dir, isStanding: true });
  }
  await serverReady();
}

/** Waits until the process listens; `failed` with the end of its log when it exits first or does not start in time. */
async function serverReady(): Promise<void> {
  const paths = toolServerPaths();
  const deadline = Date.now() + START_TIMEOUT_MS;
  for (;;) {
    if (await isListening(paths.socket)) return;
    const hasExited = !(await lockHeld(paths.lock));
    const why = hasExited ? "exited" : Date.now() > deadline ? `did not start within ${START_TIMEOUT_MS} ms` : null;
    if (why !== null) {
      const log = await readFile(paths.log, "utf8").catch(() => "");
      const tail = log.trimEnd().split("\n").slice(-LOG_TAIL_LINES).join("\n");
      throw new FactoryError("failed", `the tool server ${why}; its log ends:\n${tail}`);
    }
    await Bun.sleep(POLL_MS);
  }
}
