/**
 * The machine-wide tool server: `bun tool-server-runner.ts`, started on demand by its client (`tool-server.ts`) with
 * `startRunner`, which hands it the pid lock; it stays up until SIGTERM or until a `retire` request.
 * - Two kit servers (`createToolServer`), both under the server name `factory`: the agents' one serves the agent tool
 *   table (`AGENT_TOOLS`), the supervisor's one its own table (`SUPERVISOR_AGENT_TOOLS`); a kit server lists one schema
 *   per name and role, and the supervisor's table differs beyond that. A token sees only its grant's tools
 * - It is the one holder of the machine's pool messages (`message-host.ts`), opened with the kinds of pools and the
 *   reactions to arrived messages that `openMessageHost` is given here. Both kit servers serve `intercom`, which
 *   runs in this process and seats a session by the id its grant is bound to. The agents' server also pushes the
 *   messages of reviewers and architects, whose address is their thread, into their running turn
 * - Each other tool call is one child (`agent-call.ts <tool> --session <session>`, the input as JSON on stdin,
 *   `{text, isError, images?}` on stdout), killed when the call's signal aborts. It runs from the factory root of the session's
 *   thread record, this process's own without one that is on disk; a bound supervisor's runs from the current release.
 *   The listed names and schemas are this process's. A call's end is announced here (`announceFactoryCallEnd`), where
 *   the notifiers of the bound supervisors run
 * - Each server's kept port (`port`, `supervisor-port`, picked free on the first start) is a forwarder to the kit
 *   server's own port, so a restart answers at the same url. It shares the port (`reusePort`) with the successor's,
 *   and stopping it lets running calls end, which closing a kit server would abort
 * - Retiring, for a successor of another release: waits for the issued grants to be bound or revoked (they live in
 *   this process only), stops the delivery, closes the message store, gives up the lock and the control socket, starts
 *   the successor, stops listening once that one listens, and exits when the running calls ended. An `issue` asked
 *   meanwhile is answered by the successor, as is every message request and `intercom` call from the moment
 *   the store is to close
 * - Stopping answers the message requests under way before the store closes and leaves later ones without an answer, so
 *   that their client repeats them at the next server
 * - Needs the engine (`connectEngine`) to wake sessions and to read a bound supervisor's workspace: without one it
 *   exits, logging why
 * - Serves the control protocol of `tool-server.ts` on `server.sock`: issue (the server picked by the grant's role),
 *   bind (a supervisor grant also writes the session's supervisor binding), revoke a grant, bound or not (the binding goes
 *   with the session's last supervisor token), revoke a session (on both servers, dropping its grants and binding; a
 *   bind of it still under way is refused), wake (the
 *   agents' server's threads), messages (the message host). Which token a grant id names is known to the process that
 *   issued it only
 * - A supervisor is known by gigachad's id of its thread (`session`: tokens, binding file, agent calls); every engine
 *   call the supervisor's server makes for it (workspace at bind, wake's session lookup, context injection, steer)
 *   addresses its binding's `engineSession` instead, the engine's id of a moved thread
 * - Once both servers listen it starts the notice delivery to bound supervisor threads (`startThreadSupervisors`),
 *   waking through the supervisor server, and to engine sessions whose own Pi process is gone
 *   (`startEngineSessionDelivery`), through the engine. `startMessageReactions` has waiting pool messages delivered to
 *   supervisors, closed ones included, pokes the waves of orchestrators and has coders' tasks take theirs. Delivery errors go to the log; all three
 *   stop before the servers close
 */
import { existsSync } from "node:fs";
import { readFile, rm } from "node:fs/promises";
import { createServer, type Socket } from "node:net";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { EngineError, type Engine, type McpServer, type SessionId } from "harness-bridge";
import type { MessagePools } from "harness-bridge/message-pools";
import { createToolServer, type Tool, type ToolContext, type ToolGrant, type ToolResult } from "harness-bridge/tools";
import { connectEngine } from "../base/engine.ts";
import { unlockFile } from "../base/lock.ts";
import { onPath } from "../base/spawn.ts";
import { currentFactoryRoot, ownFactoryRoot } from "../base/release-roots.ts";
import { errorText, FactoryError, writeAtomic } from "../base/util.ts";
import { AGENT_TOOLS, SUPERVISOR_AGENT_TOOLS, type AgentTool } from "../actions/agent-tools.ts";
import { startEngineSessionDelivery, startMessageReactions, startThreadSupervisors, wakeOrigin, type KeyedWake, type MessageReactions } from "../actions/thread-supervisors.ts";
import { announceFactoryCallEnd } from "../actions/factory-call.ts";
import { MESSAGE_KINDS } from "../plan/message-kinds.ts";
import { callPoolTool } from "./message-client.ts";
import { openMessageHost } from "./message-host.ts";
import { PI_MESSAGE_TOOL_NAME, PI_MESSAGE_TOOL_NOTE } from "./session-figures.ts";
import { control as askSuccessor, controlLine, ensureToolServer, GRANT_BIND_TIMEOUT_MS, readSupervisorBinding, readThreadRecord, supervisorBindingPath, TOOL_SERVER_NAME, toolServerPaths, type ControlAnswer, type ControlRequest, type SupervisorBinding } from "./tool-server.ts";

/** The child's entry below its factory root. */
const AGENT_CALL_ENTRY = "src/agent-call.ts";
const LOOPBACK_HOST = "127.0.0.1";
const RETIRE_POLL_MS = 50;
const STDERR_TAIL_CHARS = 500;
const SUPERVISOR_ROLE = "supervisor";
/** The engine methods the tool server kit calls with a session id as their first argument. */
const SESSION_METHODS: ReadonlySet<PropertyKey> = new Set(["getSession", "injectContext", "send"]);

const paths = toolServerPaths();
const log = (line: string) => process.stderr.write(`${new Date().toISOString()} ${line}\n`);

const listing = ({ description, parameters }: Pick<AgentTool, "description" | "parameters">) => ({ description, inputSchema: parameters as Tool["inputSchema"] });

/** One table tool as a kit tool: each call runs in a child of the checkout on disk. */
function kitTool(tool: AgentTool): Tool {
  const { listingFor } = tool;
  return {
    name: tool.name,
    // Getters: a schema read from the CLI is read when a thread first lists it
    get description() {
      return tool.description;
    },
    get inputSchema() {
      return listing(tool).inputSchema;
    },
    listingFor: listingFor && (async (role, session) => listing(await listingFor(role, session))),
    inOrder: tool.inOrder,
    call: (input, context) => callInChild(tool.name, input, context),
  };
}

/** The factory root whose `agent-call.ts` runs the session's tool calls. */
async function callRootOf(session: SessionId): Promise<string> {
  const record = await readThreadRecord(session);
  if (record === null) return currentFactoryRoot();
  const launchRoot = record.factoryRoot;
  const isOnDisk = launchRoot !== undefined && existsSync(join(launchRoot, AGENT_CALL_ENTRY));
  return isOnDisk ? launchRoot : ownFactoryRoot;
}

async function callInChild(tool: string, input: object, { session, signal }: ToolContext): Promise<ToolResult> {
  const bun = onPath("bun");
  if (bun === null) return { text: `${tool}: bun is not on PATH: the tool server runs its calls with it`, isError: true };
  const agentCall = join(await callRootOf(session), AGENT_CALL_ENTRY);
  const child = Bun.spawn([bun, agentCall, tool, "--session", session], { cwd: paths.dir, signal, stdin: "pipe", stdout: "pipe", stderr: "pipe" });
  child.stdin.write(JSON.stringify(input));
  await child.stdin.end();
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  announceFactoryCallEnd(session);
  try {
    return JSON.parse(stdout) as ToolResult;
  } catch {
    return { text: `${tool}: the agent call exited ${exitCode} without an answer: ${stderr.trim().slice(-STDERR_TAIL_CHARS)}`, isError: true };
  }
}

const engine = await connectEngine(log);
if (engine === null) {
  await unlockFile(paths.lock);
  process.exit(1);
}

/** Started with the delivery. What arrives before is found by its first look. */
let messageReactions: MessageReactions | undefined;
const messageHost = await openMessageHost({ kinds: MESSAGE_KINDS, engine, stateDir: paths.dir, arrived: (message) => messageReactions?.arrived(message) });

/** From here on this process answers nothing about messages: its store closes. */
let isHandingMessagesOver = false;
const handedOver = Promise.withResolvers<void>();
/** Message requests this process answers itself: they end before the store closes. */
const messageAnswers = new Set<Promise<unknown>>();
/** Message requests the successor answers: this process passes the answers on before it exits. */
const forwardedAnswers = new Set<Promise<unknown>>();

function tracked<Result>(answers: Set<Promise<unknown>>, answered: Promise<Result>): Promise<Result> {
  answers.add(answered);
  return answered.finally(() => answers.delete(answered));
}

/** `here` while this process holds the messages, else `atSuccessor` once that one may start. */
function whereMessagesAre<Result>(here: () => Promise<Result>, atSuccessor: () => Promise<Result>): Promise<Result> {
  if (isHandingMessagesOver) return tracked(forwardedAnswers, handedOver.promise.then(atSuccessor));
  return tracked(messageAnswers, here());
}

async function closeMessages(): Promise<void> {
  isHandingMessagesOver = true;
  await Promise.allSettled(messageAnswers);
  await messageHost.close();
}

const messageTool: Tool = {
  ...messageHost.tool,
  call: (input, context) =>
    whereMessagesAre(
      () => messageHost.tool.call(input, context),
      () => callPoolTool(context.session, input, context.signal),
    ),
};

const olderMessageTool: Tool = { ...messageTool, name: PI_MESSAGE_TOOL_NAME, description: `${PI_MESSAGE_TOOL_NOTE} ${messageTool.description}` };

/** The engine's id of a session: a bound supervisor's `engineSession`, else the session itself. */
async function engineSessionOf(session: SessionId): Promise<SessionId> {
  const binding = await readSupervisorBinding(session);
  return (binding?.engineSession ?? session) as SessionId;
}

/** `engine` as the supervisor's server calls it: the session of each kit call addresses its engine session. */
function supervisorEngine(engine: Engine): Engine {
  return new Proxy(engine, {
    get(target, property) {
      const value: unknown = Reflect.get(target, property, target);
      if (typeof value !== "function") return value;
      if (!SESSION_METHODS.has(property)) return value.bind(target);
      return async (session: SessionId, ...rest: unknown[]) => value.call(target, await engineSessionOf(session), ...rest);
    },
  });
}

/** Forwards the requests on `port` (0: a free one) to the kit server at `kitUrl`. */
function forwardPort(port: number, kitUrl: string) {
  return Bun.serve({
    hostname: LOOPBACK_HOST,
    port,
    reusePort: true,
    idleTimeout: 0,
    fetch: (request) => {
      const { pathname, search } = new URL(request.url);
      const { method, headers, body, signal } = request;
      // `timeout: false`: a call without progress stays silent for as long as its tool waits.
      return fetch(`${kitUrl}${pathname}${search}`, { method, headers, body, signal, redirect: "manual", timeout: false } as RequestInit);
    },
  });
}

/** A kit server of `tools` and the message tool behind the port kept in `portPath`, its bound tokens in `statePath`. */
const startKitServer = async (tools: readonly AgentTool[], statePath: string, portPath: string, serverEngine: Engine, messagePools?: MessagePools) => {
  const kit = await createToolServer({ name: TOOL_SERVER_NAME, engine: serverEngine, tools: [...tools.map(kitTool), messageTool, olderMessageTool], statePath, messagePools });
  const keptPort = await readFile(portPath, "utf8").catch(() => null);
  const listener = forwardPort(Number(keptPort ?? 0), kit.url);
  if (keptPort === null) await writeAtomic(portPath, String(listener.port));
  return { kit, listener, url: `http://${LOOPBACK_HOST}:${listener.port}` };
};

const agentsServer = await startKitServer(AGENT_TOOLS, paths.state, paths.port, engine, messageHost.pools);
const supervisorServer = await startKitServer(SUPERVISOR_AGENT_TOOLS, paths.supervisorState, paths.supervisorPort, supervisorEngine(engine));
const servers = [agentsServer, supervisorServer];
const serverOf = (role: string) => (role === SUPERVISOR_ROLE ? supervisorServer : agentsServer);

/** Grants issued and not yet bound or revoked, by their id in the control protocol. */
const grants = new Map<string, { role: string; grant: ToolGrant }>();
/** Grants a bind was asked for and not yet revoked, by id or with their session; `binding` settles with that bind. */
const boundGrants = new Map<string, { role: string; grant: ToolGrant; session: SessionId; binding: Promise<void> }>();

const bindSupervisor = async (grant: ToolGrant, session: SessionId, engineSession: SessionId): Promise<void> => {
  const { workspace } = await engine.getSession(engineSession);
  await grant.bind(session);
  const binding: SupervisorBinding = { session, ...(engineSession === session ? {} : { engineSession }), workspace, boundAt: Date.now() };
  await writeAtomic(supervisorBindingPath(session), JSON.stringify(binding));
};

/** Drops the grant's token at once, and a supervisor's binding with the session's last supervisor token. */
async function revokeIssuedGrant(id: string): Promise<void> {
  const bound = boundGrants.get(id);
  await (bound ?? grants.get(id))?.grant.revoke();
  grants.delete(id);
  boundGrants.delete(id);
  if (bound?.role !== SUPERVISOR_ROLE) return;
  // A bind still under way writes the binding last; its failure is the bind caller's.
  await Promise.allSettled([bound.binding]);
  if (supervisorServer.kit.latestGrant(bound.session) === undefined) await rm(supervisorBindingPath(bound.session), { force: true });
}

async function answer(request: ControlRequest): Promise<ControlAnswer> {
  const done = { ok: true as const, url: agentsServer.url };
  if (request.op === "issue") {
    const server = serverOf(request.role);
    const grant = server.kit.issue({ role: request.role, tools: request.tools });
    const id = crypto.randomUUID();
    grants.set(id, { role: request.role, grant });
    const mcpServer = { ...grant.mcpServer, url: `${server.url}/mcp` } as McpServer;
    return { ok: true, url: server.url, grant: id, mcpServer };
  }
  if (request.op === "bind") {
    const issued = grants.get(request.grant);
    if (issued === undefined) return { ok: false, error: `no grant ${request.grant}: it was bound or revoked, or the tool server restarted` };
    grants.delete(request.grant);
    const session = request.session as SessionId;
    const engineSession = (request.engineSession ?? session) as SessionId;
    const binding = issued.role === SUPERVISOR_ROLE ? bindSupervisor(issued.grant, session, engineSession) : issued.grant.bind(session);
    boundGrants.set(request.grant, { ...issued, session, binding });
    await binding;
    return done;
  }
  if (request.op === "revokeGrant") {
    await revokeIssuedGrant(request.grant);
    return done;
  }
  if (request.op === "revoke") {
    const session = request.session as SessionId;
    const idsOfSession = [...boundGrants].filter(([, bound]) => bound.session === session).map(([id]) => id);
    await Promise.all(idsOfSession.map(revokeIssuedGrant));
    // Also drops the tokens an earlier tool server bound, which have no id here.
    await Promise.all(servers.map(({ kit }) => kit.revoke(session)));
    await rm(supervisorBindingPath(session), { force: true });
    return done;
  }
  if (request.op === "messages") return { ...done, result: await messageHost.answer(request.request) };
  if (request.op === "retire") {
    void retire();
    return done;
  }
  await agentsServer.kit.wake(request.session as SessionId, request.line);
  return done;
}

function refusal(error: unknown): ControlAnswer {
  if (error instanceof FactoryError) return { ok: false, error: error.message, code: error.code };
  const isInvalidInput = error instanceof EngineError && error.code === "invalid_input";
  return { ok: false, error: errorText(error), ...(isInvalidInput ? { code: "invalid" as const } : {}) };
}

let isRetiring = false;
/** Requests this process is still answering itself: they end before it hands over. */
const answering = new Set<Promise<ControlAnswer>>();

async function reply(request: ControlRequest): Promise<ControlAnswer> {
  if (isRetiring && request.op === "issue") {
    await handedOver.promise;
    return askSuccessor(request).catch(refusal);
  }
  const answerHere = () => answer(request).catch(refusal);
  if (request.op === "messages") return whereMessagesAre(answerHere, () => askSuccessor(request).catch(refusal));
  return tracked(answering, answerHere());
}

function serveControl(socket: Socket): void {
  socket.on("error", () => {});
  createInterface({ input: socket }).once("line", async (line) => {
    socket.end(controlLine(await reply(JSON.parse(line) as ControlRequest)));
  });
}

await rm(paths.socket, { force: true });
const controlServer = createServer(serveControl).listen(paths.socket);
log(`tool server ${TOOL_SERVER_NAME} at ${agentsServer.url}, the supervisor's at ${supervisorServer.url}`);

/** Wakes a bound supervisor. The kit's wake knows no `key`, so a keyed one goes to the engine itself. */
async function wakeSupervisor(session: SessionId, context: KeyedWake): Promise<void> {
  if (context.key === undefined) return supervisorServer.kit.wake(session, context);
  await engine!.injectContext(await engineSessionOf(session), { ...context, ...wakeOrigin });
}

const threadSupervisors = startThreadSupervisors({
  wake: (session, context) => wakeSupervisor(session as SessionId, context),
  onError: (error) => log(`thread supervisor delivery: ${errorText(error)}`),
});
const engineSessionDelivery = startEngineSessionDelivery({
  engine,
  onError: (error) => log(`engine session delivery: ${errorText(error)}`),
});
messageReactions = startMessageReactions({ onError: (error) => log(`message reactions: ${errorText(error)}`) });

const stopDelivery = () => Promise.all([messageReactions?.stop(), threadSupervisors.stop(), engineSessionDelivery.stop()]);

const retire = async (): Promise<void> => {
  if (isRetiring) return;
  isRetiring = true;
  const deadline = Date.now() + GRANT_BIND_TIMEOUT_MS;
  while (grants.size > 0 && Date.now() < deadline) await Bun.sleep(RETIRE_POLL_MS);
  await stopDelivery();
  await closeMessages();
  // Last before the lock: what is answered here writes files that the successor reads.
  await Promise.all(answering);
  // Both at once: a client that finds the lock free must not find this process listening.
  await unlockFile(paths.lock);
  controlServer.close();
  handedOver.resolve();
  await ensureToolServer().catch((error) => log(`starting the successor: ${errorText(error)}`));
  await Promise.allSettled(forwardedAnswers);
  await Promise.all(servers.map(({ listener }) => listener.stop()));
  await Promise.all(servers.map(({ kit }) => kit.close()));
  await engine.close();
  process.exit(0);
};

let isStopping = false;
const stop = async (): Promise<void> => {
  if (isStopping) return;
  isStopping = true;
  // First: a running look still wakes its thread, through the supervisor's server or the engine, and asks for messages here.
  await stopDelivery();
  controlServer.close();
  await closeMessages();
  await Promise.all(servers.map(({ listener }) => listener.stop(true)));
  await Promise.all(servers.map(({ kit }) => kit.close()));
  await engine.close();
  // A retiring process gave the lock up: it is the successor's.
  if (!isRetiring) await unlockFile(paths.lock);
  process.exit(0);
};
process.on("SIGTERM", () => void stop());
process.on("SIGINT", () => void stop());
