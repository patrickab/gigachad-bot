/**
 * Runs the MCP server through which agent threads, a terminal Pi and the chats call gigachad's tools. Bound tokens and
 * undelivered messages between sessions survive a restart; state that cannot be read fails the start.
 */
import { dirname, join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import type { Engine, SessionId } from "harness-bridge";
import type { SubagentEngine } from "harness-bridge/subagents";
import { createToolServer, type RunningToolServer, type ThreadItemPart, type Tool } from "harness-bridge/tools";
import addresses from "../../../deploy/addresses.json";
import { placeSetup, resolveThreadPlace, ROLES_DIRECTORY } from "../engine/roleDefinition.ts";
import { askCheapModel } from "../gateway/cheapModel.ts";
import { readIfPresent } from "../json.ts";
import { BackendError, createBackendRequest, isConnectionRefused, SecretValues, threadPath, withoutSecretRoutes, type BackendRequest } from "./backend.ts";
import { chatTokens, handleChatTools } from "./chatTools.ts";
import type { Passkey } from "./passkeyAuthenticator.ts";
import { isForAppThreadsOnly, type PublishedUiPart, type SecretStore, type ToolDeps, type ToolFactory } from "./deps.ts";
import { knownSession, openIntercom } from "./intercom.ts";
import { openThreadSubagents } from "./subagents.ts";
import { toolsStateDir } from "./process.ts";

export const TOOL_SERVER_NAME = "gigachad";
export const TOOL_SERVER_STATE_PATH = `${toolsStateDir}/tool-server.json`;
const SUPERVISOR_ROLE = "supervisor";
const SUBAGENT_ROLE = "subagent";
const SECRET_NAME = /^[A-Z_][A-Z0-9_]*$/;
const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_SECRETS_SUFFIX = ".secrets";
const NOT_FOUND = 404;
const CONFLICT = 409;
const PUBLISH_REPEAT_INTERVAL_MS = 1_000;
/** How long a refused publish is repeated; a deploy's backend restart is over by then. */
const PUBLISH_REPEAT_LIMIT_MS = 60_000;
/** How long closing waits for the tools' hooks; a preview is killed 5 s after its SIGTERM. */
const CLOSE_HOOKS_LIMIT_MS = 3_000;

type SecretRequestOutcome = { state: "answered"; handle: string } | { state: "declined" } | { state: "timedOut" };

type ThreadUiPart = PublishedUiPart & { callId: string };

type Hook = () => Promise<void>;

export type ToolHostOptions = {
  engine: Pick<Engine, "getSession" | "harnesses" | "list" | "send" | "injectContext" | "btw"> & SubagentEngine;
  /** The full token. */
  backendToken: string;
  backendUrl?: string;
  /** Required: the app's as a default would let a test's host end the browsers and terminals of the running app. */
  factories: readonly ToolFactory[];
  /** Loopback port; 0 takes a free one. */
  port?: number;
  /** The bound-token file; the intercom's state lies in the same directory. */
  statePath?: string;
  /** Terminal Pi's token; undefined or empty: none. */
  fixedToken?: string;
  rolesDirectory?: string;
};

export type ToolHost = {
  server: RunningToolServer;
  /** Undefined for a path that is not the tool host's. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
  /** Runs the tools' start hooks in the background; to be called once a turn can start. */
  started(): void;
  /** Runs the tools' hooks for a deleted session and sends its unreceived messages back, in the background. */
  sessionDeleted(session: SessionId): void;
  /** Cancels the session's subagents in the background. */
  sessionArchived(session: SessionId): void;
  close(): Promise<void>;
};

export async function startToolHost({
  engine,
  backendToken,
  backendUrl,
  factories,
  port = Number(process.env.GIGACHAD_TOOLS_PORT || addresses.development.tools.port),
  statePath = TOOL_SERVER_STATE_PATH,
  fixedToken = process.env.GIGACHAD_TOOLS_TOKEN,
  rolesDirectory = ROLES_DIRECTORY,
}: ToolHostOptions): Promise<ToolHost> {
  const requestBackend = createBackendRequest(backendToken, backendUrl);
  const publisher = new ThreadPublisher();
  const secretValues = new SecretValues();
  const startedHooks: Hook[] = [];
  const sessionDeletedHooks: ((session: SessionId) => Promise<void>)[] = [];
  const closeHooks: Hook[] = [];
  let server: RunningToolServer | undefined;

  const deps: ToolDeps = {
    sessionWorkspace: async (session) => (await knownSession(engine, session))?.workspace,
    isReadOnlySession: async (session) => (await knownSession(engine, session))?.isReadOnly ?? false,
    wake: (session, line) => {
      if (!server) throw new Error("the tool server is not started yet");
      return server.wake(session, line);
    },
    injectContext: async (session, context) => {
      await engine.injectContext(session, context);
    },
    askAside: async (session, request) => {
      const answer = await engine.btw(session, { message: [{ type: "text", text: request }] });
      if (answer.status === "failed") throw new Error(answer.message);
      return answer.text;
    },
    askCheapModel,
    publishUiPart: (part, options) => publishUiPart(publisher, requestBackend, part, options),
    status: (session, key, text) => {
      if (!server) throw new Error("the tool server is not started yet");
      server.status(session, key, text);
    },
    notifyError: (session, text) =>
      publishThreadItem(publisher, requestBackend, {
        session,
        at: new Date().toISOString(),
        item: { type: "notice", origin: { kind: "toolServer", server: TOOL_SERVER_NAME }, level: "error", text },
      }),
    secrets: secretStore(requestBackend, secretValues, rolesDirectory),
    requestBackend: withoutSecretRoutes(requestBackend),
    lifecycle: {
      onStarted: (hook) => void startedHooks.push(hook),
      onSessionDeleted: (hook) => void sessionDeletedHooks.push(hook),
      onClose: (hook) => void closeHooks.push(hook),
    },
  };
  const intercom = await openIntercom(engine, dirname(statePath));
  const subagents = await openThreadSubagents(engine, dirname(statePath), TOOL_SERVER_NAME, async (workspace, harness) => {
    const place = await resolveThreadPlace(workspace, SUBAGENT_ROLE, { harness }, { rolesDirectory });
    // A place may list gigachad's own tools for its threads; a subagent gets none of them
    return (await placeSetup({ ...place, serverTools: {} })).agent;
  });
  const tools: Tool[] = [...factories.flatMap((factory) => factory(deps)), intercom.tool, subagents.tool];
  const terminalTools = tools.filter((tool) => !isForAppThreadsOnly(tool)).map(({ name }) => name);
  const chats = chatTokens(new Set(tools.map(({ name }) => name)));
  const fixedTokens = [
    chats.everyone,
    chats.hostAccess,
    ...(fixedToken ? [{ token: fixedToken, role: SUPERVISOR_ROLE, tools: terminalTools }] : []),
  ];
  server = await createToolServer({
    name: TOOL_SERVER_NAME,
    engine,
    tools,
    port,
    statePath,
    fixedTokens,
    messagePools: intercom,
    onThreadItem: (part: ThreadItemPart) => void publishThreadItem(publisher, requestBackend, part).catch(logThreadItemFailure(part)),
  });
  const started = server;
  const cancelSubagents = (session: SessionId) =>
    void runHooks(`cancelling the subagents of thread ${session}`, [() => subagents.cancelAll(session)]);
  return {
    server: started,
    handle: async (request, url) =>
      (await secretValues.handle(request, url)) ??
      (await subagents.handle(request, url)) ??
      (await handleChatTools(request, url, `${started.url}/mcp`, chats)),
    started: () => void runHooks("a tool's start", startedHooks),
    sessionDeleted: (session) => {
      const hooks = sessionDeletedHooks.map((hook) => () => hook(session));
      void runHooks(`a tool's clean-up after deleted thread ${session}`, hooks);
      intercom.standingChanged(session);
      void runHooks(`removing the subagents of deleted thread ${session}`, [() => subagents.forgetAll(session)]);
    },
    sessionArchived: cancelSubagents,
    close: async () => {
      // Before anything a tool uses closes: work under way would else fail instead of being kept for the next start
      await Promise.race([runHooks("a tool's shutdown", closeHooks), delay(CLOSE_HOOKS_LIMIT_MS, undefined, { ref: false })]);
      publisher.close();
      await intercom.close();
      await subagents.close();
      await started.close();
    },
  };
}

type Publish = {
  send(): Promise<void>;
  /** Logs that the backend never got it; called only once its caller no longer waits. */
  logLoss(error: unknown): void;
  /** Set for a status line: a newer publish of the session with the same key replaces this one. */
  statusKey?: string;
};

type QueuedPublish = Publish & {
  repeatUntil: number;
  /** Whether the caller went on because the backend refuses connections. */
  isInBackground: boolean;
  caller: PromiseWithResolvers<void>;
};

/** Sends each session's publishes to the backend in order; one refused at the connection is repeated while its caller goes on. */
class ThreadPublisher {
  private readonly queues = new Map<SessionId, QueuedPublish[]>();
  private readonly closing = new AbortController();

  publish(session: SessionId, publish: Publish): Promise<void> {
    const queued: QueuedPublish = {
      ...publish,
      repeatUntil: Date.now() + PUBLISH_REPEAT_LIMIT_MS,
      isInBackground: false,
      caller: Promise.withResolvers(),
    };
    const queue = this.queues.get(session);
    if (queue) {
      queue.push(queued);
      if (queue[0]?.isInBackground) moveToBackground(queued);
    } else {
      const newQueue = [queued];
      this.queues.set(session, newQueue);
      void this.sendAll(session, newQueue);
    }
    return queued.caller.promise;
  }

  /** Ends every repeat; what the backend did not get is lost and logged. */
  close(): void {
    this.closing.abort();
    for (const queue of this.queues.values()) {
      if (!queue[0]?.isInBackground) continue;
      for (const waiting of queue.splice(1)) waiting.logLoss(new Error("the tool server closed"));
    }
  }

  private async sendAll(session: SessionId, queue: QueuedPublish[]): Promise<void> {
    for (let publish = queue[0]; publish; publish = queue[0]) {
      if (!isFirstSuperseded(queue)) {
        try {
          await publish.send();
        } catch (error) {
          if (this.mayRepeat(publish, error)) {
            queue.forEach(moveToBackground);
            await this.repeatInterval();
            if (!this.closing.signal.aborted) continue;
          }
          if (publish.isInBackground) publish.logLoss(error);
          else publish.caller.reject(error);
        }
      }
      publish.caller.resolve();
      queue.shift();
    }
    // No await since the queue was found empty, or a publish could join an ended queue
    this.queues.delete(session);
  }

  private mayRepeat(publish: QueuedPublish, error: unknown): boolean {
    return isConnectionRefused(error) && Date.now() < publish.repeatUntil && !this.closing.signal.aborted;
  }

  private async repeatInterval(): Promise<void> {
    await delay(PUBLISH_REPEAT_INTERVAL_MS, undefined, { signal: this.closing.signal }).catch(() => undefined);
  }
}

function moveToBackground(publish: QueuedPublish): void {
  publish.isInBackground = true;
  publish.caller.resolve();
}

function isFirstSuperseded([first, ...later]: QueuedPublish[]): boolean {
  return first?.statusKey !== undefined && later.some((publish) => publish.statusKey === first.statusKey);
}

async function publishUiPart(
  publisher: ThreadPublisher,
  requestBackend: BackendRequest,
  published: PublishedUiPart,
  { isThreadRequired } = { isThreadRequired: false },
): Promise<void> {
  const part: ThreadUiPart = { ...published, callId: `${published.tool}-${crypto.randomUUID()}` };
  const send = () => requestBackend("POST", threadPath(part.session, "ui-parts"), { body: part });
  await publisher.publish(part.session, {
    send: isThreadRequired ? send : () => ignoringUnknownThread(send()),
    logLoss: logPublishFailure(part),
  });
}

async function publishThreadItem(publisher: ThreadPublisher, requestBackend: BackendRequest, part: ThreadItemPart): Promise<void> {
  const { session, at, item } = part;
  await publisher.publish(session, {
    send: () => ignoringUnknownThread(requestBackend("POST", threadPath(session, "items"), { body: { at, item } })),
    logLoss: logThreadItemFailure(part),
    ...(item.type === "status" ? { statusKey: item.key } : {}),
  });
}

/** A session the backend does not know is no gigachad thread, so what is published for it is dropped. */
async function ignoringUnknownThread(published: Promise<void>): Promise<void> {
  try {
    await published;
  } catch (error) {
    if (error instanceof BackendError && error.status === NOT_FOUND) return;
    throw error;
  }
}

/** Runs all hooks side by side; one that fails is logged as `action`. */
async function runHooks(action: string, hooks: readonly Hook[]): Promise<void> {
  const runLogged = async (hook: Hook) => {
    try {
      await hook();
    } catch (error) {
      console.error(`genai-host: ${action} failed: ${String(error)}`);
    }
  };
  await Promise.all(hooks.map(runLogged));
}

function logPublishFailure(part: ThreadUiPart): (error: unknown) => void {
  return (error) => console.error(`genai-host: UI-only part of ${part.tool} for session ${part.session} lost: ${String(error)}`);
}

function logThreadItemFailure(part: ThreadItemPart): (error: unknown) => void {
  return (error) => console.error(`genai-host: ${part.item.type} item for session ${part.session} lost: ${String(error)}`);
}

function secretStore(requestBackend: BackendRequest, secretValues: SecretValues, rolesDirectory: string): SecretStore {
  async function resolveSecret(secret: { name: string } | { threadId: string; handle: string }): Promise<string> {
    const { value } = await requestBackend<{ value: string }>("POST", "/secrets/resolve", { body: secret });
    return value;
  }

  async function allowedNames(role: string): Promise<string[]> {
    const { names } = await requestBackend<{ names: string[] }>("GET", "/secrets/names");
    const restriction = await roleRestriction(role, rolesDirectory);
    return restriction ? names.filter((name) => restriction.has(name)) : names;
  }

  async function resolveName(role: string, name: string): Promise<string> {
    const restriction = await roleRestriction(role, rolesDirectory);
    if (restriction && !restriction.has(name)) throw new Error(`role ${role} may not use secret ${name}`);
    try {
      return await resolveSecret({ name });
    } catch (error) {
      if (error instanceof BackendError && error.status === NOT_FOUND) throw new Error(`no allow-listed secret ${name}`);
      throw error;
    }
  }

  async function resolveHandle(session: SessionId, handle: string): Promise<string> {
    // No error names the handle: a model may pass a secret's value where a handle belongs
    const held = secretValues.value(session, handle);
    if (held !== undefined) return held;
    try {
      return await resolveSecret({ threadId: session, handle });
    } catch (error) {
      if (!(error instanceof BackendError)) throw error;
      if (error.status === NOT_FOUND) throw new Error("no secret request of this thread has that handle");
      if (error.status === CONFLICT) {
        throw new Error(
          `the secret request is open, declined, or answered with a value that is no longer held; request it again (${error.message})`,
        );
      }
      throw error;
    }
  }

  return {
    async request(session, name, purpose, signal) {
      try {
        const path = threadPath(session, "secret-requests");
        const outcome = await requestBackend<SecretRequestOutcome>("POST", path, { body: { name, purpose }, signal });
        return outcome.state === "answered" ? { handle: outcome.handle } : { declined: true };
      } catch (error) {
        if (error instanceof BackendError && error.status === NOT_FOUND) throw new Error(`session ${session} is no gigachad thread`);
        throw error;
      }
    },
    async usePasskey(session, host, purpose, signal) {
      const body = { threadId: session, host, purpose };
      const answer = await requestBackend<{ state: string; passkey?: Passkey }>("POST", "/secrets/passkeys/use", { body, signal });
      return answer.passkey ? { passkey: answer.passkey } : { declined: true };
    },
    async requestPasskey(session, host, purpose, signal) {
      const body = { threadId: session, host, purpose };
      const outcome = await requestBackend<SecretRequestOutcome>("POST", "/secrets/passkeys/request", { body, signal });
      return outcome.state === "answered" ? { handle: outcome.handle } : { declined: true };
    },
    storePasskey: (session, handle, passkey) => requestBackend("POST", "/secrets/passkeys/store", { body: { threadId: session, handle, passkey } }),
    allowedNames,
    resolve: (session, role, secret) => (SECRET_NAME.test(secret) ? resolveName(role, secret) : resolveHandle(session, secret)),
  };
}

/** The names `role` may use from its sidecar, undefined when it has none or is the unrestricted `supervisor`. */
async function roleRestriction(role: string, rolesDirectory: string): Promise<Set<string> | undefined> {
  if (role === SUPERVISOR_ROLE) return undefined;
  if (!ROLE_NAME.test(role)) throw new Error(`role ${JSON.stringify(role)} is no valid role name`);
  const sidecar = await readIfPresent(join(rolesDirectory, `${role}${ROLE_SECRETS_SUFFIX}`));
  if (sidecar === undefined) return undefined;
  const names = sidecar.split("\n").map((line) => line.trim());
  return new Set(names.filter((name) => name !== ""));
}
