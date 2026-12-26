/**
 * genai-host's tool server: one harness-bridge kit server named `gigachad` for genai-host's lifetime, serving the tools of
 * every factory in `index.ts` and the `intercom` of `intercom.ts` (contract gigachad-tool-server, "Where it runs", "Threads get their tools").
 *
 * - Consumes: the engine bridge's lazy connection (`../engine/index.ts`, no second connection), the backend's internal
 *   routes (`backend.ts`), `GIGACHAD_TOOLS_PORT` (default: the development tools port of `deploy/addresses.json`),
 *   `GIGACHAD_TOOLS_TOKEN` (terminal Pi's fixed token, role `supervisor`, every tool but the zettelkasten's), the chats' fixed
 *   token of this process (`chatTools.ts`), role secret sidecars `roles/<role>.secrets`
 * - Provides: `startToolHost`, whose `server` the bridge issues thread grants on and whose `handle` serves
 *   `PUT /tools/secret-values/{requestId}` and the chats' `POST /tools/chat`; the `ToolDeps` (`deps.ts`) every tool module gets; the life of the sessions'
 *   browsers (`browserSessions.ts`) and terminals (`process.ts`); the message pool behind `intercom`, open as long as the host
 *
 * Invariants:
 * - Bound tokens persist in `$GIGACHAD_TOOLS_STATE_DIR/tool-server.json` (default genai-host's state dir), so threads keep their tools across restarts
 * - The intercom's messages and callers persist beside that file. Only one host can hold them open; when they cannot be
 *   opened the start fails with the reason, never with an empty store
 * - The server delivers stored messages as soon as it runs, which can start turns: `startToolHost` awaits nothing after
 *   that, so its caller sets up what a turn needs before the engine answers the first call
 * - A UI-only part a tool publishes (`deps.publishUiPart`) goes to the backend with a fresh call id; the backend's 404
 *   marks a session that is no gigachad thread (a terminal Pi's), and the part is dropped
 * - `deps.injectContext` is the connection's `Engine.injectContext`, its rejections passed on unchanged
 * - Every status line and notice a tool sets or raises goes to the backend's thread items route verbatim (origin
 *   included), a 404 dropped the same way (contract thread-features-seams, "genai-host -> backend")
 * - Those publishes to the backend go out one at a time per session, in order. One refused at the connection (a backend
 *   restart) is repeated in the background, and its caller goes on (`ThreadPublisher`); every other call fails at once
 * - Browsers are released when idle, looked for once a minute until `close`. A deleted session (`sessionDeleted`) loses its
 *   browser and terminals; a failure of either is only logged. Messages it never received go back to their senders.
 *   `close` leaves browsers and terminals running in their systemd scopes; without scopes (a preview) nobody would end
 *   them, so it ends them first
 * - Tool modules reach the backend `withoutSecretRoutes`; secrets go through `deps.secrets`
 * - Role secret restriction: a sidecar `roles/<role>.secrets` lists the names it may use, one per line; no sidecar,
 *   or role `supervisor`: every allow-listed name
 * - No secret value, and no handle (a model may pass a value where a handle belongs), enters a log or error message
 */
import { dirname, join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import type { Engine, SessionId } from "harness-bridge";
import { createToolServer, type RunningToolServer, type ThreadItemPart, type Tool } from "harness-bridge/tools";
import addresses from "../../../deploy/addresses.json";
import { ROLES_DIRECTORY } from "../engine/roleDefinition.ts";
import { askCheapModel } from "../gateway/cheapModel.ts";
import { readIfPresent } from "../json.ts";
import { BackendError, createBackendRequest, isConnectionRefused, SecretValues, threadPath, withoutSecretRoutes, type BackendRequest } from "./backend.ts";
import type { AgentBrowser } from "./browserSessions.ts";
import { chatToken, handleChatTools } from "./chatTools.ts";
import { canUseUserScope } from "./childEnv.ts";
import type { PublishedUiPart, SecretStore, ToolDeps, ToolFactory } from "./deps.ts";
import { TOOL_FACTORIES } from "./index.ts";
import { INTERCOM_TOOL_NAME, knownSession, openIntercom } from "./intercom.ts";
import { toolsStateDir } from "./process.ts";

export const TOOL_SERVER_NAME = "gigachad";
/** The bound-token state file `startToolHost` uses by default. */
export const TOOL_SERVER_STATE_PATH = `${toolsStateDir}/tool-server.json`;
const SUPERVISOR_ROLE = "supervisor";
const SECRET_NAME = /^[A-Z_][A-Z0-9_]*$/;
const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_SECRETS_SUFFIX = ".secrets";
const NOT_FOUND = 404;
const CONFLICT = 409;
const PUBLISH_REPEAT_INTERVAL_MS = 1_000;
/** How long a refused publish is repeated; a deploy's backend restart is over by then. */
const PUBLISH_REPEAT_LIMIT_MS = 60_000;
/** How often idle session browsers are looked for; a browser lives at most this long past its idle window. */
const BROWSER_IDLE_CHECK_INTERVAL_MS = 60_000;
/** How long closing waits for browsers and terminals to end; a preview is killed 5 s after its SIGTERM. */
const UNSCOPED_END_LIMIT_MS = 3_000;

type SecretRequestOutcome = { state: "answered"; handle: string } | { state: "declined" } | { state: "timedOut" };

/** A UI-only part of a thread as the backend stores it. */
type ThreadUiPart = PublishedUiPart & { callId: string };

/** Ends the processes of the `terminal` tool. */
export type Terminals = {
  endSession(session: SessionId): Promise<void>;
  endAll(): Promise<void>;
};

export type ToolHostOptions = {
  /** The engine bridge's connection. */
  engine: Engine;
  /** genai-host's full token, which the backend's internal routes take. */
  backendToken: string;
  backendUrl?: string;
  factories?: readonly ToolFactory[];
  /** Loopback port; 0 takes a free one. */
  port?: number;
  /** The bound-token file; the intercom's state lies in the same directory. */
  statePath?: string;
  /** Terminal Pi's token; undefined or empty: none. */
  fixedToken?: string;
  rolesDirectory?: string;
  /** Required, as `terminals`: a default would let a test's host end those of the running app. */
  browsers: Pick<AgentBrowser, "releaseIdle" | "close" | "releaseAll">;
  terminals: Terminals;
  /** Whether browsers and terminals run in systemd scopes, which outlive genai-host. */
  hasUserScope?: boolean;
};

export type ToolHost = {
  server: RunningToolServer;
  /** Answer `PUT /tools/secret-values/{requestId}` and the chats' `POST /tools/chat`, undefined for any other path. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
  /** End the browser and terminals of a deleted session and send its unreceived messages back, in the background. */
  sessionDeleted(session: SessionId): void;
  close(): Promise<void>;
};

export async function startToolHost({
  engine,
  backendToken,
  backendUrl,
  factories = TOOL_FACTORIES,
  port = Number(process.env.GIGACHAD_TOOLS_PORT || addresses.development.tools.port),
  statePath = TOOL_SERVER_STATE_PATH,
  fixedToken = process.env.GIGACHAD_TOOLS_TOKEN,
  rolesDirectory = ROLES_DIRECTORY,
  browsers,
  terminals,
  hasUserScope = canUseUserScope(),
}: ToolHostOptions): Promise<ToolHost> {
  const requestBackend = createBackendRequest(backendToken, backendUrl);
  const publisher = new ThreadPublisher();
  const secretValues = new SecretValues();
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
  };
  const intercom = await openIntercom(engine, dirname(statePath));
  const tools: Tool[] = [...factories.flatMap((factory) => factory(deps)), intercom.tool({ name: INTERCOM_TOOL_NAME })];
  // The zettelkasten belongs to threads started in the app's composer (role `coding`), never to a terminal session.
  const terminalTools = tools.map(({ name }) => name).filter((name) => !name.startsWith("zettelkasten_"));
  const chat = chatToken();
  const offered = new Set(tools.map(({ name }) => name));
  const fixedTokens = [
    { ...chat, tools: chat.tools.filter((name) => offered.has(name)) },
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
  const idleBrowserTimer = setInterval(() => {
    browsers.releaseIdle().catch(logFailure("releasing idle browsers"));
  }, BROWSER_IDLE_CHECK_INTERVAL_MS);
  return {
    server: started,
    handle: async (request, url) =>
      (await secretValues.handle(request, url)) ?? (await handleChatTools(request, url, `${started.url}/mcp`, chat)),
    sessionDeleted: (session) => {
      browsers.close(session).catch(logFailure(`closing the browser of deleted thread ${session}`));
      terminals.endSession(session).catch(logFailure(`ending the terminals of deleted thread ${session}`));
      intercom.standingChanged(session);
    },
    close: async () => {
      clearInterval(idleBrowserTimer);
      if (!hasUserScope) {
        await Promise.race([Promise.allSettled([browsers.releaseAll(), terminals.endAll()]), delay(UNSCOPED_END_LIMIT_MS)]);
      }
      publisher.close();
      await intercom.close();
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

/**
 * Sends each session's publishes to the backend in order, repeating one refused at the connection.
 *
 * - One at a time per session, as the backend keeps whatever arrives last
 * - `publish` settles with the first attempt; on a refusal it resolves and the repeats go on in the background
 */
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

  /** Works off `queue` and removes it in the step that finds it empty, so no publish joins an ended one. */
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
    this.queues.delete(session);
  }

  private mayRepeat(publish: QueuedPublish, error: unknown): boolean {
    return isConnectionRefused(error) && Date.now() < publish.repeatUntil && !this.closing.signal.aborted;
  }

  /** Waits until the next attempt is due, or the publisher closes. */
  private async repeatInterval(): Promise<void> {
    await delay(PUBLISH_REPEAT_INTERVAL_MS, undefined, { signal: this.closing.signal }).catch(() => undefined);
  }
}

function moveToBackground(publish: QueuedPublish): void {
  publish.isInBackground = true;
  publish.caller.resolve();
}

/** Whether the queue's first publish is a status line that a later one replaces. */
function isFirstSuperseded([first, ...later]: QueuedPublish[]): boolean {
  return first?.statusKey !== undefined && later.some((publish) => publish.statusKey === first.statusKey);
}

/** Hand a part to the backend under a fresh call id; a session the backend does not know is no gigachad thread, so its part is dropped unless `isThreadRequired`. */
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

/** Hand a tool's status line or notice to the backend; dropped, like a UI-only part, for a session that is no thread. */
async function publishThreadItem(publisher: ThreadPublisher, requestBackend: BackendRequest, part: ThreadItemPart): Promise<void> {
  const { session, at, item } = part;
  await publisher.publish(session, {
    send: () => ignoringUnknownThread(requestBackend("POST", threadPath(session, "items"), { body: { at, item } })),
    logLoss: logThreadItemFailure(part),
    ...(item.type === "status" ? { statusKey: item.key } : {}),
  });
}

async function ignoringUnknownThread(published: Promise<void>): Promise<void> {
  try {
    await published;
  } catch (error) {
    if (error instanceof BackendError && error.status === NOT_FOUND) return;
    throw error;
  }
}

function logFailure(action: string): (error: unknown) => void {
  return (error) => console.error(`genai-host: ${action} failed: ${String(error)}`);
}

function logPublishFailure(part: ThreadUiPart): (error: unknown) => void {
  return (error) => console.error(`genai-host: UI-only part of ${part.tool} for session ${part.session} lost: ${String(error)}`);
}

function logThreadItemFailure(part: ThreadItemPart): (error: unknown) => void {
  return (error) => console.error(`genai-host: ${part.item.type} item for session ${part.session} lost: ${String(error)}`);
}

function secretStore(requestBackend: BackendRequest, secretValues: SecretValues, rolesDirectory: string): SecretStore {
  /** The value of an allow-listed name, or of a request handle of the thread. */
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
