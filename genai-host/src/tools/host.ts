/**
 * genai-host's tool server: one harness-bridge kit server named `gigachad` for genai-host's lifetime, serving the tools of
 * every factory in `index.ts` (contract gigachad-tool-server, "Where it runs", "Threads get their tools").
 *
 * - Consumes: the engine bridge's lazy connection (`../engine/index.ts`, no second connection), the backend's internal
 *   routes (`backend.ts`), `GIGACHAD_TOOLS_PORT` (default: the development tools port of `deploy/addresses.json`),
 *   `GIGACHAD_TOOLS_TOKEN` (terminal Pi's fixed token, role `supervisor`, every tool), role secret sidecars `roles/<role>.secrets`
 * - Provides: `startToolHost`, whose `server` the bridge issues thread grants on, whose `statePath` names the bound
 *   tokens (the bridge's turn-start refresh adopts a thread without backend record by its token's role, and learns
 *   its gigachad grant's tools there) and whose `handle` serves
 *   `PUT /tools/secret-values/{requestId}`; the `ToolDeps` (`deps.ts`) every tool module gets
 *
 * Invariants:
 * - Bound tokens persist in `$GIGACHAD_TOOLS_STATE_DIR/tool-server.json` (default genai-host's state dir), so threads keep their tools across restarts
 * - A UI-only part goes to the backend for a gigachad thread; the backend's 404 marks a session that is none (a
 *   terminal Pi's, whose kit event stream already holds tool-result parts), and the part is dropped. A part a tool
 *   publishes by itself (`deps.publishUiPart`) gets a fresh call id and no `toolCallId`
 * - `deps.injectContext` is the connection's `Engine.injectContext`, its rejections passed on unchanged
 * - Every status line and notice a tool sets or raises goes to the backend's thread items route verbatim (origin
 *   included), a 404 dropped the same way (contract thread-features-seams, "genai-host -> backend")
 * - Those publishes to the backend go out one at a time per session, in order. One refused at the connection (a backend
 *   restart) is repeated in the background, and its caller goes on (`ThreadPublisher`); every other call fails at once
 * - Role secret restriction: a sidecar `roles/<role>.secrets` lists the names it may use, one per line; no sidecar,
 *   or role `supervisor`: every allow-listed name
 * - No secret value, and no handle (a model may pass a value where a handle belongs), enters a log or error message
 */
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { EngineError, type Cursor, type Engine, type SessionId, type SessionSummary } from "harness-bridge";
import { createToolServer, type ThreadItemPart, type Tool, type ToolServer, type UiOnlyPart } from "harness-bridge/tools";
import addresses from "../../../deploy/addresses.json";
import { ROLES_DIRECTORY } from "../engine/roleDefinition.ts";
import { readIfPresent } from "../json.ts";
import { BackendError, createBackendClient, isConnectionRefused, SecretValues, type BackendClient, type ThreadUiPart } from "./backend.ts";
import type { KnownSession, PublishedUiPart, SecretStore, ToolDeps, ToolFactory } from "./deps.ts";
import { TOOL_FACTORIES } from "./index.ts";
import { toolsStateDir } from "./process.ts";

export const TOOL_SERVER_NAME = "gigachad";
/** The bound-token state file `startToolHost` uses by default. */
export const TOOL_SERVER_STATE_PATH = `${toolsStateDir}/tool-server.json`;
/** The tool name widgets are stored under (`lib.thread_ui_parts` `WIDGET_TOOL`). */
const WIDGET_TOOL = "show_widget";
const SUPERVISOR_ROLE = "supervisor";
const SECRET_NAME = /^[A-Z_][A-Z0-9_]*$/;
const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_SECRETS_SUFFIX = ".secrets";
const NOT_FOUND = 404;
const CONFLICT = 409;
const PUBLISH_REPEAT_INTERVAL_MS = 1_000;
/** How long a refused publish is repeated; a deploy's backend restart is over by then. */
const PUBLISH_REPEAT_LIMIT_MS = 60_000;

export type ToolHostOptions = {
  /** The engine bridge's connection. */
  engine: Engine;
  /** genai-host's full token, which the backend's internal routes take. */
  backendToken: string;
  backendUrl?: string;
  factories?: readonly ToolFactory[];
  /** Loopback port; 0 takes a free one. */
  port?: number;
  statePath?: string;
  /** Terminal Pi's token; undefined or empty: none. */
  fixedToken?: string;
  rolesDirectory?: string;
};

export type ToolHost = {
  server: ToolServer;
  /** The bound-token state file: `{token, session, role, tools}` per bound token. */
  statePath: string;
  /** Answer `PUT /tools/secret-values/{requestId}`, undefined for any other path. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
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
}: ToolHostOptions): Promise<ToolHost> {
  const backend = createBackendClient(backendToken, backendUrl);
  const publisher = new ThreadPublisher();
  const secretValues = new SecretValues();
  let server: ToolServer | undefined;

  const deps: ToolDeps = {
    sessionWorkspace: async (session) => (await knownSession(engine, session))?.workspace,
    isReadOnlySession: async (session) => (await knownSession(engine, session))?.isReadOnly ?? false,
    listSessions: () => listSessions(engine),
    wake: (session, line) => {
      if (!server) throw new Error("the tool server is not started yet");
      return server.wake(session, line);
    },
    injectContext: async (session, context) => {
      await engine.injectContext(session, context);
    },
    publishUiPart: (part: PublishedUiPart) => publishUiPart(publisher, backend, { ...part, callId: `${part.tool}-${crypto.randomUUID()}` }),
    status: (session, key, text) => {
      if (!server) throw new Error("the tool server is not started yet");
      server.status(session, key, text);
    },
    notifyError: (session, text) =>
      publishThreadItem(publisher, backend, {
        session,
        at: new Date().toISOString(),
        item: { type: "notice", origin: { kind: "toolServer", server: TOOL_SERVER_NAME }, level: "error", text },
      }),
    secrets: secretStore(backend, secretValues, rolesDirectory),
    widgets: {
      save: (session, widget) => {
        const callId = `${WIDGET_TOOL}-${crypto.randomUUID()}`;
        const part = { session, role: "", tool: WIDGET_TOOL, callId, at: new Date().toISOString(), content: widget };
        return publisher.publish(session, { send: () => backend.publishUiPart(session, part), logLoss: logPublishFailure(part) });
      },
      read: (session, widget) => backend.widget(session, widget),
    },
    plugins: { list: backend.pluginActions, call: backend.callPlugin },
    requestRunner: backend.requestRunner,
    workspaces: {
      review: backend.reviewWorkspace,
      mergeNow: backend.mergeWorkspaceNow,
      holdMerge: backend.holdWorkspaceMerge,
      resumeMerge: backend.resumeWorkspaceMerge,
      requestWorktree: backend.requestWorktree,
      openPreview: backend.openWorkspacePreview,
    },
  };
  const tools: Tool[] = factories.flatMap((factory) => factory(deps));
  const fixedTokens = fixedToken ? [{ token: fixedToken, role: SUPERVISOR_ROLE, tools: tools.map((tool) => tool.name) }] : [];
  server = await createToolServer({
    name: TOOL_SERVER_NAME,
    engine,
    tools,
    port,
    statePath,
    fixedTokens,
    onUiOnly: (part: UiOnlyPart) => void publishUiPart(publisher, backend, part).catch(logPublishFailure(part)),
    onThreadItem: (part: ThreadItemPart) => void publishThreadItem(publisher, backend, part).catch(logThreadItemFailure(part)),
  });
  const started = server;
  return {
    server: started,
    statePath,
    handle: (request, url) => secretValues.handle(request, url),
    close: async () => {
      publisher.close();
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

/** The engine's summary of `session`, undefined when it does not know the session. */
async function knownSession(engine: Engine, session: SessionId): Promise<SessionSummary | undefined> {
  try {
    return await engine.getSession(session);
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return undefined;
    throw error;
  }
}

/** Every session not archived, newest first. */
async function listSessions(engine: Engine): Promise<KnownSession[]> {
  const summaries: SessionSummary[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await engine.list({ archived: false, ...(cursor ? { cursor } : {}) });
    summaries.push(...page.items);
    cursor = page.nextCursor ?? undefined;
  } while (cursor);
  summaries.sort((first, second) => second.updatedAt.localeCompare(first.updatedAt));
  return summaries.map((summary) => ({
    session: summary.id,
    title: summary.title || null,
    workspace: summary.workspace,
    status: summary.status,
    updatedAt: summary.updatedAt,
  }));
}

/** Hand a part to the backend; a session the backend does not know is no gigachad thread, so its part is dropped. */
async function publishUiPart(publisher: ThreadPublisher, backend: BackendClient, part: UiOnlyPart): Promise<void> {
  await publisher.publish(part.session, {
    send: () => ignoringUnknownThread(backend.publishUiPart(part.session, part)),
    logLoss: logPublishFailure(part),
  });
}

/** Hand a tool's status line or notice to the backend; dropped, like a UI-only part, for a session that is no thread. */
async function publishThreadItem(publisher: ThreadPublisher, backend: BackendClient, part: ThreadItemPart): Promise<void> {
  const { session, at, item } = part;
  await publisher.publish(session, {
    send: () => ignoringUnknownThread(backend.publishThreadItem(session, { at, item })),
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

function logPublishFailure(part: ThreadUiPart): (error: unknown) => void {
  return (error) => console.error(`genai-host: UI-only part of ${part.tool} for session ${part.session} lost: ${String(error)}`);
}

function logThreadItemFailure(part: ThreadItemPart): (error: unknown) => void {
  return (error) => console.error(`genai-host: ${part.item.type} item for session ${part.session} lost: ${String(error)}`);
}

function secretStore(backend: BackendClient, secretValues: SecretValues, rolesDirectory: string): SecretStore {
  async function allowedNames(role: string): Promise<string[]> {
    const names = await backend.secretNames();
    const restriction = await roleRestriction(role, rolesDirectory);
    return restriction ? names.filter((name) => restriction.has(name)) : names;
  }

  async function resolveName(role: string, name: string): Promise<string> {
    const restriction = await roleRestriction(role, rolesDirectory);
    if (restriction && !restriction.has(name)) throw new Error(`role ${role} may not use secret ${name}`);
    try {
      return await backend.resolveSecret({ name });
    } catch (error) {
      if (error instanceof BackendError && error.status === NOT_FOUND) throw new Error(`no allow-listed secret ${name}`);
      throw error;
    }
  }

  async function resolveHandle(session: SessionId, handle: string): Promise<string> {
    const held = secretValues.value(session, handle);
    if (held !== undefined) return held;
    try {
      return await backend.resolveSecret({ threadId: session, handle });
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
        const outcome = await backend.requestSecret(session, name, purpose, signal);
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
