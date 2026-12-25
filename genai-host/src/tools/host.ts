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
 * - Role secret restriction: a sidecar `roles/<role>.secrets` lists the names it may use, one per line; no sidecar,
 *   or role `supervisor`: every allow-listed name
 * - No secret value, and no handle (a model may pass a value where a handle belongs), enters a log or error message
 */
import { join } from "node:path";
import { EngineError, type Cursor, type Engine, type SessionId, type SessionSummary } from "harness-bridge";
import { createToolServer, type ThreadItemPart, type Tool, type ToolServer, type UiOnlyPart } from "harness-bridge/tools";
import addresses from "../../../deploy/addresses.json";
import { ROLES_DIRECTORY } from "../engine/roleDefinition.ts";
import { readIfPresent } from "../json.ts";
import { BackendError, createBackendClient, SecretValues, type BackendClient, type ThreadUiPart } from "./backend.ts";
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
    publishUiPart: (part: PublishedUiPart) => publishUiPart(backend, { ...part, callId: `${part.tool}-${crypto.randomUUID()}` }),
    status: (session, key, text) => {
      if (!server) throw new Error("the tool server is not started yet");
      server.status(session, key, text);
    },
    notifyError: (session, text) =>
      publishThreadItem(backend, {
        session,
        at: new Date().toISOString(),
        item: { type: "notice", origin: { kind: "toolServer", server: TOOL_SERVER_NAME }, level: "error", text },
      }),
    secrets: secretStore(backend, secretValues, rolesDirectory),
    widgets: {
      save: (session, widget) =>
        backend.publishUiPart(session, {
          session, role: "", tool: WIDGET_TOOL, callId: `${WIDGET_TOOL}-${crypto.randomUUID()}`, at: new Date().toISOString(), content: widget,
        }),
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
    onUiOnly: (part: UiOnlyPart) => void publishUiPart(backend, part).catch(logPublishFailure(part)),
    onThreadItem: (part: ThreadItemPart) => void publishThreadItem(backend, part).catch(logThreadItemFailure(part)),
  });
  const started = server;
  return {
    server: started,
    statePath,
    handle: (request, url) => secretValues.handle(request, url),
    close: () => started.close(),
  };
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
async function publishUiPart(backend: BackendClient, part: ThreadUiPart): Promise<void> {
  await ignoringUnknownThread(backend.publishUiPart(part.session, part));
}

/** Hand a tool's status line or notice to the backend; dropped, like a UI-only part, for a session that is no thread. */
async function publishThreadItem(backend: BackendClient, { session, at, item }: ThreadItemPart): Promise<void> {
  await ignoringUnknownThread(backend.publishThreadItem(session, { at, item }));
}

async function ignoringUnknownThread(published: Promise<void>): Promise<void> {
  try {
    await published;
  } catch (error) {
    if (error instanceof BackendError && error.status === NOT_FOUND) return;
    throw error;
  }
}

function logPublishFailure(part: UiOnlyPart): (error: unknown) => void {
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
