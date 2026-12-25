/**
 * genai-host's side of the backend's secrets, UI-only parts and tool-server thread items (contract gigachad-tool-server,
 * "Backend internal API for genai-host" and "Secret answers by value"; contract thread-features-seams, "genai-host -> backend").
 *
 * - Consumes: the backend's `/api/internal/tools/*` routes at `GIGACHAD_BACKEND_URL` (default: the development
 *   backend of `deploy/addresses.json`), authenticated with genai-host's full token
 * - Provides: `createBackendClient` for the tool host (`host.ts`) and for the engine bridge's turn-start refresh, which
 *   reads and adopts threads' records (contract thread-config, a 404 is no record, a 409 an existing one); `isConnectionRefused`, by which the host repeats publishes; `SecretValues`, the in-memory store of secrets
 *   answered by value, and its route `PUT /tools/secret-values/{requestId}` that `server.ts` mounts behind the full token
 *
 * Invariants:
 * - No secret value is logged or put into an error message; errors carry the backend's message and status only
 * - Values live in memory for genai-host's lifetime: after a restart a handle answered by value no longer resolves here
 */
import type { ThreadItemPart } from "harness-bridge/tools";
import addresses from "../../../deploy/addresses.json";
import type { ThreadConfig } from "../engine/roleDefinition.ts";
import type { ThreadRecords } from "../engine/threadSetup.ts";
import { isRecord } from "../json.ts";
import type { PluginCall, ReviewRequest, Runner, RunnerRequest, Widget, WorkspacePlugin } from "./deps.ts";

const { host: DEFAULT_HOST, port: DEFAULT_PORT } = addresses.development.backend;
export const BACKEND_URL = process.env.GIGACHAD_BACKEND_URL || `http://${DEFAULT_HOST}:${DEFAULT_PORT}`;

const INTERNAL_PREFIX = "/api/internal/tools";
const SECRET_VALUES_PATH = /^\/tools\/secret-values\/([^/]+)$/;
const HTTP_NOT_FOUND = 404;
const HTTP_CONFLICT = 409;
/** Every thread start and turn waits for this lookup. */
const PLUGIN_LOOKUP_TIMEOUT_MS = 3000;

/** A backend answer other than success; `status` tells the cases of the contract apart. */
export class BackendError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/** Whether a call failed because nothing listens at the backend's address, as during its restart: it got no request. */
export function isConnectionRefused(error: unknown): boolean {
  return error instanceof Error && "code" in error && error.code === "ECONNREFUSED";
}

export type SecretRequestOutcome = { state: "answered"; handle: string } | { state: "declined" } | { state: "timedOut" };

/** A UI-only part of a thread as the backend stores it (the kit's `UiOnlyPart`). */
export type ThreadUiPart = { session: string; role: string; tool: string; callId: string; toolCallId?: string; at: string; content: unknown };

/** A status line or notice a tool set or raised in a thread (the kit's `ThreadItemPart` without its session). */
export type ThreadItem = { at: string; item: ThreadItemPart["item"] };

export type BackendClient = ThreadRecords & {
  /** Open a secret request in the thread and wait until it settles. */
  requestSecret(threadId: string, name: string, purpose: string, signal: AbortSignal): Promise<SecretRequestOutcome>;
  /** The allow list's names, sorted. */
  secretNames(): Promise<string[]>;
  /** The value of an allow-listed name, or of a request handle of the thread. */
  resolveSecret(secret: { name: string } | { threadId: string; handle: string }): Promise<string>;
  publishUiPart(threadId: string, part: ThreadUiPart): Promise<void>;
  publishThreadItem(threadId: string, item: ThreadItem): Promise<void>;
  /** The newest version of a widget of the thread; undefined when it has none. */
  widget(threadId: string, widget: string): Promise<Widget | undefined>;
  /** The plugins of the workspace's project with their actions, which starts their servers. */
  pluginActions(workspace: string): Promise<WorkspacePlugin[]>;
  callPlugin(call: PluginCall, signal: AbortSignal): Promise<unknown>;
  requestRunner(request: RunnerRequest, signal: AbortSignal): Promise<Runner>;
  reviewWorkspace(threadId: string, request: ReviewRequest): Promise<{ number: number; limit: number }>;
  mergeWorkspaceNow(threadId: string, changelog: string): Promise<void>;
  holdWorkspaceMerge(threadId: string): Promise<void>;
  resumeWorkspaceMerge(threadId: string): Promise<void>;
  requestWorktree(threadId: string, task: string): Promise<void>;
  openWorkspacePreview(threadId: string, url: string, signal: AbortSignal): Promise<{ error: string | null }>;
};

export function createBackendClient(token: string, baseUrl: string = BACKEND_URL): BackendClient {
  async function send(method: "GET" | "POST", path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
    const response = await fetch(`${baseUrl}${INTERNAL_PREFIX}${path}`, {
      method,
      headers: { authorization: `Bearer ${token}`, ...(body === undefined ? {} : { "content-type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (!response.ok) throw new BackendError(response.status, `backend ${method} ${path}: ${await errorMessage(response)}`);
    return response;
  }

  return {
    async requestSecret(threadId, name, purpose, signal) {
      const path = `/threads/${encodeURIComponent(threadId)}/secret-requests`;
      return (await (await send("POST", path, { name, purpose }, signal)).json()) as SecretRequestOutcome;
    },
    async secretNames() {
      const { names } = (await (await send("GET", "/secrets/names")).json()) as { names: string[] };
      return names;
    },
    async resolveSecret(secret) {
      const { value } = (await (await send("POST", "/secrets/resolve", secret)).json()) as { value: string };
      return value;
    },
    async publishUiPart(threadId, part) {
      await send("POST", `/threads/${encodeURIComponent(threadId)}/ui-parts`, part);
    },
    async publishThreadItem(threadId, item) {
      await send("POST", `/threads/${encodeURIComponent(threadId)}/items`, item);
    },
    async widget(threadId, widget) {
      try {
        const path = `/threads/${encodeURIComponent(threadId)}/widgets/${encodeURIComponent(widget)}`;
        return (await (await send("GET", path)).json()) as Widget;
      } catch (error) {
        if (error instanceof BackendError && error.status === HTTP_NOT_FOUND) return undefined;
        throw error;
      }
    },
    async pluginActions(workspace) {
      const { plugins } = (await (await send("GET", `/plugins/actions?${new URLSearchParams({ workspace })}`)).json()) as { plugins: WorkspacePlugin[] };
      return plugins;
    },
    async callPlugin(call, signal) {
      const { result } = (await (await send("POST", "/plugins/call", call, signal)).json()) as { result: unknown };
      return result;
    },
    async requestRunner(request, signal) {
      return (await (await send("POST", "/runners", request, signal)).json()) as Runner;
    },
    async reviewWorkspace(threadId, request) {
      const response = await send("POST", `/threads/${encodeURIComponent(threadId)}/workspace/review`, request);
      return (await response.json()) as { number: number; limit: number };
    },
    async mergeWorkspaceNow(threadId, changelog) {
      await send("POST", `/threads/${encodeURIComponent(threadId)}/workspace/merge`, { changelog });
    },
    async holdWorkspaceMerge(threadId) {
      await send("POST", `/threads/${encodeURIComponent(threadId)}/workspace/hold`);
    },
    async resumeWorkspaceMerge(threadId) {
      await send("POST", `/threads/${encodeURIComponent(threadId)}/workspace/resume`);
    },
    async requestWorktree(threadId, task) {
      await send("POST", `/threads/${encodeURIComponent(threadId)}/workspace/worktree`, { task });
    },
    async openWorkspacePreview(threadId, url, signal) {
      const response = await send("POST", `/threads/${encodeURIComponent(threadId)}/workspace/preview/open`, { url }, signal);
      return (await response.json()) as { error: string | null };
    },
    async hasPlugins(workspace) {
      const path = `/plugins?${new URLSearchParams({ workspace })}`;
      const { plugins } = (await (await send("GET", path, undefined, AbortSignal.timeout(PLUGIN_LOOKUP_TIMEOUT_MS))).json()) as { plugins: unknown[] };
      return plugins.length > 0;
    },
    async threadConfig(threadId) {
      try {
        return (await (await send("GET", `/threads/${encodeURIComponent(threadId)}/config`)).json()) as ThreadConfig;
      } catch (error) {
        if (error instanceof BackendError && error.status === HTTP_NOT_FOUND) return undefined;
        throw error;
      }
    },
    async createThreadConfig(threadId, config) {
      try {
        await send("POST", `/threads/${encodeURIComponent(threadId)}/config`, config);
        return true;
      } catch (error) {
        if (error instanceof BackendError && error.status === HTTP_CONFLICT) return false;
        throw error;
      }
    },
  };
}

/** The backend's error message: FastAPI's `detail` when it is text, else the status text. */
async function errorMessage(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => undefined);
  const detail = isRecord(body) ? body.detail : undefined;
  return typeof detail === "string" ? detail : `${response.status} ${response.statusText}`;
}

/** Secrets answered by value, pushed by the backend, held in memory by request id. */
export class SecretValues {
  private readonly values = new Map<string, { threadId: string; value: string }>();

  /** The value answered to request `handle` of `threadId`, undefined when not held. */
  value(threadId: string, handle: string): string | undefined {
    const held = this.values.get(handle);
    return held?.threadId === threadId ? held.value : undefined;
  }

  /** Answer `PUT /tools/secret-values/{requestId}` `{threadId, value}` with 204; undefined for any other path. */
  async handle(request: Request, url: URL): Promise<Response | undefined> {
    const match = SECRET_VALUES_PATH.exec(url.pathname);
    if (!match) return undefined;
    if (request.method !== "PUT") return Response.json({ error: "method_not_allowed" }, { status: 405 });
    const body: unknown = await request.json().catch(() => undefined);
    const isValidBody = isRecord(body) && typeof body.threadId === "string" && typeof body.value === "string";
    if (!isValidBody) return Response.json({ error: "expected {threadId: string, value: string}" }, { status: 400 });
    this.values.set(decodeURIComponent(match[1]!), { threadId: body.threadId as string, value: body.value as string });
    return new Response(null, { status: 204 });
  }
}
