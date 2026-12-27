/**
 * genai-host's side of the backend's internal routes (contract gigachad-tool-server, "Backend internal API for
 * genai-host" and "Secret answers by value"): one authenticated request function. Each caller names its own routes and answer types.
 *
 * - Consumes: the backend's `/api/internal/tools/*` routes at `GIGACHAD_BACKEND_URL` (default: the development
 *   backend of `deploy/addresses.json`), authenticated with genai-host's full token
 * - Provides: `createBackendRequest` for the tool host (`host.ts`), which hands it on to the tool modules
 *   `withoutSecretRoutes`, and for the threads' records (`../engine/threadSetup.ts`); `isConnectionRefused`, by which
 *   the host repeats publishes; `SecretValues`, the in-memory store of secrets answered by value, and its route
 *   `PUT /tools/secret-values/{requestId}` that `server.ts` mounts behind the full token
 *
 * Invariants:
 * - No secret value is logged or put into an error message; errors carry the backend's message and status only
 * - Values live in memory for genai-host's lifetime: after a restart a handle answered by value no longer resolves here
 */
import addresses from "../../../deploy/addresses.json";
import { isRecord } from "../json.ts";

const { host: DEFAULT_HOST, port: DEFAULT_PORT } = addresses.development.backend;
export const BACKEND_URL = process.env.GIGACHAD_BACKEND_URL || `http://${DEFAULT_HOST}:${DEFAULT_PORT}`;

const INTERNAL_PREFIX = "/api/internal/tools";
const SECRET_ROUTES_PREFIX = `${INTERNAL_PREFIX}/secrets/`;
const SECRET_VALUES_PATH = /^\/tools\/secret-values\/([^/]+)$/;
const HTTP_NO_CONTENT = 204;

/** A backend answer other than success; `status` tells the cases of the contract apart, `detail` is the backend's text without the route. */
export class BackendError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly detail: string = message,
  ) {
    super(message);
  }
}

/** Whether a call failed because nothing listens at the backend's address, as during its restart: it got no request. */
export function isConnectionRefused(error: unknown): boolean {
  return error instanceof Error && "code" in error && error.code === "ECONNREFUSED";
}

/**
 * Calls `path` below `/api/internal/tools` and answers its JSON, undefined for an answer without content.
 *
 * - `Answer` is the caller's word for what the route answers, unchecked
 * - Any status but success rejects with `BackendError`
 */
export type BackendRequest = <Answer = void>(
  method: "GET" | "POST",
  path: string,
  options?: { body?: unknown; signal?: AbortSignal },
) => Promise<Answer>;

export function createBackendRequest(token: string, baseUrl: string = BACKEND_URL): BackendRequest {
  return async <Answer>(method: "GET" | "POST", path: string, { body, signal }: { body?: unknown; signal?: AbortSignal } = {}) => {
    const response = await fetch(`${baseUrl}${INTERNAL_PREFIX}${path}`, {
      method,
      headers: { authorization: `Bearer ${token}`, ...(body === undefined ? {} : { "content-type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (!response.ok) {
      const detail = await errorMessage(response);
      throw new BackendError(response.status, `backend ${method} ${path}: ${detail}`, detail);
    }
    return (response.status === HTTP_NO_CONTENT ? undefined : await response.json()) as Answer;
  };
}

/** `request` refusing the routes that answer secret values: a tool gets those through `ToolDeps.secrets` only, which checks its role. */
export function withoutSecretRoutes(request: BackendRequest): BackendRequest {
  return async <Answer>(...[method, path, options]: Parameters<BackendRequest>) => {
    const calledPath = decodeURIComponent(new URL(`${INTERNAL_PREFIX}${path}`, BACKEND_URL).pathname);
    if (calledPath.startsWith(SECRET_ROUTES_PREFIX)) throw new Error("secrets are reached through ToolDeps.secrets only");
    return request<Answer>(method, path, options);
  };
}

/** The path of a thread's `route`, e.g. `workspace/review`. */
export function threadPath(threadId: string, route: string): string {
  return `/threads/${encodeURIComponent(threadId)}/${route}`;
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
