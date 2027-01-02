/**
 * genai-host's authenticated requests to the backend's internal routes (`/api/internal/tools`), and the secrets the
 * backend pushes to it by value.
 */
import addresses from "../../../deploy/addresses.json";
import { methodNotAllowed } from "../auth.ts";
import { isRecord } from "../json.ts";

const { host: DEFAULT_HOST, port: DEFAULT_PORT } = addresses.development.backend;
export const BACKEND_URL = process.env.GIGACHAD_BACKEND_URL || `http://${DEFAULT_HOST}:${DEFAULT_PORT}`;

const INTERNAL_PREFIX = "/api/internal/tools";
const SECRET_ROUTES_PREFIX = `${INTERNAL_PREFIX}/secrets/`;
const SECRET_VALUES_PATH = /^\/tools\/secret-values\/([^/]+)$/;
const HTTP_NO_CONTENT = 204;

/** A backend answer other than success; `detail` is the backend's text without the route. */
export class BackendError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly detail: string = message,
  ) {
    super(message);
  }
}

/** Whether the backend got no request because nothing listens at its address, as during its restart. */
export function isConnectionRefused(error: unknown): boolean {
  return error instanceof Error && "code" in error && error.code === "ECONNREFUSED";
}

/**
 * Calls `path` below `/api/internal/tools` and answers its JSON, unchecked against `Answer`, undefined for no content.
 * Any status but success rejects with `BackendError`.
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

/** `request` refusing the routes that answer secret values: a tool gets those through `ToolDeps.secrets`, which checks its role. */
export function withoutSecretRoutes(request: BackendRequest): BackendRequest {
  return async <Answer>(...[method, path, options]: Parameters<BackendRequest>) => {
    const calledPath = decodeURIComponent(new URL(`${INTERNAL_PREFIX}${path}`, BACKEND_URL).pathname);
    if (calledPath.startsWith(SECRET_ROUTES_PREFIX)) throw new Error("secrets are reached through ToolDeps.secrets only");
    return request<Answer>(method, path, options);
  };
}

export function threadPath(threadId: string, route: string): string {
  return `/threads/${encodeURIComponent(threadId)}/${route}`;
}

async function errorMessage(response: Response): Promise<string> {
  const body: unknown = await response.json().catch(() => undefined);
  const detail = isRecord(body) ? body.detail : undefined;
  const message = isRecord(detail) ? detail.message : detail; // `{code, message}` where the caller may tell the error by a code
  return typeof message === "string" ? message : `${response.status} ${response.statusText}`;
}

/** Secrets the backend pushed by value, held in memory only: a restart of genai-host loses them. No value is ever logged. */
export class SecretValues {
  private readonly values = new Map<string, { threadId: string; value: string }>();

  value(threadId: string, handle: string): string | undefined {
    const held = this.values.get(handle);
    return held?.threadId === threadId ? held.value : undefined;
  }

  /** Answers `PUT /tools/secret-values/{requestId}`; undefined for any other path. */
  async handle(request: Request, url: URL): Promise<Response | undefined> {
    const match = SECRET_VALUES_PATH.exec(url.pathname);
    if (!match) return undefined;
    if (request.method !== "PUT") return methodNotAllowed();
    const body: unknown = await request.json().catch(() => undefined);
    const isValidBody = isRecord(body) && typeof body.threadId === "string" && typeof body.value === "string";
    if (!isValidBody) return Response.json({ error: "expected {threadId: string, value: string}" }, { status: 400 });
    this.values.set(decodeURIComponent(match[1]!), { threadId: body.threadId as string, value: body.value as string });
    return new Response(null, { status: 204 });
  }
}
