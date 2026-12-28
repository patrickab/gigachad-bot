// The layer's one HTTP client. Typed calls go through `dataOf(apiClient.GET("/api/...", { params }))`, routes the backend's
// schema does not type through `request`, `post` and `sseStream`. A non-2xx rejects with `ApiError`, an abort with its reason.
import createClient from "openapi-fetch"
import type { Client, ParseAs } from "openapi-fetch"
import type { paths } from "../generated/openapi"
import { clientPlatform } from "../setup"
import { apiRoot } from "../urls"
import { deviceHeaders } from "./deviceId"
import { createSSEStream } from "./sse"
import type { SSEStreamResult } from "./sse"

/** A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them. */
export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string, readonly detail?: Record<string, unknown>) {
    super(message)
    this.name = "ApiError"
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

/** The message comes from FastAPI's `detail` (a string, a validation list or `{code, message}`), else from the status text. */
function apiErrorOf(response: Response, errorBody: unknown): ApiError {
  if (!isRecord(errorBody) || !("detail" in errorBody)) return new ApiError(response.statusText, response.status)
  const { detail } = errorBody
  if (Array.isArray(detail)) {
    const message = detail.map((entry: { msg?: string }) => entry.msg || String(entry)).join("; ")
    return new ApiError(message, response.status)
  }
  if (typeof detail === "string") return new ApiError(detail, response.status)
  if (isRecord(detail) && typeof detail.message === "string") {
    const code = typeof detail.code === "string" ? detail.code : undefined
    const extra = isRecord(detail.detail) ? detail.detail : undefined
    return new ApiError(detail.message, response.status, code, extra)
  }
  return new ApiError(String(detail), response.status)
}

// Tailscale Serve can drop an HTTP/2 connection without a reset, and the browser reuses it until TCP gives up. Chrome keeps
// credentialed and uncredentialed requests on separate connections, so switching between them takes a fresh one.
let connectionPool = 0

export function currentConnectionPool(): number {
  return connectionPool
}

/** Send later requests over a fresh connection. Does nothing when `pool` was left already. */
export function leaveConnectionPool(pool: number): void {
  if (pool === connectionPool) connectionPool += 1
}

const IDEMPOTENT_METHODS = new Set(["GET", "HEAD", "PUT", "DELETE", "OPTIONS"])
/** How long after its first failure a request is sent again: enough for a restart of the backend. */
const OFFLINE_RETRY_WINDOW_MS = 30_000
const OFFLINE_RETRY_MIN_MS = 250
const OFFLINE_RETRY_MAX_MS = 2_000
const GZIP_REQUEST_MIN_BYTES = 2 * 1024

/**
 * - `retryOffline` sends also a POST again while the backend is unreachable: only for one that is safe to repeat
 * - `keepalive` lets a change the user made, such as a deletion or revocation, reach the backend while the page unloads
 */
export type ApiInit = RequestInit & { retryOffline?: boolean }

/** The request openapi-fetch builds, with its init kept aside: a body inside a Request could be read only once. */
class ApiRequest extends Request {
  readonly init: ApiInit

  constructor(input: RequestInfo | URL, init: ApiInit = {}) {
    const url = String(input)
    super(url.startsWith("/") ? `${apiRoot()}${url}` : url, { method: init.method })
    this.init = init
  }
}

function sleep(ms: number, signal?: AbortSignal | null): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(done, ms)
    signal?.addEventListener("abort", done, { once: true })
    function done() {
      clearTimeout(timer)
      signal?.removeEventListener("abort", done)
      resolve()
    }
  })
}

function isWorthGzip(body: BodyInit | null | undefined, headers: Headers): body is string {
  const isLargeJson = typeof body === "string" && body.length >= GZIP_REQUEST_MIN_BYTES
    && headers.get("Content-Type") === "application/json"
  return isLargeJson && typeof CompressionStream !== "undefined"
}

function gzip(body: string): Promise<ArrayBuffer> {
  return new Response(new Response(body).body!.pipeThrough(new CompressionStream("gzip"))).arrayBuffer()
}

/**
 * The transport of every request. A network failure (fetch's TypeError) of an idempotent or `retryOffline` request is
 * retried over a fresh connection until `OFFLINE_RETRY_WINDOW_MS` have passed. An aborted signal ends it at once.
 */
async function send(request: Request): Promise<Response> {
  if (!(request instanceof ApiRequest)) throw new Error("The API client sends only the requests it built (ApiRequest)")
  const { retryOffline, headers: initHeaders, body: initBody, ...init } = request.init
  const headers = new Headers(initHeaders)
  let body = initBody
  // A `keepalive` body goes as it is: the page can be gone before it is compressed
  if (!init.keepalive && isWorthGzip(initBody, headers)) {
    body = await gzip(initBody)
    headers.set("Content-Encoding", "gzip")
  }
  // After the compression: the performance records take these headers to be made right before `fetch`
  for (const [name, value] of Object.entries(clientPlatform().requestHeaders?.() ?? {})) headers.set(name, value)
  const retries = retryOffline || IDEMPOTENT_METHODS.has(request.method)
  let deadline: number | undefined
  for (let delay = OFFLINE_RETRY_MIN_MS; ; delay = Math.min(delay * 2, OFFLINE_RETRY_MAX_MS)) {
    const attemptHeaders = new Headers(headers)
    for (const [name, value] of Object.entries(deviceHeaders())) attemptHeaders.set(name, value)
    const pool = connectionPool
    const credentials: RequestCredentials = pool % 2 ? "include" : "same-origin"
    try {
      return await fetch(request.url, { credentials, ...init, body, headers: attemptHeaders })
    } catch (error) {
      init.signal?.throwIfAborted()
      if (error instanceof TypeError) leaveConnectionPool(pool)
      // Counted from the first failure: a stale connection can take longer than the window to fail
      deadline ??= Date.now() + OFFLINE_RETRY_WINDOW_MS
      if (!retries || !(error instanceof TypeError) || Date.now() + delay > deadline) throw error
    }
    await sleep(delay, init.signal)
    init.signal?.throwIfAborted()
  }
}

/** The HTTP client typed by the backend's schema; read results through `dataOf`. */
export const apiClient = createClient<paths>({ Request: ApiRequest, fetch: send })

type ApiResult<T> = { data?: T; error?: unknown; response: Response }

async function settle<T>(call: Promise<ApiResult<T>>): Promise<ApiResult<T>> {
  const result = await call
  if (!result.response.ok) throw apiErrorOf(result.response, result.error)
  return result
}

/** The body of a 2xx answer; any other status rejects with ApiError. */
export async function dataOf<T>(call: Promise<ApiResult<T>>): Promise<T> {
  return (await settle(call)).data as T
}

/** Whether `body` is a refusal of genai-host, which the backend passes through without FastAPI's `detail`. */
function isRelayedRefusal(body: unknown): body is { code: string; message: string } {
  return isRecord(body) && typeof body.code === "string" && typeof body.message === "string"
}

/** `dataOf` for a relay to genai-host: a refusal rejects with ApiError carrying genai-host's message and code. */
export async function relayedDataOf<T>(call: Promise<ApiResult<T>>): Promise<T> {
  const result = await call
  if (!result.response.ok && isRelayedRefusal(result.error)) {
    throw new ApiError(result.error.message, result.response.status, result.error.code)
  }
  return dataOf(Promise.resolve(result))
}

type UntypedOperation = { requestBody?: { content: { "*/*": BodyInit | null } } }
type UntypedPaths = Record<string, Record<"get" | "put" | "post" | "delete" | "options" | "head" | "patch" | "trace", UntypedOperation>>
const untypedClient = apiClient as unknown as Client<UntypedPaths>

/** Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path. */
export function sendUntyped<T>(url: string, init: ApiInit, parseAs: ParseAs): Promise<ApiResult<T>> {
  const { method = "GET", body, ...options } = init
  return untypedClient.request(method.toLowerCase() as "get", url, {
    ...options, body, parseAs, bodySerializer: (serializedBody: unknown) => serializedBody,
  }) as Promise<ApiResult<T>>
}

const API_PATH_PREFIX = "/api"

/** The JSON answer of the backend route at `path`, which starts below `/api`. */
export async function request<T>(path: string, options: ApiInit = {}): Promise<T> {
  return dataOf(sendUntyped<T>(`${API_PATH_PREFIX}${path}`, options, "json"))
}

async function jsonInit(method: string, body: unknown): Promise<RequestInit> {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
}

/** POSTs `body` as JSON and streams the events of the answer. Reading them throws `ApiError` on a non-2xx. */
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult {
  // Safe to repeat: at worst the model answers twice
  return createSSEStream(async (signal) => {
    const init = { ...await jsonInit("POST", body), signal, retryOffline: true }
    const { response } = await settle(sendUntyped(`${API_PATH_PREFIX}${path}`, init, "stream"))
    return response
  })
}

export async function post<T>(path: string, body: unknown, options: Pick<ApiInit, "retryOffline" | "keepalive"> = {}): Promise<T> {
  return request<T>(path, { ...await jsonInit("POST", body), ...options })
}

/** The multipart body of an upload, the file under `file`. */
export function fileForm(file: File | Blob, filename?: string): { file: string } {
  const form = new FormData()
  if (filename !== undefined) form.append("file", file, filename)
  else form.append("file", file)
  // The generated schema types a file part as a string; the client sends a FormData body as it is
  return form as unknown as { file: string }
}
