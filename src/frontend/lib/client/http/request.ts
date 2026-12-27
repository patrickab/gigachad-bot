// The layer's one HTTP client: `openapi-fetch` typed by the backend's schema (`generated/openapi.ts`), plus the
// transport every request takes (device and performance headers, offline retry, connection-pool switch, gzip of large JSON bodies).
// - Typed calls: `dataOf(apiClient.GET("/api/...", { params }))`; routes not typed yet go through `request`, `post`, ...
// - A non-2xx rejects with `ApiError`; an abort rejects with the signal's reason
// - `ApiRequest` keeps the init openapi-fetch built and the transport sends exactly that init with `fetch(url, init)`:
//   the body stays unread for a retry, FormData keeps its boundary, and test stubs of `fetch` see strings, not a Request
// - Root-relative URLs (the schema's `/api/...` paths) resolve against `apiRoot()` at call time: the desktop's server can change
import createClient from "openapi-fetch"
import type { Client, ParseAs } from "openapi-fetch"
import type { paths } from "../generated/openapi"
import { clientPlatform } from "../setup"
import { apiRoot } from "../urls"
import { deviceHeaders } from "./deviceId"
import { createSSEStream } from "./sse"
import type { SSEStreamResult } from "./sse"

/**
 * Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
 * `detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).
 */
export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string, readonly detail?: Record<string, unknown>) {
    super(message)
    this.name = "ApiError"
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

/**
 * The ApiError of a non-2xx answer, preferring FastAPI's `detail` (string, validation list or `{code, message}`) over
 * the status text. `errorBody` is what openapi-fetch read: parsed JSON, else the text, undefined for an empty body.
 */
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

// Chrome pools uncredentialed and credentialed requests on separate connections. Tailscale Serve can drop an
// HTTP/2 connection without a reset, and the browser reuses it until TCP gives up, so a stuck caller switches pools.
let connectionPool = 0

export function currentConnectionPool(): number {
  return connectionPool
}

/** Send later requests over a fresh connection, once per stuck pool however many callers report it. */
export function leaveConnectionPool(pool: number): void {
  if (pool === connectionPool) connectionPool += 1
}

/** Methods a repeat cannot apply twice, so a request the backend never answered is safe to send again. */
const IDEMPOTENT_METHODS = new Set(["GET", "HEAD", "PUT", "DELETE", "OPTIONS"])
/** How long a request waits out an unreachable backend (a hot reload or restart) before it fails. */
const OFFLINE_RETRY_WINDOW_MS = 30_000
const OFFLINE_RETRY_MIN_MS = 250
const OFFLINE_RETRY_MAX_MS = 2_000
/** Bodies from this size on are gzipped, smaller ones fit a few packets either way. */
const GZIP_REQUEST_MIN_BYTES = 2 * 1024

/** `retryOffline` sends a POST again too when the backend was unreachable: only for one that is safe to repeat. */
export type ApiInit = RequestInit & { retryOffline?: boolean }

/** The request openapi-fetch builds, carrying its init for the transport; only the method goes into the Request itself. */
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

/** A long chat's save resends every message: large JSON goes gzipped, the backend inflates it (`TransferMiddleware`). */
function isWorthGzip(body: BodyInit | null | undefined, headers: Headers): body is string {
  const isLargeJson = typeof body === "string" && body.length >= GZIP_REQUEST_MIN_BYTES
    && headers.get("Content-Type") === "application/json"
  return isLargeJson && typeof CompressionStream !== "undefined"
}

function gzip(body: string): Promise<ArrayBuffer> {
  return new Response(new Response(body).body!.pipeThrough(new CompressionStream("gzip"))).arrayBuffer()
}

/**
 * The transport of every request: adds the device header, the platform's marks and the pool's credentials, gzips large JSON.
 * A `keepalive` body goes as it is: the page can be gone before it is compressed.
 * A network failure (fetch's TypeError: the backend is restarting or reloading) is retried with backoff for up to
 * `OFFLINE_RETRY_WINDOW_MS` when the method is idempotent or `retryOffline` is set. An aborted signal ends it at once.
 */
async function send(request: Request): Promise<Response> {
  if (!(request instanceof ApiRequest)) throw new Error("The API client sends only the requests it built (ApiRequest)")
  const { retryOffline, headers: initHeaders, body: initBody, ...init } = request.init
  const headers = new Headers(initHeaders)
  // Awaited only when compressing: every other request reaches `fetch` in the caller's tick, as callers and tests expect
  let body = initBody
  if (!init.keepalive && isWorthGzip(initBody, headers)) {
    body = await gzip(initBody)
    headers.set("Content-Encoding", "gzip")
  }
  // After the compression: the performance records take these marks to be made right before `fetch`
  for (const [name, value] of Object.entries(clientPlatform().requestHeaders?.() ?? {})) headers.set(name, value)
  const retries = retryOffline || IDEMPOTENT_METHODS.has(request.method)
  const deadline = Date.now() + OFFLINE_RETRY_WINDOW_MS
  for (let delay = OFFLINE_RETRY_MIN_MS; ; delay = Math.min(delay * 2, OFFLINE_RETRY_MAX_MS)) {
    const attemptHeaders = new Headers(headers)
    for (const [name, value] of Object.entries(deviceHeaders())) attemptHeaders.set(name, value)
    const pool = connectionPool
    const credentials: RequestCredentials = pool % 2 ? "include" : "same-origin"
    try {
      return await fetch(request.url, { credentials, ...init, body, headers: attemptHeaders })
    } catch (error) {
      init.signal?.throwIfAborted()
      // A connection that failed is dead or stale (Firefox: "NetworkError when attempting to fetch resource"): the retry takes a fresh one
      if (error instanceof TypeError) leaveConnectionPool(pool)
      if (!retries || !(error instanceof TypeError) || Date.now() + delay > deadline) throw error
    }
    await sleep(delay, init.signal)
    init.signal?.throwIfAborted()
  }
}

/** The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`. */
export const apiClient = createClient<paths>({ Request: ApiRequest, fetch: send })

/** What an openapi-fetch call resolves to, typed or not. */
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

/** genai-host's refusal body, which the backend's relays pass through without FastAPI's `detail`. */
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

/** The client without the schema's path and body types, for the routes and URLs it does not type. */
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

/** Root of the backend paths: the schema's paths start with it, the untyped helpers take paths below it. */
const API_PATH_PREFIX = "/api"

export async function request<T>(path: string, options: ApiInit = {}): Promise<T> {
  return dataOf(sendUntyped<T>(`${API_PATH_PREFIX}${path}`, options, "json"))
}

/** `body` as a JSON request; the transport gzips it when large. */
async function jsonInit(method: string, body: unknown): Promise<RequestInit> {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
}

/** POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError. */
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult {
  // A chat request the backend never answered is sent again: at worst a reply is generated twice, never lost to a stale connection
  return createSSEStream(async (signal) => {
    const init = { ...await jsonInit("POST", body), signal, retryOffline: true }
    const { response } = await settle(sendUntyped(`${API_PATH_PREFIX}${path}`, init, "stream"))
    return response
  })
}

/** `retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request. */
export async function post<T>(path: string, body: unknown, options: Pick<ApiInit, "retryOffline" | "keepalive"> = {}): Promise<T> {
  return request<T>(path, { ...await jsonInit("POST", body), ...options })
}

export function fileForm(file: File | Blob, filename?: string): FormData {
  const form = new FormData()
  if (filename !== undefined) form.append("file", file, filename)
  else form.append("file", file)
  return form
}
