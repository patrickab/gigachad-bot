/**
 * The completion gateway and the providers' quota over HTTP. In a preview, a chat completion runs on the pinned model
 * unless the request names one picked through `POST /preview/models`.
 */
import {
  type CompletionBridge,
  type CompletionChunk,
  CompletionError,
  type CompletionRequest,
  type StreamFailure,
} from "completion-bridge";
import { completionBridge } from "./completionBridge.ts";
import { asRecord } from "../json.ts";
import { PREVIEW_PIN, type PreviewPin } from "./previewModel.ts";

export type GatewayHandler = (request: Request, url: URL) => Promise<Response | undefined>;

const SSE_HEADERS = { "content-type": "text/event-stream", "cache-control": "no-cache" };

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** The upstream's own error body when it sent one, else OpenAI's form; without a known status a 500. */
function completionErrorResponse(error: unknown): Response {
  const status = error instanceof CompletionError ? error.status : 500;
  const upstreamBody = error instanceof CompletionError ? error.body : undefined;
  const body = upstreamBody ?? { error: { message: errorMessage(error), type: "gateway_error", code: status } };
  return Response.json(body, { status });
}

function usageErrorResponse(error: unknown): Response {
  const status = error instanceof CompletionError ? error.status : 502;
  return Response.json({ error: { message: errorMessage(error), status } }, { status });
}

async function readCompletionRequest(request: Request): Promise<CompletionRequest> {
  const text = await request.text();
  try {
    return JSON.parse(text);
  } catch {
    throw new CompletionError(400, "request body is not JSON");
  }
}

/** One SSE frame per chunk, then `[DONE]`; `onCancel` fires when the reader goes away. */
function sseStream(chunks: AsyncIterable<CompletionChunk | StreamFailure>, onCancel: () => void): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  const iterator = chunks[Symbol.asyncIterator]();
  let isCancelled = false;
  return new ReadableStream({
    async pull(controller) {
      const next = await iterator.next();
      if (isCancelled) return;
      const data = next.done ? "[DONE]" : JSON.stringify(next.value);
      controller.enqueue(encoder.encode(`data: ${data}\n\n`));
      if (next.done) controller.close();
    },
    cancel() {
      isCancelled = true;
      onCancel();
    },
  });
}

/** The gateway routes over `bridge`, answering `undefined` for other routes; `pin` decides the model of every chat completion. */
export function createGateway(bridge: CompletionBridge, pin?: PreviewPin): GatewayHandler {
  async function models(): Promise<Response> {
    return Response.json({ object: "list", data: await bridge.models() });
  }

  async function chatCompletions(request: Request): Promise<Response> {
    const body = await readCompletionRequest(request);
    const completionRequest = pin === undefined ? body : { ...body, model: await pin.runs(body.model) };
    const bodyCancelled = new AbortController();
    const signal = AbortSignal.any([request.signal, bodyCancelled.signal]);
    const result = await bridge.complete(completionRequest, signal);
    if (result.type === "completion") return Response.json(result.completion);
    return new Response(sseStream(result.chunks, () => bodyCancelled.abort()), { headers: SSE_HEADERS });
  }

  // Only a person's pick in a model menu may come here. Not checked against `bridge`: agent menus offer models only
  // the engine runs.
  async function pickModel(request: Request, previewPin: PreviewPin): Promise<Response> {
    const { model } = asRecord(await readCompletionRequest(request));
    if (typeof model !== "string" || !model) throw new CompletionError(400, "model is required");
    return Response.json(await previewPin.pick(model));
  }

  async function usage(url: URL): Promise<Response> {
    return Response.json(await bridge.usage({ refresh: url.searchParams.get("refresh") === "1" }));
  }

  async function hasCredit(url: URL): Promise<Response> {
    return Response.json({ isAvailable: await bridge.hasCredit(url.searchParams.get("provider") ?? "") });
  }

  async function redeemReset(request: Request): Promise<Response> {
    const body = (await request.json().catch(() => null)) as { grant_id?: unknown; request_id?: unknown } | null;
    if (typeof body?.grant_id !== "string" || typeof body.request_id !== "string") {
      throw new CompletionError(400, "grant_id and request_id are required");
    }
    return Response.json({ result: await bridge.redeemUsageReset({ grantId: body.grant_id, requestId: body.request_id }) });
  }

  // The answer may hold an API key: never log it.
  async function relief(request: Request): Promise<Response> {
    const { provider } = asRecord(await readCompletionRequest(request));
    if (typeof provider !== "string") throw new CompletionError(400, "provider is required");
    return Response.json((await bridge.relieve(provider)) ?? {}, { headers: { "cache-control": "no-store" } });
  }

  async function spend(request: Request): Promise<Response> {
    const { account, keySavedAt, usd, isRefused } = asRecord(await readCompletionRequest(request));
    if (typeof account !== "string" || typeof keySavedAt !== "string" || typeof usd !== "number" || typeof isRefused !== "boolean") {
      throw new CompletionError(400, "account, keySavedAt, usd and isRefused are required");
    }
    await bridge.spent({ account, keySavedAt, usd, isRefused });
    return new Response(null, { status: 204 });
  }

  return async (request, url) => {
    switch (`${request.method} ${url.pathname}`) {
      case "GET /v1/models":
        return models().catch(completionErrorResponse);
      case "POST /v1/chat/completions":
        return chatCompletions(request).catch(completionErrorResponse);
      case "POST /v1/relief":
        return relief(request).catch(completionErrorResponse);
      case "POST /v1/spend":
        return spend(request).catch(completionErrorResponse);
      case "GET /usage":
        return usage(url).catch(usageErrorResponse);
      case "GET /usage/credit":
        return hasCredit(url).catch(usageErrorResponse);
      case "GET /preview/models":
        return pin && pin.models().then((models) => Response.json(models)).catch(completionErrorResponse);
      case "POST /preview/models":
        return pin && pickModel(request, pin).catch(completionErrorResponse);
      case "POST /usage/reset":
        return redeemReset(request).catch(usageErrorResponse);
      default:
        return undefined;
    }
  };
}

export const handleGateway: GatewayHandler = createGateway(completionBridge, PREVIEW_PIN);
