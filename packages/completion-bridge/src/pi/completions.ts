// One chat completion over pi-ai, stream and non-stream.
// - Consumes a pi-ai `Models` collection, the request and its signal (which aborts the upstream call).
// - Provides `runCompletion`, which rejects with the upstream HTTP status of early failures (400, 404, 429).
import type { AssistantMessage, AssistantMessageEvent, Models } from "@earendil-works/pi-ai";
import { CompletionError, type CompletionRequest, type CompletionResult } from "../contract";
import { resolveModel } from "./models";
import { streamOptions, toContext } from "./request";
import { toChunks, toCompletion } from "./response";

// pi-ai reports upstream HTTP failures only as "<status> <body>" in errorMessage (onResponse does not fire for them).
const upstreamError = (message: AssistantMessage) =>
  new CompletionError(Number(/^(\d{3}) /.exec(message.errorMessage ?? "")?.[1] ?? 502), message.errorMessage ?? message.stopReason);

/** The stream's events, once its first one shows that the upstream accepted the request; rejects when it refused. */
async function acceptedEvents(stream: AsyncIterable<AssistantMessageEvent>): Promise<AsyncIterable<AssistantMessageEvent>> {
  // Upstream request failures arrive as a lone `error` event before `start`: peek so they keep their HTTP status.
  const iterator = stream[Symbol.asyncIterator]();
  const first = await iterator.next();
  if (!first.done && first.value.type === "error") throw upstreamError(first.value.error);
  return (async function* () {
    for (let next = first; !next.done; next = await iterator.next()) yield next.value;
  })();
}

/** Run one chat completion on the model the request names. */
export async function runCompletion(models: Models, request: CompletionRequest, signal: AbortSignal): Promise<CompletionResult> {
  const model = await resolveModel(models, request.model);
  const context = await toContext(request, model, signal);
  const options = streamOptions(request, model, signal);
  const id = `chatcmpl-${crypto.randomUUID()}`;
  if (!request.stream) {
    const message = await models.completeSimple(model, context, options);
    if (message.stopReason === "error" || message.stopReason === "aborted") throw upstreamError(message);
    return { type: "completion", completion: toCompletion(message, id, request.model) };
  }
  const events = await acceptedEvents(models.streamSimple(model, context, options));
  return { type: "stream", chunks: toChunks(events, id, request.model, request.stream_options?.include_usage === true) };
}
