// One chat completion over pi-ai, stream and non-stream.
// - Consumes a pi-ai `Models` collection, the request and its signal (which aborts the upstream call).
// - Provides `runCompletion`, which rejects with the upstream HTTP status of early failures (400, 404, 429).
import type { AssistantMessage, AssistantMessageEvent, Models } from "@earendil-works/pi-ai";
import { CompletionError, type CompletionRequest, type CompletionResult, type Relief } from "../contract";
import { resolveModel } from "./models";
import { isKeyRefused, type ReliefDesk } from "./relief";
import { streamOptions, toContext } from "./request";
import { toChunks, toCompletion } from "./response";

// pi-ai reports upstream HTTP failures only in errorMessage (onResponse does not fire for them), worded as
// "<status> <text>", "<status>: <body>", "<provider> API error (<status>): <text>" or, for Google, as the bare
// JSON body `{"error":{"code":<status>,...}}`.
// Anchored at the start: a number later in the text is not the status.
const LEADING_STATUS = /^(?:(?<bare>[45]\d{2}):? |[^():]+ API error \((?<prefixed>[45]\d{2})\): )/;

/** What a provider answers once an allowance is used up. */
const LIMIT_STATUS = 429;

function leadingStatus(text: string): number | undefined {
  const { bare, prefixed } = LEADING_STATUS.exec(text)?.groups ?? {};
  const status = bare ?? prefixed;
  return status === undefined ? undefined : Number(status);
}

/** The 4xx or 5xx `error.code` of a text that is a JSON error body. */
function jsonBodyStatus(text: string): number | undefined {
  let body: { error?: { code?: unknown } } | null;
  try {
    body = JSON.parse(text);
  } catch {
    return undefined; // not JSON, so no body to read
  }
  const code = body?.error?.code;
  const isErrorStatus = typeof code === "number" && Number.isInteger(code) && code >= 400 && code < 600;
  return isErrorStatus ? code : undefined;
}

function upstreamError(message: AssistantMessage): CompletionError {
  const text = message.errorMessage ?? message.stopReason;
  return new CompletionError(leadingStatus(text) ?? jsonBodyStatus(text) ?? 502, text);
}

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

/** `events`, reporting the call's outcome once it ended. */
async function* reportingEvents(
  events: AsyncIterable<AssistantMessageEvent>,
  onEnd: (message: AssistantMessage) => void,
): AsyncIterable<AssistantMessageEvent> {
  for await (const event of events) {
    if (event.type === "done") onEnd(event.message);
    if (event.type === "error") onEnd(event.error);
    yield event;
  }
}

/** How to repeat a call of `provider` that was refused for its limit, undefined when nobody could tell. */
async function askForRelief(provider: string, desk: ReliefDesk): Promise<Relief | undefined> {
  try {
    return await desk.relieve(provider);
  } catch (reliefError) {
    console.warn(`completion-bridge: no way around the limit of ${provider}: ${String(reliefError)}`);
    return undefined;
  }
}

/**
 * Run one chat completion on the model the request names. One refused for its limit is repeated once as `desk` says, and
 * again after a refused API key: on the next key it names, or on the login when it names none.
 */
export async function runCompletion(
  models: Models,
  request: CompletionRequest,
  signal: AbortSignal,
  desk: ReliefDesk,
): Promise<CompletionResult> {
  const model = await resolveModel(models, request.model);
  const context = await toContext(request, model, signal);
  const id = `chatcmpl-${crypto.randomUUID()}`;

  let reported: Promise<void> | undefined;

  async function attempt(relief: Relief): Promise<CompletionResult> {
    const options = streamOptions(request, model, signal, relief);
    const reportSpend = ({ usage, errorMessage }: AssistantMessage) => {
      const { account, key, keySavedAt } = relief;
      if (!key || !account || !keySavedAt) return;
      const spend = { account, keySavedAt, usd: usage.cost.total, isRefused: isKeyRefused(errorMessage) };
      reported = desk.spent(spend).catch((error) => console.warn(`completion-bridge: a call's cost was not recorded: ${String(error)}`));
    };
    if (!request.stream) {
      const message = await models.completeSimple(model, context, options);
      reportSpend(message);
      if (message.stopReason === "error" || message.stopReason === "aborted") throw upstreamError(message);
      return { type: "completion", completion: toCompletion(message, id, request.model) };
    }
    const events = await acceptedEvents(reportingEvents(models.streamSimple(model, context, options), reportSpend));
    return { type: "stream", chunks: toChunks(events, id, request.model, request.stream_options?.include_usage === true) };
  }

  const triedKeys = new Set<string>();
  let relief: Relief | undefined;
  for (;;) {
    try {
      return await attempt(relief ?? {});
    } catch (error) {
      if (!(error instanceof CompletionError) || signal.aborted) throw error;
      const isRepeat = relief !== undefined;
      const mayRepeat = isRepeat ? relief?.key !== undefined && isKeyRefused(error.message) : error.status === LIMIT_STATUS;
      if (!mayRepeat) throw error;
      // The refused key is marked first, else it would be named again
      await reported;
      const next = await askForRelief(model.provider, desk);
      if (next === undefined || (next.key !== undefined && triedKeys.has(next.key))) throw error;
      if (next.key !== undefined) triedKeys.add(next.key);
      relief = next;
    }
  }
}
