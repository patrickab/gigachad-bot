// The OMP adapter's conformance subject: a loopback gateway that plays the scripted steps in the shapes of `omp auth-gateway`.
// - Those shapes: a role-only first chunk, `usage: null` on chunks when usage is asked for, `: keepalive` comments,
//   JSON error bodies, a mid-stream failure as an `error` frame without `[DONE]`
import type { ConformanceSubject, ProviderCall, ProviderStep } from "../../src/conformance/index";
import type { CompletionMessage, CompletionRequest, FinishReason, TokenUsage, ToolCall } from "../../src/index";
import { startOmpGateway } from "./ompHome";

type AnswerStep = Extract<ProviderStep, { type: "answer" }>;

const USAGE: TokenUsage = { prompt_tokens: 12, completion_tokens: 5, total_tokens: 17, prompt_tokens_details: { cached_tokens: 4 } };
const ENVELOPE = { id: "chatcmpl-stub", created: 1_700_000_000, system_fingerprint: null };

const errorResponse = (status: number, message: string) =>
  Response.json({ error: { message, type: "upstream_error", code: null } }, { status });

function imagesOf({ content }: CompletionMessage): string[] {
  if (!Array.isArray(content)) return [];
  return content.flatMap((part) => {
    if (part.type !== "image_url") return [];
    const url = typeof part.image_url === "string" ? part.image_url : part.image_url.url;
    return url.slice(url.indexOf(",") + 1);
  });
}

function providerCall({ messages, tools, reasoning_effort }: CompletionRequest, cancelled: Promise<void>): ProviderCall {
  return {
    images: messages.flatMap(imagesOf),
    thinkingLevel: reasoning_effort === "none" ? "off" : reasoning_effort,
    tools: (tools ?? []).map((tool) => tool.function.name),
    toolResults: messages
      .filter((message) => message.role === "tool")
      .map((message) => ({ toolCallId: message.tool_call_id ?? "", text: String(message.content) })),
    cancelled,
  };
}

const toolCallsOf = ({ toolCalls = [] }: AnswerStep): ToolCall[] =>
  toolCalls.map((call) => ({ id: call.id, type: "function", function: { name: call.name, arguments: JSON.stringify(call.arguments) } }));

const finishReasonOf = ({ toolCalls }: AnswerStep): FinishReason => (toolCalls?.length ? "tool_calls" : "stop");

function completionResponse(step: AnswerStep, model: string): Response {
  const toolCalls = toolCallsOf(step);
  const message = {
    role: "assistant",
    content: step.text ?? null,
    refusal: null,
    ...(step.reasoning ? { reasoning_content: step.reasoning } : {}),
    ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
  };
  const choice = { index: 0, message, finish_reason: finishReasonOf(step), logprobs: null };
  return Response.json({ ...ENVELOPE, object: "chat.completion", model, choices: [choice], usage: USAGE });
}

const halves = (text: string) => [text.slice(0, text.length / 2), text.slice(text.length / 2)];

/** The deltas of an answer, every text and argument string in two pieces. */
function answerDeltas(step: AnswerStep): object[] {
  return [
    ...halves(step.reasoning ?? "").map((reasoning_content) => ({ reasoning_content })),
    ...halves(step.text ?? "").map((content) => ({ content })),
    ...toolCallsOf(step).flatMap((call, index) => [
      { tool_calls: [{ index, ...call, function: { name: call.function.name, arguments: "" } }] },
      ...halves(call.function.arguments).map((piece) => ({ tool_calls: [{ index, function: { arguments: piece } }] })),
    ]),
  ];
}

function streamResponse(step: Exclude<ProviderStep, { type: "refuse" }>, request: CompletionRequest, onCancel: () => void): Response {
  const isUsageAsked = request.stream_options?.include_usage === true;
  const envelope = { ...ENVELOPE, object: "chat.completion.chunk", model: request.model };
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      const write = (text: string) => controller.enqueue(encoder.encode(`${text}\n\n`));
      const writeValue = (value: object) => write(`data: ${JSON.stringify(value)}`);
      const writeChunk = (delta: object, finishReason: FinishReason | null = null) =>
        writeValue({
          ...envelope,
          choices: [{ index: 0, delta, finish_reason: finishReason, logprobs: null }],
          ...(isUsageAsked ? { usage: null } : {}),
        });

      writeChunk({ role: "assistant" });
      write(": keepalive");
      if (step.type === "hang") {
        if (step.text) writeChunk({ content: step.text });
        return;
      }
      if (step.type === "break") {
        writeChunk({ content: step.text });
        writeValue({ error: { message: step.message, type: "upstream_error" } });
        controller.close();
        return;
      }
      answerDeltas(step).forEach((delta) => writeChunk(delta));
      writeChunk({}, finishReasonOf(step));
      if (isUsageAsked) writeValue({ ...envelope, choices: [], usage: USAGE });
      write("data: [DONE]");
      controller.close();
    },
    cancel: onCancel,
  });
  return new Response(body, { headers: { "content-type": "text/event-stream; charset=utf-8" } });
}

export const ompSubject: ConformanceSubject = {
  name: "OMP",
  async start() {
    const steps: ProviderStep[] = [];
    const calls: ProviderCall[] = [];
    const gateway = startOmpGateway(async (httpRequest) => {
      const request = (await httpRequest.json()) as CompletionRequest;
      const cancelled = Promise.withResolvers<void>();
      httpRequest.signal.addEventListener("abort", () => cancelled.resolve(), { once: true });
      calls.push(providerCall(request, cancelled.promise));

      const step = steps.shift();
      if (!step) return errorResponse(500, "no step was scripted for this call");
      if (step.type === "refuse") return errorResponse(step.status, step.message);
      if (request.stream) return streamResponse(step, request, () => cancelled.resolve());
      if (step.type === "answer") return completionResponse(step, request.model);
      if (step.type === "hang") await cancelled.promise;
      return errorResponse(502, step.type === "break" ? step.message : "request aborted");
    });
    return {
      completer: gateway.completer,
      model: "anthropic/claude-stub",
      script: (...added) => void steps.push(...added),
      calls,
      close: () => gateway.close(),
    };
  },
};
