// The Pi adapter's conformance subject: pi-ai's faux provider, registered as `anthropic`, plays the scripted steps.
// - A refusal is a response factory that throws "<status> <message>": the stream then fails before its `start` event,
//   as pi-ai reports an upstream HTTP error. A message with `stopReason: "error"` would send `start` first.
// - The faux provider cannot send text and then wait, so `hang` is an event stream of its own.
import {
  type AssistantMessage,
  type AssistantMessageEventStream,
  createAssistantMessageEventStream,
  createModels,
  type FauxResponseStep,
  fauxAssistantMessage,
  fauxProvider,
  fauxText,
  fauxThinking,
  fauxToolCall,
  getCurrentTools,
  type Provider,
  type SimpleStreamOptions,
  type ToolCall,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import type { ConformanceSubject, ProviderCall, ProviderStep } from "../../src/conformance/index";
import { createPiBridge } from "../../src/pi/index";

type HangStep = Extract<ProviderStep, { type: "hang" }>;

const MODEL_ID = "claude-stub";

function whenAborted(signal: AbortSignal | undefined): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  return new Promise((resolve) => signal?.addEventListener("abort", () => resolve(), { once: true }));
}

function providerCall({ messages }: TranscriptContext, options: SimpleStreamOptions | undefined): ProviderCall {
  const userParts = messages.flatMap((message) => (message.role === "user" && Array.isArray(message.content) ? message.content : []));
  const toolResults = messages.filter((message) => message.role === "toolResult");
  return {
    images: userParts.flatMap((part) => (part.type === "image" ? part.data : [])),
    thinkingLevel: options?.reasoning,
    tools: getCurrentTools(messages).map((tool) => tool.name),
    toolResults: toolResults.map(({ toolCallId, content }) => ({
      toolCallId,
      text: content.map((part) => (part.type === "text" ? part.text : "")).join(""),
    })),
    cancelled: whenAborted(options?.signal),
  };
}

function fauxResponse(step: Exclude<ProviderStep, HangStep> | undefined): FauxResponseStep {
  if (!step) return fauxRefusal(500, "no step was scripted for this call");
  if (step.type === "refuse") return fauxRefusal(step.status, step.message);
  if (step.type === "break") return fauxAssistantMessage(step.text, { stopReason: "error", errorMessage: step.message });
  const { reasoning, text, toolCalls = [] } = step;
  const content = [
    ...(reasoning ? [fauxThinking(reasoning)] : []),
    ...(text ? [fauxText(text)] : []),
    ...toolCalls.map((call) => fauxToolCall(call.name, call.arguments as ToolCall["arguments"], { id: call.id })),
  ];
  return fauxAssistantMessage(content, { stopReason: toolCalls.length ? "toolUse" : "stop" });
}

const fauxRefusal = (status: number, message: string): FauxResponseStep => () => {
  throw new Error(`${status} ${message}`);
};

function hangingStream({ text }: HangStep, cancelled: Promise<void>): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();
  if (text) {
    const partial = fauxAssistantMessage(text, { stopReason: "pending" });
    stream.push({ type: "start", partial });
    stream.push({ type: "text_start", contentIndex: 0, partial });
    stream.push({ type: "text_delta", contentIndex: 0, delta: text, partial });
  }
  void cancelled.then(() => {
    const error: AssistantMessage = fauxAssistantMessage(text ?? [], { stopReason: "aborted", errorMessage: "Request was aborted" });
    stream.push({ type: "error", reason: "aborted", error });
  });
  return stream;
}

export const piSubject: ConformanceSubject = {
  name: "Pi",
  async start() {
    const steps: ProviderStep[] = [];
    const calls: ProviderCall[] = [];
    const faux = fauxProvider({ provider: "anthropic", models: [{ id: MODEL_ID, reasoning: true }] });
    const provider: Provider = {
      ...faux.provider,
      streamSimple(model, context, options) {
        const call = providerCall(context, options);
        calls.push(call);
        const step = steps.shift();
        if (step?.type === "hang") return hangingStream(step, call.cancelled);
        faux.setResponses([fauxResponse(step)]);
        return faux.provider.streamSimple(model, context, options);
      },
    };
    const models = createModels();
    models.setProvider(provider);
    const completer = createPiBridge({ models: async () => models });
    return {
      completer,
      model: `anthropic/${MODEL_ID}`,
      script: (...added) => void steps.push(...added),
      calls,
      close: async () => completer.close(),
    };
  },
};
