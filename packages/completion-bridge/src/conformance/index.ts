// Entry `completion-bridge/conformance`: registers the `bun:test` suite every `Completer` must pass.
// - Consumes the root entry and a `ConformanceSubject` only; a fact that holds for one adapter alone does not belong here.
// - Every test starts and closes a subject of its own and waits on what the provider or the stream does, never on a fixed time.
// - Text may arrive in any number of chunks, and other chunks (a role, thinking blocks) may stand between them.
import { describe, expect, test } from "bun:test";
import {
  type Completion,
  type CompletionChunk,
  CompletionError,
  type CompletionMessage,
  type CompletionRequest,
  type CompletionTool,
  type StreamFailure,
  type TokenUsage,
  type ToolCall,
} from "../index";
import type { ConformanceSubject, ProviderCall, ProviderStep, RunningSubject } from "./subject";

export type { ConformanceSubject, ProviderCall, ProviderStep, RunningSubject } from "./subject";

type StreamValue = CompletionChunk | StreamFailure;

const QUESTION: CompletionMessage = { role: "user", content: "What is the weather?" };
const WEATHER_TOOL: CompletionTool = {
  type: "function",
  function: {
    name: "weather",
    description: "The weather of a city",
    parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
  },
};
const WEATHER_CALLS = [
  { id: "call_paris", name: "weather", arguments: { city: "Paris" } },
  { id: "call_rome", name: "weather", arguments: { city: "Rome, near the old town" } },
];
const PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
const GIF_BASE64 = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
const NO_ABORT = new AbortController().signal;

const isFailure = (value: StreamValue): value is StreamFailure => "error" in value;
const isChunk = (value: StreamValue): value is CompletionChunk => !isFailure(value);

async function complete(
  { completer, model }: RunningSubject,
  request: Partial<CompletionRequest> = {},
  signal: AbortSignal = NO_ABORT,
): Promise<Completion> {
  const result = await completer.complete({ model, messages: [QUESTION], ...request }, signal);
  if (result.type !== "completion") throw new Error("expected a completion, got a stream");
  return result.completion;
}

async function openStream(
  { completer, model }: RunningSubject,
  request: Partial<CompletionRequest> = {},
  signal: AbortSignal = NO_ABORT,
): Promise<AsyncIterable<StreamValue>> {
  const result = await completer.complete({ model, messages: [QUESTION], stream: true, ...request }, signal);
  if (result.type !== "stream") throw new Error("expected a stream, got a completion");
  return result.chunks;
}

async function collect(values: AsyncIterable<StreamValue>): Promise<StreamValue[]> {
  const collected: StreamValue[] = [];
  for await (const value of values) collected.push(value);
  return collected;
}

/** The chunks of a stream that must not fail. */
async function streamChunks(subject: RunningSubject, request: Partial<CompletionRequest> = {}): Promise<CompletionChunk[]> {
  const values = await collect(await openStream(subject, request));
  expect(values.filter(isFailure)).toEqual([]);
  return values.filter(isChunk);
}

const deltasOf = (chunks: CompletionChunk[]) => chunks.flatMap((chunk) => chunk.choices.map((choice) => choice.delta));
const textOf = (chunks: CompletionChunk[]) => deltasOf(chunks).map((delta) => delta.content ?? "").join("");
const reasoningOf = (chunks: CompletionChunk[]) => deltasOf(chunks).map((delta) => delta.reasoning_content ?? "").join("");
const finishReasonsOf = (chunks: CompletionChunk[]) =>
  chunks.flatMap((chunk) => chunk.choices.flatMap((choice) => choice.finish_reason ?? []));

/** The tool calls of a stream, their argument deltas joined per `index`. */
function toolCallsOf(chunks: CompletionChunk[]): ToolCall[] {
  const calls: ToolCall[] = [];
  for (const delta of deltasOf(chunks).flatMap(({ tool_calls }) => tool_calls ?? [])) {
    const call = (calls[delta.index] ??= { id: "", type: "function", function: { name: "", arguments: "" } });
    call.id ||= delta.id ?? "";
    call.function.name ||= delta.function?.name ?? "";
    call.function.arguments += delta.function?.arguments ?? "";
  }
  return calls;
}

const withParsedArguments = (calls: ToolCall[] | undefined) =>
  calls?.map((call) => ({ id: call.id, name: call.function.name, arguments: JSON.parse(call.function.arguments) }));

function expectTokenCounts(usage: TokenUsage | null | undefined): void {
  if (!usage) throw new Error("expected a usage");
  expect(usage.prompt_tokens + usage.completion_tokens).toBe(usage.total_tokens);
}

/** The provider's first call; polled because `calls` announces nothing, the test's own timeout ends the wait. */
async function firstCall({ calls }: RunningSubject): Promise<ProviderCall> {
  while (!calls[0]) await Bun.sleep(1);
  return calls[0];
}

/** Register the suite for one adapter. */
export function runConformance(subject: ConformanceSubject): void {
  const testCompleter = (name: string, steps: ProviderStep[], run: (running: RunningSubject) => Promise<void>) =>
    test(name, async () => {
      const running = await subject.start();
      try {
        running.script(...steps);
        await run(running);
      } finally {
        await running.close();
      }
    });

  describe(`${subject.name} completer`, () => {
    testCompleter("answers text", [{ type: "answer", text: "Sunny, 21 °C" }], async (running) => {
      const completion = await complete(running);
      expect(completion.object).toBe("chat.completion");
      expect(completion.choices).toHaveLength(1);
      expect(completion.choices[0]).toMatchObject({
        message: { role: "assistant", content: "Sunny, 21 °C" },
        finish_reason: "stop",
      });
      expectTokenCounts(completion.usage);
    });

    testCompleter("streams text", [{ type: "answer", text: "Sunny, 21 °C and no wind at all" }], async (running) => {
      const chunks = await streamChunks(running);
      expect(new Set(chunks.map((chunk) => chunk.object))).toEqual(new Set(["chat.completion.chunk"]));
      expect(textOf(chunks)).toBe("Sunny, 21 °C and no wind at all");
      expect(finishReasonsOf(chunks)).toEqual(["stop"]);
    });

    testCompleter("ends a stream with the usage when asked", [{ type: "answer", text: "Sunny" }], async (running) => {
      const chunks = await streamChunks(running, { stream_options: { include_usage: true } });
      const usageChunk = chunks.at(-1);
      expect(usageChunk?.choices).toEqual([]);
      expectTokenCounts(usageChunk?.usage);
      expect(finishReasonsOf(chunks.slice(-2, -1))).toEqual(["stop"]);
    });

    testCompleter("streams no usage unasked", [{ type: "answer", text: "Sunny" }], async (running) => {
      const chunks = await streamChunks(running);
      expect(chunks.filter((chunk) => chunk.usage || chunk.choices.length === 0)).toEqual([]);
    });

    testCompleter(
      "carries tool calls and their results",
      [{ type: "answer", toolCalls: WEATHER_CALLS }, { type: "answer", text: "Sunny in both" }],
      async (running) => {
        const { message, finish_reason } = (await complete(running, { tools: [WEATHER_TOOL] })).choices[0]!;
        expect(finish_reason).toBe("tool_calls");
        expect(withParsedArguments(message.tool_calls)).toEqual(WEATHER_CALLS);
        expect(running.calls[0]?.tools).toEqual(["weather"]);

        const toolResults: CompletionMessage[] = [
          { role: "tool", tool_call_id: "call_paris", content: "sunny" },
          { role: "tool", tool_call_id: "call_rome", content: "sunny too" },
        ];
        const answer = await complete(running, { tools: [WEATHER_TOOL], messages: [QUESTION, message, ...toolResults] });
        expect(answer.choices[0]?.message.content).toBe("Sunny in both");
        expect(running.calls[1]?.toolResults).toEqual([
          { toolCallId: "call_paris", text: "sunny" },
          { toolCallId: "call_rome", text: "sunny too" },
        ]);
      },
    );

    testCompleter("streams tool calls", [{ type: "answer", toolCalls: WEATHER_CALLS }], async (running) => {
      const chunks = await streamChunks(running, { tools: [WEATHER_TOOL] });
      expect(withParsedArguments(toolCallsOf(chunks))).toEqual(WEATHER_CALLS);
      expect(finishReasonsOf(chunks)).toEqual(["tool_calls"]);
    });

    testCompleter("hands images to the provider", [{ type: "answer", text: "Two dots" }], async (running) => {
      const content: CompletionMessage["content"] = [
        { type: "text", text: "What is this?" },
        { type: "image_url", image_url: { url: `data:image/png;base64,${PNG_BASE64}` } },
        { type: "image_url", image_url: `data:image/gif;base64,${GIF_BASE64}` },
      ];
      await complete(running, { messages: [{ role: "user", content }] });
      expect(running.calls[0]?.images).toEqual([PNG_BASE64, GIF_BASE64]);
    });

    const reasonedAnswer: ProviderStep = { type: "answer", reasoning: "Paris is warm in June", text: "Sunny" };

    testCompleter("reasons at the level asked for", [reasonedAnswer], async (running) => {
      const { message } = (await complete(running, { reasoning_effort: "high" })).choices[0]!;
      expect(running.calls[0]?.thinkingLevel).toBe("high");
      expect(message).toMatchObject({ reasoning_content: "Paris is warm in June", content: "Sunny" });
    });

    testCompleter("streams reasoning", [reasonedAnswer], async (running) => {
      const chunks = await streamChunks(running, { reasoning_effort: "high" });
      expect(running.calls[0]?.thinkingLevel).toBe("high");
      expect(reasoningOf(chunks)).toBe("Paris is warm in June");
      expect(textOf(chunks)).toBe("Sunny");
    });

    for (const stream of [false, true]) {
      for (const status of [400, 429, 529]) {
        const name = `rejects with the provider's status ${status}, ${stream ? "stream" : "no stream"}`;
        testCompleter(name, [{ type: "refuse", status, message: "refused by the provider" }], async (running) => {
          const refusal = await running.completer
            .complete({ model: running.model, messages: [QUESTION], stream }, NO_ABORT)
            .catch((error: unknown) => error);
          expect(refusal).toBeInstanceOf(CompletionError);
          expect(refusal).toHaveProperty("status", status);
        });
      }
    }

    testCompleter(
      "ends a stream that breaks with the failure",
      [{ type: "break", text: "Sunny, but", message: "provider went away" }],
      async (running) => {
        const values = await collect(await openStream(running));
        expect(textOf(values.filter(isChunk))).toBe("Sunny, but");
        expect(values.filter(isFailure)).toEqual([
          { error: { message: expect.stringContaining("provider went away"), type: expect.any(String) } },
        ]);
        expect(values.findIndex(isFailure)).toBe(values.length - 1);
      },
    );

    testCompleter("cancels the provider's call on abort, no stream", [{ type: "hang" }], async (running) => {
      const abort = new AbortController();
      const rejection = complete(running, {}, abort.signal).then(
        () => "answered",
        () => "rejected",
      );
      const call = await firstCall(running);
      abort.abort();
      expect(await rejection).toBe("rejected");
      await call.cancelled;
    });

    testCompleter("cancels the provider's call on abort before any output of a stream", [{ type: "hang" }], async (running) => {
      const abort = new AbortController();
      // Whether the stream is already open when the provider has said nothing is the adapter's own matter.
      const opened = openStream(running, {}, abort.signal).catch(() => undefined);
      const call = await firstCall(running);
      abort.abort();
      const chunks = await opened;
      if (chunks) await collect(chunks);
      await call.cancelled;
    });

    testCompleter("cancels the provider's call on abort during a stream", [{ type: "hang", text: "Sunny, 21 °C" }], async (running) => {
      const abort = new AbortController();
      let text = "";
      for await (const value of await openStream(running, {}, abort.signal)) {
        if (isChunk(value)) text += textOf([value]);
        if (text === "Sunny, 21 °C") abort.abort();
      }
      expect(text).toBe("Sunny, 21 °C");
      await running.calls[0]?.cancelled;
    });
  });
}
