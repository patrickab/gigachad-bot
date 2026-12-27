// routeCompletions over fake completers: which adapter gets a call, and that nothing else is decided here.
import { expect, test } from "bun:test";
import {
  type Completer,
  type CompletionBridge,
  CompletionError,
  type CompletionModel,
  type CompletionRequest,
  type CompletionResult,
  routeCompletions,
  type UsageBody,
} from "../src/index";

const PI_MODEL: CompletionModel = {
  id: "mistral/devstral",
  object: "model",
  created: 0,
  owned_by: "mistral",
  name: "Devstral",
  context_window: 1000,
  max_tokens: 100,
  input: ["text"],
  reasoning: false,
  thinking_levels: [],
};

/** A completer that answers with its own name as the text and keeps what it was given. */
class FakeCompleter implements Completer {
  received: { request: CompletionRequest; signal: AbortSignal }[] = [];
  isClosed = false;

  constructor(readonly name: string) {}

  async complete(request: CompletionRequest, signal: AbortSignal): Promise<CompletionResult> {
    this.received.push({ request, signal });
    return {
      type: "completion",
      completion: {
        id: "completion-1",
        object: "chat.completion",
        created: 0,
        model: request.model,
        choices: [{ index: 0, message: { role: "assistant", content: this.name }, finish_reason: "stop" }],
        usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
      },
    };
  }

  close(): void {
    this.isClosed = true;
  }
}

class FakePi extends FakeCompleter implements CompletionBridge {
  constructor() {
    super("pi");
  }

  async models(): Promise<CompletionModel[]> {
    return [PI_MODEL];
  }

  async serves(model: string): Promise<boolean> {
    return model === PI_MODEL.id;
  }

  async redeemUsageReset(): Promise<"reset"> {
    return "reset";
  }

  async usage(options?: { refresh?: boolean }): Promise<UsageBody> {
    return { fetchedAt: options?.refresh ? "refreshed" : "cached", reports: [] };
  }
}

const requestFor = (model: unknown) => ({ model, messages: [] }) as unknown as CompletionRequest;

async function answeringCompleter(bridge: CompletionBridge, model: unknown): Promise<string | null | undefined> {
  const result = await bridge.complete(requestFor(model), new AbortController().signal);
  return result.type === "completion" ? result.completion.choices[0]?.message.content : undefined;
}

test.each([
  ["anthropic/claude-opus", "omp"],
  ["mistral/devstral", "pi"],
  ["openrouter/anthropic/claude-opus", "pi"],
  ["claude-opus", "pi"],
  ["anthropic", "pi"],
  ["", "pi"],
  [undefined, "pi"],
  [null, "pi"],
  [42, "pi"],
  [["anthropic/claude-opus"], "pi"],
])("with OMP, model %p goes to %s", async (model, expected) => {
  const bridge = routeCompletions({ pi: new FakePi(), omp: new FakeCompleter("omp") });
  expect(await answeringCompleter(bridge, model)).toBe(expected);
});

test.each(["anthropic/claude-opus", "mistral/devstral", "claude-opus"])("without OMP, model %p goes to Pi", async (model) => {
  expect(await answeringCompleter(routeCompletions({ pi: new FakePi() }), model)).toBe("pi");
});

test("the adapter gets the caller's own request and signal", async () => {
  const omp = new FakeCompleter("omp");
  const request = requestFor("anthropic/claude-opus");
  const { signal } = new AbortController();
  await routeCompletions({ pi: new FakePi(), omp }).complete(request, signal);
  expect(omp.received[0]?.request).toBe(request);
  expect(omp.received[0]?.signal).toBe(signal);
});

test("an OMP failure reaches the caller without a fallback to Pi", async () => {
  const pi = new FakePi();
  const failure = new CompletionError(429, "rate limited", { error: { message: "rate limited" } });
  const omp: Completer = { complete: () => Promise.reject(failure), close() {} };
  const completion = routeCompletions({ pi, omp }).complete(requestFor("anthropic/claude-opus"), new AbortController().signal);
  await expect(completion).rejects.toBe(failure);
  expect(pi.received).toEqual([]);
});

test("models, serves and usage are Pi's", async () => {
  const bridge = routeCompletions({ pi: new FakePi(), omp: new FakeCompleter("omp") });
  expect(await bridge.models()).toEqual([PI_MODEL]);
  expect(await bridge.serves(PI_MODEL.id)).toBe(true);
  expect(await bridge.serves("anthropic/claude-opus")).toBe(false);
  expect((await bridge.usage()).fetchedAt).toBe("cached");
  expect((await bridge.usage({ refresh: true })).fetchedAt).toBe("refreshed");
});

test("close closes both adapters", () => {
  const pi = new FakePi();
  const omp = new FakeCompleter("omp");
  routeCompletions({ pi, omp }).close();
  expect([pi.isClosed, omp.isClosed]).toEqual([true, true]);
});
