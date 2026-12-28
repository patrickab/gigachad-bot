import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Server } from "bun";
import type { CompletionBridge, CompletionResult } from "../../src/index";
import { createPiBridge, renewLogin } from "../../src/pi/index";

type HttpServer = Server<undefined>;

const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
let scratch: string;
let agentDir: string;
let bridge: CompletionBridge;
let ollama: HttpServer;
let upstreamModels: string[];

function fakeOllama(): HttpServer {
  return Bun.serve({
    port: 0,
    async fetch(request) {
      const body = (await request.json()) as { model: string };
      upstreamModels.push(body.model);
      const chunk = (delta: object, finish: string | null) =>
        `data: ${JSON.stringify({ id: "c1", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
      const usage = `data: ${JSON.stringify({ id: "c1", object: "chat.completion.chunk", model: body.model, choices: [], usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 } })}\n\n`;
      const sse = chunk({ role: "assistant", content: "hello from " }, null) + chunk({ content: body.model }, "stop") + usage + "data: [DONE]\n\n";
      return new Response(sse, { headers: { "content-type": "text/event-stream" } });
    },
  });
}

// One rename, as the backend's sync does
async function writeModelsJson(...ids: string[]): Promise<void> {
  const provider = {
    baseUrl: `http://127.0.0.1:${ollama.port}/v1`,
    api: "openai-completions",
    apiKey: "ollama",
    models: ids.map((id) => ({ id, input: ["text"], reasoning: false, contextWindow: 8192 })),
  };
  const staging = join(agentDir, ".models.json.tmp");
  await writeFile(staging, JSON.stringify({ providers: { ollama: provider } }));
  await rename(staging, join(agentDir, "models.json"));
}

async function writeModelsStore(id: string): Promise<void> {
  const model = { id, name: id, api: "anthropic-messages", provider: "anthropic", baseUrl: "https://api.anthropic.com", reasoning: false, input: ["text"], cost: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0 }, contextWindow: 200000, maxTokens: 8192, type: "chat" };
  const entry = { models: [model], lastModified: Date.now(), etag: "test", checkedAt: Date.now() };
  const staging = join(agentDir, ".models-store.json.tmp");
  await writeFile(staging, JSON.stringify({ anthropic: entry }));
  await rename(staging, join(agentDir, "models-store.json"));
}

function complete(model: string): Promise<CompletionResult> {
  return bridge.complete({ model, messages: [{ role: "user", content: "hi" }] }, new AbortController().signal);
}

async function listedIds(): Promise<string[]> {
  return (await bridge.models()).map((model) => model.id);
}

async function ollamaIds(): Promise<string[]> {
  return (await listedIds()).filter((id) => id.startsWith("ollama/"));
}

beforeAll(async () => {
  scratch = await mkdtemp(join(tmpdir(), "completion-bridge-runtime-"));
  ollama = fakeOllama();
});

beforeEach(async () => {
  agentDir = join(scratch, crypto.randomUUID());
  await mkdir(agentDir, { recursive: true });
  process.env.PI_CODING_AGENT_DIR = agentDir;
  upstreamModels = [];
  bridge = createPiBridge();
});

afterAll(async () => {
  ollama.stop(true);
  await rm(scratch, { recursive: true, force: true });
  if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
});

describe("models.json custom provider", () => {
  test("is listed and served through the bridge", async () => {
    await writeModelsJson("qwen3:0.6b");
    expect(await ollamaIds()).toEqual(["ollama/qwen3:0.6b"]);

    const result = await complete("ollama/qwen3:0.6b");
    if (result.type !== "completion") throw new Error(`expected a completion, got a ${result.type}`);
    expect(result.completion.model).toBe("ollama/qwen3:0.6b");
    expect(result.completion.choices[0]!.message.content).toBe("hello from qwen3:0.6b");
    expect(upstreamModels).toEqual(["qwen3:0.6b"]);
  });

  test("changes show up without a restart", async () => {
    await writeModelsJson("qwen3:0.6b");
    expect(await ollamaIds()).toEqual(["ollama/qwen3:0.6b"]);

    await writeModelsJson("qwen3:0.6b", "llava:7b");
    expect(await ollamaIds()).toEqual(["ollama/qwen3:0.6b", "ollama/llava:7b"]);

    await writeModelsJson("llava:7b");
    expect(await ollamaIds()).toEqual(["ollama/llava:7b"]);
    await expect(complete("ollama/qwen3:0.6b")).rejects.toMatchObject({ status: 404 });
  });

  test("a models.json created after the start is picked up", async () => {
    expect(await ollamaIds()).toEqual([]);
    await writeModelsJson("qwen3:0.6b");
    expect(await ollamaIds()).toEqual(["ollama/qwen3:0.6b"]);
  });

  test.each([
    { flaw: "cut off", content: '{"providers": {"ollama": {' },
    { flaw: "of another shape", content: '{"providers": {"ollama": {"models": "qwen3:0.6b"}}}' },
  ])("a models.json $flaw after a good load keeps the models until it is valid again", async ({ content }) => {
    await writeModelsJson("qwen3:0.6b");
    expect(await ollamaIds()).toEqual(["ollama/qwen3:0.6b"]);

    await writeFile(join(agentDir, "models.json"), content);
    expect(await ollamaIds()).toEqual(["ollama/qwen3:0.6b"]);
    expect(await complete("ollama/qwen3:0.6b")).toMatchObject({ type: "completion" });

    await writeModelsJson("llava:7b");
    expect(await ollamaIds()).toEqual(["ollama/llava:7b"]);
  });
});

describe("Vibe plan's model list", () => {
  const planPath = () => join(agentDir, "vibe-plan-models.json");
  const idsOf = async (provider: string) => (await listedIds()).filter((id) => id.startsWith(`${provider}/`));

  beforeEach(() => {
    process.env.MISTRAL_API_KEY = "test-key";
    process.env.ANTHROPIC_API_KEY = "test-key";
  });
  afterEach(() => {
    delete process.env.MISTRAL_API_KEY;
    delete process.env.ANTHROPIC_API_KEY;
  });

  test("limits the listed Mistral models to those on the plan", async () => {
    const [planModel, ...otherModels] = await idsOf("mistral");
    expect(otherModels).not.toEqual([]);
    await writeFile(planPath(), JSON.stringify([planModel!.slice("mistral/".length)]));
    expect(await idsOf("mistral")).toEqual([planModel!]);
  });

  test.each([
    { flaw: "cut off", damage: () => writeFile(planPath(), '["mistral-') },
    { flaw: "no list of ids", damage: () => writeFile(planPath(), '{"models": []}') },
    { flaw: "unreadable", damage: () => mkdir(planPath()) },
  ])("a plan list that is $flaw takes every Mistral model and no other", async ({ damage }) => {
    const [mistralModel] = await idsOf("mistral");
    const anthropicModels = await idsOf("anthropic");
    expect(await bridge.serves(mistralModel!)).toBe(true);
    await damage();

    expect(await idsOf("mistral")).toEqual([]);
    expect(await bridge.serves(mistralModel!)).toBe(false);
    await expect(complete(mistralModel!)).rejects.toMatchObject({ status: 404 });
    expect(await idsOf("anthropic")).toEqual(anthropicModels);
    expect(await bridge.serves(anthropicModels[0]!)).toBe(true);
  });
});

describe("Pi's catalog store", () => {
  test("a model Pi's catalog refresh adds after the start shows up without a restart", async () => {
    process.env.ANTHROPIC_API_KEY = "test-key";
    try {
      expect(await listedIds()).not.toContain("anthropic/claude-test-model");
      await writeModelsStore("claude-test-model");
      expect(await listedIds()).toContain("anthropic/claude-test-model");
    } finally {
      delete process.env.ANTHROPIC_API_KEY;
    }
  });
});

describe("switching the Claude account", () => {
  const realFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = realFetch;
  });

  test("bills the next completion to the login auth.json holds then", async () => {
    const authPath = join(agentDir, "auth.json");
    const hold = (access: string) =>
      writeFile(authPath, JSON.stringify({ anthropic: { type: "oauth", access, refresh: "r", expires: Date.now() + 3_600_000 } }));
    const sent: (string | null)[] = [];
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      sent.push(new Request(input, init).headers.get("authorization"));
      return Response.json({ type: "error", error: { type: "invalid_request_error", message: "stop here" } }, { status: 400 });
    }) as unknown as typeof fetch;

    await hold("sk-ant-oat-first");
    const [model] = (await listedIds()).filter((id) => id.startsWith("anthropic/"));
    await expect(complete(model!)).rejects.toMatchObject({ status: 400 });
    await hold("sk-ant-oat-second");
    await expect(complete(model!)).rejects.toMatchObject({ status: 400 });

    expect(sent).toEqual(["Bearer sk-ant-oat-first", "Bearer sk-ant-oat-second"]);
  });
});

describe("renewLogin", () => {
  const realFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = realFetch;
  });

  test("renews a login that ends within the asked validity, keeps the new refresh token, and leaves a longer one alone", async () => {
    const authPath = join(agentDir, "auth.json");
    const endsIn = (minutes: number) => Date.now() + minutes * 60_000;
    const other = { type: "api_key", key: "stays" };
    const login = { type: "oauth", access: "sk-ant-oat-old", refresh: "refresh-old", expires: endsIn(40) };
    await writeFile(authPath, JSON.stringify({ anthropic: login, mistral: other }));
    let requests = 0;
    globalThis.fetch = (async () => {
      requests++;
      return Response.json({ access_token: "sk-ant-oat-new", refresh_token: "refresh-new", expires_in: 28_800 });
    }) as unknown as typeof fetch;

    await renewLogin("anthropic", 60 * 60_000);
    await renewLogin("anthropic", 60 * 60_000);

    expect(requests).toBe(1);
    const stored = await Bun.file(authPath).json();
    expect(stored).toMatchObject({ anthropic: { access: "sk-ant-oat-new", refresh: "refresh-new" }, mistral: other });
  });
});
