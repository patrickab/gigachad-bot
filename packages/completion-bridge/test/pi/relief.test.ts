// A call refused for its limit goes on: in the bridge's own completions and in an agent's Pi through the extension.
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { type AssistantMessage, createModels, type FauxProviderHandle, fauxAssistantMessage, fauxProvider, isRetryableAssistantError } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import type { ClaudeCredits, KeySpend, Relief } from "../../src/index";
import apiCreditsExtension from "../../src/pi/apiCreditsExtension";
import { createPiBridge } from "../../src/pi/index";
import { createRelief, isCreditGone } from "../../src/pi/relief";
import { streamOptions } from "../../src/pi/request";

const LIMIT = "429 This request would exceed your account's rate limit";
const CREDIT_GONE = "400 Your credit balance is too low to access the Anthropic API";
type Answer = ReturnType<typeof fauxAssistantMessage> | Error;
const KEY_REJECTED = '401 {"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}';
const SAVED_AT = "2026-12-28T10:00:00.123456Z";
const inTwoMinutes = () => new Date(Date.now() + 120_000).toISOString();

describe("the bridge's completions", () => {
  let faux: FauxProviderHandle;
  let keys: (string | undefined)[];
  let spends: KeySpend[];

  function complete(relief: Relief, stream: boolean) {
    const models = createModels();
    models.setProvider(faux.provider);
    const claudeCredits: ClaudeCredits = { relieve: async () => relief, hasCredit: async () => relief.key !== undefined, spent: async (spend) => void spends.push(spend) };
    const bridge = createPiBridge({ models: async () => models, claudeCredits });
    const request = { model: "anthropic/claude-test", messages: [{ role: "user" as const, content: "hi" }], stream };
    return bridge.complete(request, new AbortController().signal);
  }

  function answerWith(...answers: Answer[]): void {
    faux.setResponses(
      answers.map((answer) => (_context, options) => {
        keys.push((options as { apiKey?: string } | undefined)?.apiKey);
        if (answer instanceof Error) throw answer; // refused before the first event, as a provider does
        return answer;
      }),
    );
  }

  beforeEach(() => {
    faux = fauxProvider({ provider: "anthropic", models: [{ id: "claude-test" }] });
    keys = [];
    spends = [];
  });

  test.each([true, false])("are repeated with the API key, whose cost is reported (stream: %p)", async (stream) => {
    answerWith(new Error(LIMIT), fauxAssistantMessage("paid"));
    const result = await complete({ account: "a", key: "key-of-a", keySavedAt: SAVED_AT, until: inTwoMinutes() }, stream);
    const text = result.type === "stream" ? JSON.stringify(await Array.fromAsync(result.chunks)) : JSON.stringify(result.completion);
    expect(text).toContain("paid");
    expect(keys[1]).toBe("key-of-a");
    expect(spends).toEqual([{ account: "a", keySavedAt: SAVED_AT, usd: expect.any(Number), isRefused: false }]);
  });

  test("are repeated on the login after an account switch", async () => {
    answerWith(new Error(LIMIT), fauxAssistantMessage("other account"));
    expect((await complete({}, false)).type).toBe("completion");
    expect(keys[1]).toBe(keys[0]);
    expect(spends).toEqual([]);
  });

  test("stop once the credits are gone, which is reported", async () => {
    answerWith(new Error(LIMIT), new Error(CREDIT_GONE));
    await expect(complete({ account: "a", key: "key-of-a", keySavedAt: SAVED_AT, until: inTwoMinutes() }, false)).rejects.toThrow("credit balance");
    expect(spends).toEqual([{ account: "a", keySavedAt: SAVED_AT, usd: 0, isRefused: true }]);
  });

  test.each([CREDIT_GONE, KEY_REJECTED])("move on to the next key only once the refused one is reported: %s", async (refusal) => {
    answerWith(new Error(LIMIT), new Error(refusal), fauxAssistantMessage("paid by b"));
    const models = createModels();
    models.setProvider(faux.provider);
    const claudeCredits: ClaudeCredits = {
      relieve: async () => {
        const account = spends.some(({ isRefused }) => isRefused) ? "b" : "a";
        return { account, key: `key-of-${account}`, keySavedAt: SAVED_AT, until: inTwoMinutes() };
      },
      hasCredit: async () => true,
      spent: async (spend) => {
        await Bun.sleep(20);
        spends.push(spend);
      },
    };
    const bridge = createPiBridge({ models: async () => models, claudeCredits });
    const request = { model: "anthropic/claude-test", messages: [{ role: "user" as const, content: "hi" }], stream: false };
    expect(JSON.stringify(await bridge.complete(request, new AbortController().signal))).toContain("paid by b");
    expect(keys.slice(1)).toEqual(["key-of-a", "key-of-b"]);
  });

  test.each([true, false])("go back to the login once when no other key is named (login has room: %p)", async (hasRoom) => {
    answerWith(new Error(LIMIT), new Error(CREDIT_GONE), hasRoom ? fauxAssistantMessage("on the login") : new Error(LIMIT));
    const models = createModels();
    models.setProvider(faux.provider);
    const claudeCredits: ClaudeCredits = {
      relieve: async () => (spends.length ? {} : { account: "a", key: "key-of-a", keySavedAt: SAVED_AT, until: inTwoMinutes() }),
      hasCredit: async () => false,
      spent: async (spend) => void spends.push(spend),
    };
    const bridge = createPiBridge({ models: async () => models, claudeCredits });
    const request = { model: "anthropic/claude-test", messages: [{ role: "user" as const, content: "hi" }], stream: false };
    const completion = bridge.complete(request, new AbortController().signal);
    if (hasRoom) expect(JSON.stringify(await completion)).toContain("on the login");
    else await expect(completion).rejects.toThrow("rate limit");
    expect(keys).toEqual([keys[0], "key-of-a", keys[0]]);
  });

  test("are not repeated for another failure", async () => {
    answerWith(new Error("400 bad request"));
    await expect(complete({ account: "a", key: "key-of-a" }, false)).rejects.toThrow("bad request");
    expect(keys).toHaveLength(1);
  });
});

test.each([
  [CREDIT_GONE, true],
  ["400 You have reached your specified API usage limits. You will regain access on 2027-02-01 at 00:00 UTC.", true],
  ["400 You have reached your specified workspace API usage limits. You will regain access on 2027-02-01 at 00:00 UTC.", true],
  ["429 You have reached your API usage limits: your organization has crossed its monthly API usage threshold", true],
  [LIMIT, false],
])("whether credit is gone is read from Anthropic's text: %s", (text, isGone) => {
  expect(isCreditGone(text)).toBe(isGone);
});

describe("Mistral's relief", () => {
  const relieve = (vibe: number, api: number) =>
    createRelief(async () => ({
      provider: "mistral",
      limits: [
        { window: "month", usedPercent: vibe, resetsAt: null },
        { window: "api", usedPercent: api, resetsAt: null },
      ],
    })).relieve("mistral");

  test("is the API budget only once Vibe is used up and while budget is left", async () => {
    expect(await relieve(100, 40)).toEqual({ isApiBudget: true, until: expect.any(String) });
    expect(await relieve(99, 40)).toBeUndefined();
    expect(await relieve(100, 100)).toBeUndefined();
  });

  test("reads Mistral's quota alone, once for a burst of refused calls", async () => {
    const read: string[] = [];
    const models = createModels();
    models.setProvider(fauxProvider({ provider: "mistral", models: [{ id: "m" }] }).provider);
    const bridge = createPiBridge({ models: async () => models, fetchJson: async (url) => (read.push(url), {}) });
    await Promise.all([bridge.relieve("mistral"), bridge.relieve("mistral"), bridge.hasCredit("mistral")]);
    expect(read.filter((url) => url.includes("anthropic"))).toEqual([]);
    expect(read.length).toBeLessThanOrEqual(1);
  });

  test("drops the mark that bills a call to Vibe", () => {
    const model = { provider: "mistral", reasoning: false } as Parameters<typeof streamOptions>[1];
    const request = { model: "mistral/m", messages: [] };
    const { signal } = new AbortController();
    expect(streamOptions(request, model, signal).onPayload).toBeDefined();
    expect(streamOptions(request, model, signal, { isApiBudget: true }).onPayload).toBeUndefined();
  });
});

describe("the extension of an agent's Pi", () => {
  type Handler = (event: object, ctx: object) => unknown;
  const saved = { url: process.env.PI_GATEWAY_URL, token: process.env.PI_GATEWAY_TOKEN };
  let handlers: Map<string, Handler>;
  let posts: { path: string; auth: string | null; body: unknown }[];
  let relief: Relief;
  let storedKeys: Map<string, string>;
  let isStoreFailing: boolean;
  let genaiHost: ReturnType<typeof Bun.serve>;

  const fire = (type: string, event: object, provider = "anthropic") =>
    handlers.get(type)?.(event, {
      model: { provider },
      modelRegistry: {
        runtime: {
          setRuntimeApiKey: async (id: string, key: string) => {
            storedKeys.set(id, key);
            if (isStoreFailing) throw new Error("not synchronized");
          },
          removeRuntimeApiKey: async (id: string) => void storedKeys.delete(id),
        },
      },
    });
  const ended = (usd: number, errorMessage?: string) =>
    fire("message_end", { message: { role: "assistant", usage: { cost: { total: usd } }, errorMessage } });

  beforeEach(() => {
    handlers = new Map();
    posts = [];
    storedKeys = new Map();
    isStoreFailing = false;
    genaiHost = Bun.serve({
      port: 0,
      async fetch(request) {
        const path = new URL(request.url).pathname;
        posts.push({ path, auth: request.headers.get("authorization"), body: await request.json() });
        return path === "/v1/relief" ? Response.json(relief) : new Response(null, { status: 204 });
      },
    });
    process.env.PI_GATEWAY_URL = `http://127.0.0.1:${genaiHost.port}/v1`;
    process.env.PI_GATEWAY_TOKEN = "gateway-token";
    apiCreditsExtension({ on: (type: string, handler: Handler) => void handlers.set(type, handler) } as unknown as ExtensionAPI);
  });

  afterEach(async () => {
    await genaiHost.stop(true);
    for (const [name, value] of [["PI_GATEWAY_URL", saved.url], ["PI_GATEWAY_TOKEN", saved.token]] as const) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
  });

  test("puts the key in before Pi's repeat, reports its cost and takes it out once its time is over", async () => {
    relief = { account: "a", key: "key-of-a", keySavedAt: SAVED_AT, until: new Date(Date.now() + 150).toISOString() };
    await fire("context", {});
    await fire("after_provider_response", { status: 429 });
    expect(storedKeys.get("anthropic")).toBe("key-of-a");
    await ended(0, LIMIT);
    expect(posts.map(({ path }) => path)).toEqual(["/v1/relief"]);

    await fire("context", {});
    await ended(0.25);
    expect(posts[1]).toEqual({ path: "/v1/spend", auth: "Bearer gateway-token", body: { account: "a", keySavedAt: SAVED_AT, usd: 0.25, isRefused: false } });

    await Bun.sleep(160);
    await fire("context", {});
    expect(storedKeys.size).toBe(0);
    await ended(0.25);
    expect(posts).toHaveLength(2);
  });

  test("takes the key out before a reload", async () => {
    relief = { account: "a", key: "key-of-a", keySavedAt: SAVED_AT, until: inTwoMinutes() };
    await fire("after_provider_response", { status: 429 });
    await fire("session_shutdown", {});
    expect(storedKeys.size).toBe(0);
  });

  test("takes out and reports a key that Pi stored although it failed", async () => {
    relief = { account: "a", key: "key-of-a", keySavedAt: SAVED_AT, until: new Date(Date.now() + 150).toISOString() };
    isStoreFailing = true;
    await fire("after_provider_response", { status: 429 });
    await fire("context", {});
    await ended(0.25);
    expect(posts[1]?.body).toEqual({ account: "a", keySavedAt: SAVED_AT, usd: 0.25, isRefused: false });
    await Bun.sleep(160);
    await fire("context", {});
    expect(storedKeys.size).toBe(0);
  });

  test.each([CREDIT_GONE, KEY_REJECTED])("reports a refused key and goes back to the login: %s", async (refusal) => {
    relief = { account: "a", key: "key-of-a", keySavedAt: SAVED_AT, until: inTwoMinutes() };
    await fire("after_provider_response", { status: 429 });
    await fire("context", {});
    const replaced = (await ended(0, refusal)) as { message: AssistantMessage };
    // Pi repeats it, and that call asks for the next key
    expect(isRetryableAssistantError({ ...replaced.message, stopReason: "error" })).toBe(true);
    expect(posts[1]?.body).toEqual({ account: "a", keySavedAt: SAVED_AT, usd: 0, isRefused: true });
    expect(storedKeys.size).toBe(0);
  });

  test("leaves the login alone after an account switch and for other failures", async () => {
    relief = {};
    await fire("after_provider_response", { status: 429 });
    await fire("after_provider_response", { status: 500 });
    expect(posts).toHaveLength(1);
    expect(storedKeys.size).toBe(0);
  });

  test("moves Mistral calls from Vibe to the API budget", async () => {
    const payload = { model: "m", metadata: { call_source: "vibe_code" } };
    relief = { isApiBudget: true, until: inTwoMinutes() };
    expect(fire("before_provider_request", { payload }, "mistral")).toBeUndefined();
    await fire("after_provider_response", { status: 429 }, "mistral");
    expect(fire("before_provider_request", { payload }, "mistral")).toEqual({ model: "m" });
  });
});
