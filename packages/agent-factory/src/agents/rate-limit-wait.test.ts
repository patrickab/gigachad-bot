/** Until when an agent waits after a rate limit (`rate-limit-wait.ts`): the resets it waits for and its fallback, with a stubbed quota answer. */
import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { playQuota, until } from "../base/base-test-kit.ts";
import { useCoreFixture } from "../task/core-test-kit.ts";
import { GENAI_HOST_URLS, RATE_LIMIT_RETRIES, rateLimitWait, waitForQuota, waitUnlessCancelled } from "./rate-limit-wait.ts";

useCoreFixture();

const MODEL = "anthropic/claude-opus-5-6";
const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;
const inHours = (hours: number) => new Date(Date.now() + hours * HOUR_MS).toISOString();
const usedUp = (window: string, hours: number, label?: string) => ({ window, usedPercent: 100, resetsAt: inHours(hours), ...(label === undefined ? {} : { label }) });
const quota = (...limits: object[]) => ({ reports: [{ provider: "anthropic", limits }] });

let fetched: ReturnType<typeof playQuota> | undefined;
afterEach(() => fetched?.mockRestore());

/** The minutes until the wait ends, its random spread left out. */
async function waitMinutes(model = MODEL, retriesUsed = 0): Promise<{ minutes: number; isForReset: boolean; retriesUsed: number } | null> {
  const spread = spyOn(Math, "random").mockReturnValue(0);
  try {
    const wait = await rateLimitWait(model, retriesUsed);
    return wait && { minutes: Math.round((wait.until.getTime() - Date.now()) / MINUTE_MS), isForReset: wait.isForReset, retriesUsed: wait.retriesUsed };
  } finally {
    spread.mockRestore();
  }
}

describe("rateLimitWait", () => {
  beforeEach(() => {
    delete process.env.FACTORY_RATE_LIMIT_WAIT_MS;
  });

  const resets: [name: string, limits: object[], hours: number][] = [
    ["an account-wide limit", [usedUp("5h", 3)], 3],
    ["the used-up 5h limit, not the 7d one at 40 %", [usedUp("5h", 3), { window: "7d", usedPercent: 40, resetsAt: inHours(90) }], 3],
    ["the latest of several used-up limits", [usedUp("5h", 3), usedUp("7d", 50), usedUp("7d", 20, "Opus")], 50],
    ["a limit of the run's model", [usedUp("7d", 50, "Opus")], 50],
    ["a limit of the run's model and version", [usedUp("7d", 50, "Claude Opus 5.6")], 50],
    ["the account's limit, not another model's", [usedUp("5h", 3), usedUp("7d", 50, "Fable")], 3],
  ];
  for (const [name, limits, hours] of resets) {
    test(`waits for the reset of ${name} and uses up no retry`, async () => {
      fetched = playQuota(quota(...limits));
      expect(await waitMinutes(MODEL, RATE_LIMIT_RETRIES)).toEqual({ minutes: hours * 60, isForReset: true, retriesUsed: RATE_LIMIT_RETRIES });
    });
  }

  const fallbacks: [name: string, answer: object | Error, model?: string][] = [
    ["genai-host is down", new Error("connection refused")],
    ["the provider's report is an error", { reports: [{ provider: "anthropic", error: { message: "overloaded", status: 429 } }] }],
    ["the answer has another shape", { error: "?" }],
    ["no limit is used up", quota({ window: "7d", usedPercent: 99, resetsAt: inHours(90) })],
    ["only another model's limit is used up", quota(usedUp("7d", 50, "Fable"))],
    ["only another version's limit is used up", quota(usedUp("7d", 50, "Opus 5.5"))],
    ["the used-up limit names no reset", quota({ window: "5h", usedPercent: 100, resetsAt: null })],
    ["the reset is past", quota(usedUp("5h", -1))],
    ["the provider has no report", quota(usedUp("5h", 3)), "openai/gpt"],
    ["only the pay-as-you-go budget is used up", { reports: [{ provider: "mistral", limits: [usedUp("api", 90)] }] }, "mistral/large"],
  ];
  for (const [name, answer, model] of fallbacks) {
    test(`waits as long as the retry says, up to the last retry, when ${name}`, async () => {
      fetched = playQuota(answer);
      expect(await waitMinutes(model, 0)).toEqual({ minutes: 1, isForReset: false, retriesUsed: 1 });
      expect(await waitMinutes(model, RATE_LIMIT_RETRIES - 1)).toEqual({ minutes: 16, isForReset: false, retriesUsed: RATE_LIMIT_RETRIES });
      expect(await waitMinutes(model, RATE_LIMIT_RETRIES)).toBeNull();
    });
  }

  test("a reset a moment ahead still waits a minute", async () => {
    fetched = playQuota(quota(usedUp("5h", 1 / 3600)));
    expect(await waitMinutes()).toEqual({ minutes: 1, isForReset: true, retriesUsed: 0 });
  });

  test("a wait for a reset ends once another account has quota", async () => {
    process.env.FACTORY_RATE_LIMIT_WAIT_MS = "10";
    fetched = playQuota(quota(usedUp("7d", 50)));
    const wait = (await rateLimitWait(MODEL, 0))!;
    let hasEnded = false;
    const sleep = waitForQuota(wait, MODEL, () => false).then((hasWaited) => ((hasEnded = true), hasWaited));
    const readsBefore = fetched.mock.calls.length;
    await until(() => fetched!.mock.calls.length >= readsBefore + 2);
    expect(hasEnded).toBe(false);

    fetched.mockRestore();
    fetched = playQuota(quota({ window: "7d", usedPercent: 4, resetsAt: inHours(90) }));
    expect(await sleep).toBe(true);
  });

  test("a wait for a reset ends once paid credit takes over", async () => {
    process.env.FACTORY_RATE_LIMIT_WAIT_MS = "10";
    fetched = playQuota(quota(usedUp("7d", 50)), true);
    const wait = (await rateLimitWait(MODEL, 0))!;
    expect(await waitForQuota(wait, MODEL, () => false)).toBe(true);
    expect(fetched.mock.calls.map(([input]) => String(input)).at(-1)).toEndWith("/usage/credit?provider=anthropic");
  });

  test("a cancel ends the wait", async () => {
    let isCancelled = false;
    const wait = waitUnlessCancelled(new Date(Date.now() + HOUR_MS), () => isCancelled);
    isCancelled = true;
    expect(await wait).toBe(false);
  });

  test("an address that hangs leaves the next one its own time", async () => {
    const resetsAt = inHours(3);
    fetched = playQuota(new Error("unused"));
    const signals: (AbortSignal | null | undefined)[] = [];
    const play = async (...[, init]: Parameters<typeof fetch>): Promise<Response> => {
      signals.push(init?.signal);
      if (signals.length === 1) throw new Error("timed out");
      return Response.json(quota({ window: "5h", usedPercent: 100, resetsAt }));
    };
    fetched.mockImplementation(play as typeof fetch);
    const configuredUrl = process.env.GIGACHAD_GENAI_HOST_URL;
    delete process.env.GIGACHAD_GENAI_HOST_URL;
    try {
      expect(await waitMinutes()).toMatchObject({ minutes: 180, isForReset: true });
    } finally {
      if (configuredUrl !== undefined) process.env.GIGACHAD_GENAI_HOST_URL = configuredUrl;
    }
    expect(signals).toHaveLength(2);
    expect(signals[1]).not.toBe(signals[0]);
  });

  test("the addresses are genai-host's in deploy/addresses.json", () => {
    const addresses = JSON.parse(readFileSync(join(import.meta.dir, "../../../../deploy/addresses.json"), "utf8"));
    const urls = [addresses.production, addresses.development].map(({ genaiHost }) => `http://${genaiHost.host}:${genaiHost.port}`);
    expect(GENAI_HOST_URLS).toEqual(urls);
  });
});
