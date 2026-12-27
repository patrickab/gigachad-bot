// The quota of the Pi adapter over fake logins and a fake quota endpoint: payload mappings, reports, cache and failures.
import { describe, expect, test } from "bun:test";
import { createModels, fauxProvider, type Models } from "@earendil-works/pi-ai";
import { CompletionError } from "../../src/index";
import { createPiBridge } from "../../src/pi/index";
import { mapAnthropicResets, mapAnthropicUsage, mapMistralUsage } from "../../src/pi/usage";

const payload = {
  five_hour: { utilization: 12, resets_at: "2026-11-19T18:50:00.182073+00:00" },
  limits: [
    { kind: "session", group: "session", percent: 12, resets_at: "2026-11-19T18:50:00.182073+00:00", scope: null },
    { kind: "weekly_all", group: "weekly", percent: 77, resets_at: "2026-11-20T04:00:00+00:00", scope: null },
    { kind: "weekly_scoped", group: "weekly", percent: 97, resets_at: "2026-11-20T04:00:00+00:00", scope: { model: { display_name: "Fable" } } },
    { kind: "other", group: "monthly", percent: 1, resets_at: null },
  ],
};

// Mistral's /v1/billing/budget, as the Vibe CLI reads it: the Vibe budget's windows plus the API budget.
const budget = {
  vibe_budget: {
    usage_percentage: 5.04,
    initial_budget: 127.5,
    currency: "EUR",
    reset_at: "2027-01-01T00:00:00Z",
    payg_enabled: false,
    windows: [{ name: "month", counts_for: "customer", amount: 127.5, used: 6.43, usage_percentage: 5.04, resets_at: "2027-01-01T00:00:00Z" }],
  },
  api_budget: {
    usage_percentage: 100,
    initial_budget: 12.74,
    currency: "EUR",
    reset_at: "2027-01-01T00:00:00Z",
    payg_enabled: false,
    windows: [{ name: "month", counts_for: "customer", amount: 12.74, used: 12.74, usage_percentage: 100, resets_at: "2027-01-01T00:00:00Z" }],
  },
  merged: false,
};

// Test seam: tokenFor and the Mistral key both read getAuth; neither login touches the network.
const logins = (ids: string[]) =>
  ({
    getAuth: async (id: string) => {
      if (!ids.includes(id)) return undefined;
      return id === "anthropic" ? { source: "OAuth", auth: { apiKey: "token" } } : { auth: { apiKey: "mstrl-key" } };
    },
  }) as unknown as Models;

test("without a login no provider is reported and upstream is never called", async () => {
  const models = createModels();
  models.setProvider(fauxProvider({ provider: "anthropic" }).provider);
  let usageCalls = 0;
  const bridge = createPiBridge({
    models: async () => models,
    fetchJson: async () => {
      usageCalls++;
      return {};
    },
  });
  expect(await bridge.usage()).toEqual({ fetchedAt: expect.any(String), reports: [] });
  expect(usageCalls).toBe(0);
});

describe("payload mappings", () => {
  test("maps limits[] to 5h and 7d windows, model-scoped keeps its label", () => {
    expect(mapAnthropicUsage(payload)).toEqual([
      { window: "5h", usedPercent: 12, resetsAt: "2026-11-19T18:50:00.182Z" },
      { window: "7d", usedPercent: 77, resetsAt: "2026-11-20T04:00:00.000Z" },
      { window: "7d", label: "Fable", usedPercent: 97, resetsAt: "2026-11-20T04:00:00.000Z" },
    ]);
  });

  test("falls back to five_hour/seven_day without limits[]", () => {
    expect(mapAnthropicUsage({ five_hour: { utilization: 3, resets_at: null }, seven_day: null })).toEqual([
      { window: "5h", usedPercent: 3, resetsAt: null },
    ]);
  });

  test("maps a Vibe budget without windows from its top-level percentage, a missing budget is no limit", () => {
    expect(mapMistralUsage({ vibe_budget: { usage_percentage: 3.5, reset_at: "2026-12-24T09:00:00Z" } })).toEqual([
      { window: "month", usedPercent: 3.5, resetsAt: "2026-12-24T09:00:00.000Z" },
    ]);
    expect(mapMistralUsage({})).toEqual([]);
  });
});

describe("usage", () => {

  test("reports every configured provider, caches for 60 s, refreshes on request", async () => {
    const seen: { url: string; token: string }[] = [];
    const bridge = createPiBridge({
      models: async () => logins(["anthropic", "mistral"]),
      fetchJson: async (url, token) => {
        seen.push({ url, token });
        return url.includes("mistral") ? budget : payload;
      },
    });

    const body = await bridge.usage();
    expect(body.reports).toHaveLength(2);
    expect(body.reports[0]).toEqual({ provider: "anthropic", limits: expect.any(Array) });
    expect(body.reports[0]!.limits).toHaveLength(3);
    expect(body.reports[1]).toEqual({
      provider: "mistral",
      limits: [
        { window: "month", usedPercent: 5.04, resetsAt: "2027-01-01T00:00:00.000Z" },
        { window: "api", usedPercent: 100, resetsAt: "2027-01-01T00:00:00.000Z" },
      ],
    });
    expect(Number.isFinite(Date.parse(body.fetchedAt))).toBe(true);
    expect(seen.sort((a, b) => a.url.localeCompare(b.url))).toEqual([
      { url: "https://api.anthropic.com/api/oauth/usage?cedar_ember=1", token: "token" },
      { url: "https://api.mistral.ai/v1/billing/budget", token: "mstrl-key" },
    ]);

    await bridge.usage();
    expect(seen).toHaveLength(2); // the 60 s cache
    await bridge.usage({ refresh: true });
    expect(seen).toHaveLength(4); // refresh bypasses it
  });

  test("a provider whose endpoint refuses carries its error, the other still reports", async () => {
    const seen: string[] = [];
    const bridge = createPiBridge({
      models: async () => logins(["anthropic", "mistral"]),
      fetchJson: async (url) => {
        seen.push(url);
        if (url.includes("mistral")) throw Object.assign(new Error("HTTP 429"), { status: 429 });
        return payload;
      },
    });

    expect((await bridge.usage()).reports).toEqual([
      { provider: "anthropic", limits: expect.any(Array) },
      { provider: "mistral", error: { message: "HTTP 429", status: 429 } },
    ]);

    await bridge.usage();
    expect(seen).toHaveLength(2); // the failure is cached like a success, until the cache expires
  });

  test("a login that cannot be read is that provider's error, not a missing report", async () => {
    const models = {
      getAuth: async (id: string) => {
        if (id === "mistral") throw new Error("auth.json is locked");
        return undefined;
      },
    } as unknown as Models;
    const bridge = createPiBridge({ models: async () => models, fetchJson: async () => payload });

    expect((await bridge.usage()).reports).toEqual([
      { provider: "mistral", error: { message: "auth.json is locked", status: 502 } },
    ]);
  });

  test("a runtime that cannot start rejects with a CompletionError, cached like a success", async () => {
    let starts = 0;
    const bridge = createPiBridge({
      models: async () => {
        starts++;
        throw new Error("models.json is broken");
      },
    });

    const failure = await bridge.usage().catch((error: unknown) => error);
    expect(failure).toBeInstanceOf(CompletionError);
    expect(failure).toMatchObject({ status: 502, message: "models.json is broken" });
    await expect(bridge.usage()).rejects.toBe(failure);
    expect(starts).toBe(1);
  });
});

describe("banked resets", () => {
  const grant = { id: "launch-1", type: "full", clears: ["five_hour", "seven_day"], resets_left: 2, usable_now: true, paused: false, ends_at: "2027-03-01T00:00:00Z" };
  const eligible = (...grants: object[]) => ({ cedar_ember: { eligible: true, grants } });
  const now = Date.parse("2027-01-01T00:00:00Z");

  test("lists only the grants that can be redeemed now", () => {
    const spent = [{ resets_left: 0 }, { usable_now: false }, { paused: true }, { ends_at: "2026-01-01T00:00:00Z" }];
    expect(mapAnthropicResets(eligible(grant, ...spent.map((change) => ({ ...grant, ...change }))), now)).toEqual([
      { id: "launch-1", kind: "full", count: 2, endsAt: "2027-03-01T00:00:00.000Z" },
    ]);
    expect(mapAnthropicResets({ cedar_ember: { eligible: false, grants: [grant] } }, now)).toEqual([]);
    expect(mapAnthropicResets({}, now)).toEqual([]);
  });

  test("redeems for the login's organization and reads the usage anew", async () => {
    const posted: { url: string; body: unknown }[] = [];
    let reads = 0;
    const bridge = createPiBridge({
      models: async () => logins(["anthropic"]),
      fetchJson: async (url) => {
        if (url.includes("profile")) return { organization: { uuid: "org-1" } };
        reads++;
        return { ...payload, ...eligible(grant) };
      },
      postJson: async (url, _token, _headers, body) => {
        posted.push({ url, body });
        return { result: "reset" };
      },
    });
    await bridge.usage();
    expect(await bridge.redeemUsageReset({ grantId: "launch-1", requestId: "r1" })).toBe("reset");
    expect(posted).toEqual([{
      url: "https://api.anthropic.com/api/organizations/org-1/reset_rate_limits",
      body: { program: "cedar_ember", grant_id: "launch-1", request_id: "r1" },
    }]);
    await bridge.usage();
    expect(reads).toBe(2);
  });
});
