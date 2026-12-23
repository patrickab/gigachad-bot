// The subscription quota of every configured provider, cached 60 s per `createUsage`.
// - Consumes Pi's logins through `Models.getAuth` (Anthropic's OAuth subscription, Mistral's API key),
//   `pi-usage-meters`' `tokenFor`/`getJson`, Anthropic's undocumented `GET /api/oauth/usage` and
//   Mistral's `GET /v1/billing/budget` (the address the Vibe CLI reads for its usage footer).
// - Provides `createUsage`: a provider without a credential has no report, one whose quota endpoint refuses carries
//   `error` instead; it rejects only when no provider can be read.
// The reference carries the module's types to consumers that compile this file through the package's exports.
/// <reference path="./pi-usage-meters.d.ts" />
import type { Models } from "@earendil-works/pi-ai";
import { getJson, tokenFor } from "pi-usage-meters/extensions/core.js";
import { CompletionError, type UsageBody, type UsageLimit, type UsageReport, type UsageWindow } from "../contract";

const ANTHROPIC_USAGE_URL = "https://api.anthropic.com/api/oauth/usage";
const MISTRAL_BUDGET_URL = "https://api.mistral.ai/v1/billing/budget";
const CACHE_MS = 60_000;

const USAGE_WINDOWS: readonly UsageWindow[] = ["5h", "7d", "week", "month", "api"];

export type FetchJson = (url: string, token: string, headers: Record<string, string>) => Promise<unknown>;

/** `value` when it is a plain JSON object, else an empty one. */
function asRecord(value: unknown): Record<string, unknown> {
  const isRecord = typeof value === "object" && value !== null && !Array.isArray(value);
  return isRecord ? (value as Record<string, unknown>) : {};
}

function isoOrNull(value: unknown): string | null {
  const ms = typeof value === "string" ? Date.parse(value) : NaN;
  return Number.isFinite(ms) ? new Date(ms).toISOString() : null;
}

function limitOf(window: UsageWindow, percent: unknown, resetsAt: unknown, label?: unknown): UsageLimit | undefined {
  if (typeof percent !== "number" || !Number.isFinite(percent)) return undefined;
  return { window, ...(typeof label === "string" && label ? { label } : {}), usedPercent: percent, resetsAt: isoOrNull(resetsAt) };
}

/** Map Anthropic's usage payload: `limits[]` session -> 5h, weekly -> 7d (model-scoped keeps its model label). */
export function mapAnthropicUsage(payload: unknown): UsageLimit[] {
  const usage = asRecord(payload);
  if (Array.isArray(usage.limits)) {
    return usage.limits.flatMap((entry) => {
      const limit = asRecord(entry);
      const window = limit.group === "session" ? "5h" : limit.group === "weekly" ? "7d" : undefined;
      const label = asRecord(asRecord(asRecord(limit.scope).model)).display_name;
      return (window && limitOf(window, limit.percent, limit.resets_at, label)) || [];
    });
  }
  // Older payloads without limits[]: the fixed five_hour / seven_day windows.
  const fiveHour = asRecord(usage.five_hour);
  const sevenDay = asRecord(usage.seven_day);
  return [
    limitOf("5h", fiveHour.utilization, fiveHour.resets_at),
    limitOf("7d", sevenDay.utilization, sevenDay.resets_at),
  ].filter((limit) => limit !== undefined);
}

function usageWindow(value: unknown): UsageWindow | undefined {
  return USAGE_WINDOWS.find((window) => window === value);
}

/**
 * Map Mistral's budget payload: the Vibe Code budget's own windows keep their names (month, week, 5h; the
 * top-level percentage is the month fallback), the pay-as-you-go API budget is one `api` window. The two are
 * independent allowances: requests with `call_source: "vibe_code"` draw on Vibe only, so the Vibe windows lead.
 */
export function mapMistralUsage(payload: unknown): UsageLimit[] {
  const budget = asRecord(payload);
  const vibe = asRecord(budget.vibe_budget);
  const limits: UsageLimit[] = [];
  const windows = Array.isArray(vibe.windows) ? vibe.windows.map((entry) => asRecord(entry)) : [];
  for (const window of windows) {
    const id = usageWindow(window.name);
    const limit = id && limitOf(id, window.usage_percentage, window.resets_at);
    if (limit) limits.push(limit);
  }
  if (!limits.length) {
    const fallback = limitOf("month", vibe.usage_percentage, vibe.reset_at);
    if (fallback) limits.push(fallback);
  }
  const apiLimit = limitOf("api", asRecord(budget.api_budget).usage_percentage, asRecord(budget.api_budget).reset_at);
  if (apiLimit) limits.push(apiLimit);
  return limits;
}

/** The status a failed fetch keeps: the provider's own (e.g. 429), else 502. */
function failureStatus(error: unknown): number {
  const status = error && typeof error === "object" && "status" in error ? error.status : undefined;
  return typeof status === "number" && status >= 400 ? status : 502;
}

const failureMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));

function errorOf(error: unknown): UsageReport["error"] {
  return { message: failureMessage(error), status: failureStatus(error) };
}

/**
 * Anthropic's report: undefined without an OAuth subscription login. A login that cannot be read or an endpoint
 * that refuses is the error report, so the backend can serve its last good one meanwhile.
 */
async function anthropicReport(models: Models, fetchJson: FetchJson): Promise<UsageReport | undefined> {
  try {
    const token = await tokenFor({ modelRegistry: { getProviderAuth: (id) => models.getAuth(id) } }, "anthropic");
    if (!token) return undefined;
    const payload = await fetchJson(ANTHROPIC_USAGE_URL, token, { "anthropic-beta": "oauth-2025-04-20" });
    return { provider: "anthropic", limits: mapAnthropicUsage(payload) };
  } catch (error) {
    return { provider: "anthropic", error: errorOf(error) };
  }
}

/** Mistral's report: undefined without an API key, the error report as for Anthropic. */
async function mistralReport(models: Models, fetchJson: FetchJson): Promise<UsageReport | undefined> {
  try {
    const key = (await models.getAuth("mistral"))?.auth.apiKey;
    if (!key) return undefined;
    const payload = await fetchJson(MISTRAL_BUDGET_URL, key, {});
    return { provider: "mistral", limits: mapMistralUsage(payload) };
  } catch (error) {
    return { provider: "mistral", error: errorOf(error) };
  }
}

/** The quota read with one cache; failures are cached too, so a 429ing endpoint is not hammered. */
export function createUsage(models: () => Promise<Models>, fetchJson: FetchJson = getJson) {
  let cached: { at: number; body: Promise<UsageBody> } | undefined;

  async function load(): Promise<UsageBody> {
    try {
      const runtime = await models();
      const reports = await Promise.all([anthropicReport(runtime, fetchJson), mistralReport(runtime, fetchJson)]);
      return { fetchedAt: new Date().toISOString(), reports: reports.filter((report) => report !== undefined) };
    } catch (error) {
      // The model runtime itself did not start: no provider can be read.
      throw new CompletionError(failureStatus(error), failureMessage(error));
    }
  }

  return async function usage(refresh: boolean): Promise<UsageBody> {
    if (refresh || !cached || Date.now() - cached.at > CACHE_MS) cached = { at: Date.now(), body: load() };
    return cached.body;
  };
}
