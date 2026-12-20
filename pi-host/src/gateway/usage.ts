/**
 * `GET /usage`: the subscription quota of every configured provider, cached process-wide for 60 s.
 *
 * - Consumes: Pi's logins through `Models.getAuth` (Anthropic's OAuth subscription, Mistral's API key) and
 *   `pi-usage-meters`' `tokenFor`/`getJson`, Anthropic's undocumented `GET /api/oauth/usage` and
 *   Mistral's `GET /v1/billing/budget` (the address the Vibe CLI reads for its usage footer)
 * - Provides: `createUsage` -> `(refresh) => Response` with
 *   `{fetchedAt, reports: [{provider, limits?: [{window, label?, usedPercent, resetsAt}], error?: {message, status}}]}`;
 *   a provider without a credential has no report, one whose quota endpoint refuses carries `error` instead
 */
import type { Models } from "@earendil-works/pi-ai";
import { getJson, tokenFor } from "pi-usage-meters/extensions/core.js";
import { asRecord } from "../json.ts";
import { HttpError } from "./openai.ts";

const ANTHROPIC_USAGE_URL = "https://api.anthropic.com/api/oauth/usage";
const MISTRAL_BUDGET_URL = "https://api.mistral.ai/v1/billing/budget";
const CACHE_MS = 60_000;

const USAGE_WINDOWS = ["5h", "7d", "week", "month", "api"] as const;
export type UsageWindow = (typeof USAGE_WINDOWS)[number];
export type UsageLimit = { window: UsageWindow; label?: string; usedPercent: number; resetsAt: string | null };
export type UsageReport = { provider: string; limits?: UsageLimit[]; error?: { message: string; status: number } };
export type UsageBody = { fetchedAt: string; reports: UsageReport[] };
export type FetchJson = (url: string, token: string, headers: Record<string, string>) => Promise<unknown>;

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
  if (error instanceof HttpError) return error.status;
  const status = error && typeof error === "object" && "status" in error ? error.status : undefined;
  return typeof status === "number" && status >= 400 ? status : 502;
}

function errorOf(error: unknown): UsageReport["error"] {
  return { message: error instanceof Error ? error.message : String(error), status: failureStatus(error) };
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

/** A `/usage` handler with one cache; failures are cached too, so a 429ing endpoint is not hammered. */
export function createUsage(models: () => Promise<Models>, fetchJson: FetchJson = getJson) {
  let cached: { at: number; response: Promise<{ status: number; body: unknown }> } | undefined;

  async function load(): Promise<{ status: number; body: unknown }> {
    try {
      const runtime = await models();
      const reports = (
        await Promise.all([anthropicReport(runtime, fetchJson), mistralReport(runtime, fetchJson)])
      ).filter((report): report is UsageReport => report !== undefined);
      const body: UsageBody = { fetchedAt: new Date().toISOString(), reports };
      return { status: 200, body };
    } catch (error) {
      // The model runtime itself did not start: no provider can be read.
      const status = failureStatus(error);
      const message = error instanceof Error ? error.message : String(error);
      return { status, body: { error: { message, status } } };
    }
  }

  return async function usage(refresh: boolean): Promise<Response> {
    if (refresh || !cached || Date.now() - cached.at > CACHE_MS) cached = { at: Date.now(), response: load() };
    const { status, body } = await cached.response;
    return Response.json(body, { status });
  };
}
