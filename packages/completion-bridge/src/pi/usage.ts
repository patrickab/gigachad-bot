// The subscription quota of every configured provider, cached 60 s per `createUsage`, and Anthropic's banked resets.
// - Consumes Pi's logins through `Models.getAuth` (Anthropic's OAuth subscription, Mistral's API key),
//   `pi-usage-meters`' `tokenFor`/`getJson`, Anthropic's undocumented `GET /api/oauth/usage` and
//   Mistral's `GET /v1/billing/budget` (the address the Vibe CLI reads for its usage footer). Resets are Claude
//   Code's undocumented "cedar_ember" program: listed by the usage endpoint, spent by
//   `POST /api/organizations/<org>/reset_rate_limits`.
// - Provides `createUsage`: a provider without a credential has no report, one whose quota endpoint refuses carries
//   `error` instead; it rejects only when no provider can be read.
// The reference carries the module's types to consumers that compile this file through the package's exports.
/// <reference path="./pi-usage-meters.d.ts" />
import type { Models } from "@earendil-works/pi-ai";
import { getJson, tokenFor } from "pi-usage-meters/extensions/core.js";
import {
  CompletionError,
  RESET_RESULTS,
  type ResetRedemption,
  type ResetResult,
  type UsageBody,
  type UsageLimit,
  type UsageReport,
  type UsageReset,
  type UsageWindow,
} from "../contract";

const ANTHROPIC_API_URL = "https://api.anthropic.com/api";
const ANTHROPIC_USAGE_URL = `${ANTHROPIC_API_URL}/oauth/usage?cedar_ember=1`;
// Resets are offered to Claude Code only, so both requests carry its name.
const ANTHROPIC_HEADERS = { "anthropic-beta": "oauth-2025-04-20", "user-agent": "claude-cli/2.1.322 (external, cli)" };
const REDEEM_TIMEOUT_MS = 25_000;
const MISTRAL_BUDGET_URL = "https://api.mistral.ai/v1/billing/budget";
const CACHE_MS = 60_000;
/** Refused calls come in bursts: one reading answers them all. */
const REFUSED_CACHE_MS = 5000;

const USAGE_WINDOWS: readonly UsageWindow[] = ["5h", "7d", "week", "month", "api"];

export type FetchJson = (url: string, token: string, headers: Record<string, string>) => Promise<unknown>;
export type PostJson = (url: string, token: string, headers: Record<string, string>, body: unknown) => Promise<unknown>;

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

/** Which limit a grant clears, as Claude Code words it. */
function resetKind(grant: Record<string, unknown>): UsageReset["kind"] {
  if (grant.gives_back_weekly === true) return "model";
  if (grant.type === "session") return "5h";
  if (grant.type === "weekly" || grant.type === "full") return grant.type;
  const clears = Array.isArray(grant.clears) ? grant.clears : [];
  if (clears.length && clears.every((window) => window === "five_hour")) return "5h";
  return clears.length && !clears.includes("five_hour") ? "weekly" : "full";
}

/** The grants of Anthropic's usage payload that can be redeemed now. */
export function mapAnthropicResets(payload: unknown, now = Date.now()): UsageReset[] {
  const program = asRecord(asRecord(payload).cedar_ember);
  if (program.eligible !== true || !Array.isArray(program.grants)) return [];
  return program.grants.flatMap((entry) => {
    const grant = asRecord(entry);
    const { id, resets_left: count } = grant;
    const endsAt = isoOrNull(grant.ends_at);
    const isUsable = grant.usable_now === true && grant.paused !== true && !(endsAt && Date.parse(endsAt) <= now);
    if (!isUsable || typeof id !== "string" || typeof count !== "number" || count <= 0) return [];
    return { id, kind: resetKind(grant), count, endsAt };
  });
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

/** The token of Pi's OAuth subscription login, undefined without one. */
function anthropicToken(models: Models) {
  return tokenFor({ modelRegistry: { getProviderAuth: (id) => models.getAuth(id) } }, "anthropic");
}

async function postedJson(url: string, token: string, headers: Record<string, string>, body: unknown): Promise<unknown> {
  const response = await fetch(url, {
    method: "POST",
    headers: { ...headers, authorization: `Bearer ${token}`, "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(REDEEM_TIMEOUT_MS),
  });
  if (!response.ok) throw new CompletionError(response.status, `Anthropic refused the reset (${response.status})`);
  return response.json();
}

async function redeemReset(models: Models, fetchJson: FetchJson, postJson: PostJson, redemption: ResetRedemption): Promise<ResetResult> {
  const token = await anthropicToken(models);
  if (!token) throw new CompletionError(409, "Pi has no Claude subscription login");
  const profile = await fetchJson(`${ANTHROPIC_API_URL}/oauth/profile`, token, ANTHROPIC_HEADERS);
  const organization = asRecord(asRecord(profile).organization).uuid;
  if (typeof organization !== "string" || !organization) throw new CompletionError(502, "Anthropic named no organization");
  const answer = await postJson(
    `${ANTHROPIC_API_URL}/organizations/${encodeURIComponent(organization)}/reset_rate_limits`,
    token,
    ANTHROPIC_HEADERS,
    { program: "cedar_ember", grant_id: redemption.grantId, request_id: redemption.requestId },
  );
  const result = RESET_RESULTS.find((known) => known === asRecord(answer).result);
  if (!result) throw new CompletionError(502, "Anthropic's answer to the reset is unreadable");
  return result;
}

/**
 * Anthropic's report: undefined without an OAuth subscription login. A login that cannot be read or an endpoint
 * that refuses is the error report, so the backend can serve its last good one meanwhile.
 */
async function anthropicReport(models: Models, fetchJson: FetchJson): Promise<UsageReport | undefined> {
  try {
    const token = await anthropicToken(models);
    if (!token) return undefined;
    const payload = await fetchJson(ANTHROPIC_USAGE_URL, token, ANTHROPIC_HEADERS);
    const resets = mapAnthropicResets(payload);
    return { provider: "anthropic", limits: mapAnthropicUsage(payload), ...(resets.length ? { resets } : {}) };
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
export function createUsage(models: () => Promise<Models>, fetchJson: FetchJson = getJson, postJson: PostJson = postedJson) {
  let cached: { at: number; body: Promise<UsageBody> } | undefined;
  let mistral: { at: number; report: Promise<UsageReport | undefined> } | undefined;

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

  return {
    async read(refresh: boolean): Promise<UsageBody> {
      if (refresh || !cached || Date.now() - cached.at > CACHE_MS) cached = { at: Date.now(), body: load() };
      return cached.body;
    },
    /** Mistral's report for a refused call: fresher than `read`, and without asking Anthropic, whose usage endpoint is easily overrun. */
    async readMistral(): Promise<UsageReport | undefined> {
      if (!mistral || Date.now() - mistral.at > REFUSED_CACHE_MS) {
        mistral = { at: Date.now(), report: models().then((runtime) => mistralReport(runtime, fetchJson)) };
      }
      return mistral.report;
    },
    async redeem(redemption: ResetRedemption): Promise<ResetResult> {
      try {
        return await redeemReset(await models(), fetchJson, postJson, redemption);
      } catch (error) {
        if (error instanceof CompletionError) throw error;
        throw new CompletionError(failureStatus(error), failureMessage(error));
      } finally {
        cached = undefined;
      }
    },
  };
}
