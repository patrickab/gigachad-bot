/**
 * Pi extension of gigachad's agents (chat threads and factory agents): a call refused for its limit goes on, on another
 * Claude account, on an API key's credits or on Mistral's API budget, whichever genai-host names.
 *
 * - Consumes `POST /v1/relief` and `POST /v1/spend` of genai-host at `PI_GATEWAY_URL` with `PI_GATEWAY_TOKEN`; without
 *   them (a user's own Pi) it does nothing
 * - Must load after the extension that marks Mistral calls as Vibe calls, whose mark it removes
 *
 * It only prepares the repeat: Pi retries a 429 by itself and waits for `after_provider_response` first. The refusal of a
 * key is turned into one (`KEY_REFUSED_LIMIT`).
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { KeySpend, Relief } from "../contract";
import { isKeyRefused } from "./relief";

const LIMIT_STATUS = 429;
/**
 * Stands in for Anthropic's refusal of a key, which neither Pi nor the factory repeats: as a rate limit the
 * call goes on with the next key or waits for the subscription. Without "billing", which Pi never repeats.
 */
export const KEY_REFUSED_LIMIT = "429 rate limit: Anthropic refused the API key in use, or it has no credit left";
/** Longer than genai-host waits for the backend. */
const TIMEOUT_MS = 35_000;

type KeyStore = {
  setRuntimeApiKey(provider: string, key: string): Promise<void>;
  removeRuntimeApiKey(provider: string): Promise<void>;
};

/** Pi has no public way for an extension to set a key over a stored login, so this reads the registry's private runtime. */
function keyStoreOf(ctx: ExtensionContext): KeyStore {
  const { runtime } = ctx.modelRegistry as unknown as { runtime?: Partial<KeyStore> };
  if (typeof runtime?.setRuntimeApiKey !== "function" || typeof runtime.removeRuntimeApiKey !== "function") {
    throw new Error("this Pi takes no API key at run time");
  }
  return runtime as KeyStore;
}

function withoutVibeMark(payload: unknown): unknown {
  const { metadata, ...rest } = payload as { metadata?: Record<string, unknown> };
  if (metadata?.call_source === undefined) return undefined;
  const { call_source: _mark, ...others } = metadata;
  return Object.keys(others).length ? { ...rest, metadata: others } : rest;
}

export default function (pi: ExtensionAPI): void {
  const url = process.env.PI_GATEWAY_URL;
  const token = process.env.PI_GATEWAY_TOKEN;
  if (!url || !token) return;
  /** By provider, until its `until` passed. */
  const reliefs = new Map<string, Relief>();
  let paying: Relief | undefined;

  async function post(path: string, body: unknown): Promise<Response> {
    const response = await fetch(`${url}${path}`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`genai-host answered ${response.status}`);
    return response;
  }

  async function end(provider: string, ctx: ExtensionContext): Promise<void> {
    const relief = reliefs.get(provider);
    reliefs.delete(provider);
    if (relief?.key) await keyStoreOf(ctx).removeRuntimeApiKey(provider);
  }

  // Runs before every call, repeats included, and before Pi reads the login for it
  pi.on("context", async (_event, ctx) => {
    for (const [provider, { until }] of [...reliefs]) {
      if (until === undefined || Date.parse(until) <= Date.now()) await end(provider, ctx);
    }
    paying = ctx.model?.provider === "anthropic" ? reliefs.get("anthropic") : undefined;
  });

  pi.on("before_provider_request", (event, ctx) =>
    ctx.model?.provider === "mistral" && reliefs.get("mistral")?.isApiBudget ? withoutVibeMark(event.payload) : undefined,
  );

  pi.on("after_provider_response", async ({ status }, ctx) => {
    const provider = ctx.model?.provider;
    // A 429 while already relieved is a short throttle, which Pi's own retry waits out
    if (status !== LIMIT_STATUS || provider === undefined || reliefs.has(provider)) return;
    try {
      const relief = (await (await post("/relief", { provider })).json()) as Relief;
      const store = relief.key ? keyStoreOf(ctx) : undefined;
      if (relief.key || relief.isApiBudget) reliefs.set(provider, relief);
      // Remembered before: Pi may put the key in and still throw
      if (relief.key) await store?.setRuntimeApiKey(provider, relief.key);
    } catch (error) {
      console.error(`api-credits: no way around the limit of ${provider}: ${String(error)}`);
    }
  });

  // Also before a reload, whose new instance knows nothing of the key
  pi.on("session_shutdown", async (_event, ctx) => {
    for (const provider of [...reliefs.keys()]) await end(provider, ctx);
  });

  pi.on("message_end", async ({ message }, ctx) => {
    if (message.role !== "assistant" || !paying?.account || !paying.keySavedAt) return;
    const isRefused = isKeyRefused(message.errorMessage);
    const spend: KeySpend = { account: paying.account, keySavedAt: paying.keySavedAt, usd: message.usage.cost.total, isRefused };
    paying = undefined;
    if (!isRefused && spend.usd === 0) return;
    // Before the repeat, which must not get the same key again
    await post("/spend", spend).catch((error) => console.error(`api-credits: a call's cost was not recorded: ${String(error)}`));
    if (!isRefused) return;
    await end("anthropic", ctx).catch((error) => console.error(`api-credits: the refused key was not taken out: ${String(error)}`));
    return { message: { ...message, errorMessage: KEY_REFUSED_LIMIT } };
  });
}
